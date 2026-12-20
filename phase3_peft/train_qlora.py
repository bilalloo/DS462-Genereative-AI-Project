"""
QLoRA fine-tuning of the Phase 2 LLM on the cited-answer instruction dataset.

    python phase3_peft/train_qlora.py                       # 4-bit QLoRA (Colab/Kaggle T4)
    python phase3_peft/train_qlora.py --no_4bit             # 16-bit LoRA if VRAM permits
    python phase3_peft/train_qlora.py --r 8 --alpha 16 --out checkpoints/phase3/qwen-lora-r8

What it does
  * Loads the base model in 4-bit NF4 (bitsandbytes) with double quantisation, fp16 compute (T4 has no bf16).
  * Adds LoRA adapters (peft) to all attention + MLP projections: W' = W + (alpha/r) * B A,
    A (r x d_in) Gaussian init, B (d_out x r) zero init -> training starts exactly at the base model.
  * Formats each example with the model's chat template; the loss is computed ONLY on the
    assistant answer tokens (prompt tokens get label -100), i.e. completion-only SFT.
  * Logs trainable-parameter %, r, alpha, target modules, train/val loss curves; saves the adapter.
"""
import argparse
import json
import math
import os
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def dtype_kw(dtype):
    """transformers >= 4.56 renamed torch_dtype -> dtype."""
    import transformers
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    return {"dtype": dtype} if (major, minor) >= (4, 56) else {"torch_dtype": dtype}


def load_jsonl(p):
    return [json.loads(l) for l in open(p)]


def tokenize_example(tok, messages, max_len):
    """input_ids for the full conversation; labels = -100 on everything except the assistant reply."""
    prompt = tok.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(messages, tokenize=False)
    assert full.startswith(prompt), "chat template prefix mismatch"
    # tokenise prompt and answer separately so the boundary is exact (no BPE merge across it)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    a_ids = tok(full[len(prompt):], add_special_tokens=False)["input_ids"]
    f_ids = p_ids + a_ids
    if len(f_ids) > max_len:
        return None                      # skip instead of truncating away the answer
    labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
    return {"input_ids": f_ids, "attention_mask": [1] * len(f_ids), "labels": labels}


class Collator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, batch):
        L = max(len(b["input_ids"]) for b in batch)
        def pad(key, val):
            return torch.tensor([b[key] + [val] * (L - len(b[key])) for b in batch])
        return {"input_ids": pad("input_ids", self.pad_id), "attention_mask": pad("attention_mask", 0),
                "labels": pad("labels", -100)}


def plot_losses(log_history, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tr = [(h["step"], h["loss"]) for h in log_history if "loss" in h]
    ev = [(h["step"], h["eval_loss"]) for h in log_history if "eval_loss" in h]
    fig, ax = plt.subplots(figsize=(5, 3.2), dpi=150)
    if tr:
        ax.plot(*zip(*tr), label="train", lw=1.2)
    if ev:
        ax.plot(*zip(*ev), marker="o", label="validation")
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("loss (answer tokens)")
    ax.set_title("QLoRA fine-tuning loss", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--data_dir", default=os.path.join(ROOT, "data", "sft"))
    ap.add_argument("--out", default=os.path.join(ROOT, "checkpoints", "phase3", "qwen-lora"))
    ap.add_argument("--no_4bit", action="store_true")
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--targets", nargs="+", default=TARGETS)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--max_len", type=int, default=2560)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer,
                              TrainingArguments, set_seed)
    set_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    train_raw = load_jsonl(os.path.join(a.data_dir, "train.jsonl"))
    val_raw = load_jsonl(os.path.join(a.data_dir, "val.jsonl"))
    train = [x for x in (tokenize_example(tok, e["messages"], a.max_len) for e in train_raw) if x]
    val = [x for x in (tokenize_example(tok, e["messages"], a.max_len) for e in val_raw) if x]
    from datasets import Dataset
    train, val = Dataset.from_list(train), Dataset.from_list(val)
    print(f"train {len(train)}/{len(train_raw)}  val {len(val)}/{len(val_raw)} (examples > {a.max_len} tokens skipped)")
    lens = sorted(len(x) for x in train["input_ids"])
    print(f"token length median {lens[len(lens)//2]}, max {lens[-1]}")

    use_4bit = not a.no_4bit
    if use_4bit:
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
        model = AutoModelForCausalLM.from_pretrained(a.model, quantization_config=bnb, device_map="auto")
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model = AutoModelForCausalLM.from_pretrained(a.model, device_map="auto", **dtype_kw(torch.float16))
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    lcfg = LoraConfig(r=a.r, lora_alpha=a.alpha, lora_dropout=a.dropout, target_modules=a.targets,
                      bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, lcfg)
    # keep trainable LoRA weights in fp32 (fp16 master weights break the AMP grad scaler on T4)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    # 4-bit params are packed 2-per-byte, so count the base model's logical size instead
    base_total = sum(p.numel() * (2 if p.dtype == torch.uint8 else 1) for p in model.parameters())
    pct = 100 * trainable / base_total
    print(f"trainable params: {trainable:,} / {base_total:,} ({pct:.3f}%)")

    steps_per_epoch = math.ceil(len(train) / (a.batch_size * a.grad_accum))
    total_steps = math.ceil(steps_per_epoch * a.epochs)
    kwargs = dict(
        output_dir=a.out + "_runs", num_train_epochs=a.epochs, learning_rate=a.lr,
        per_device_train_batch_size=a.batch_size, per_device_eval_batch_size=a.batch_size,
        gradient_accumulation_steps=a.grad_accum, lr_scheduler_type="cosine",
        warmup_steps=max(1, int(0.05 * total_steps)),            # 5% warm-up
        weight_decay=0.0, fp16=torch.cuda.is_available(), logging_steps=2,
        eval_strategy="steps", eval_steps=max(5, steps_per_epoch // 3), save_strategy="no",
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to="none", optim="paged_adamw_8bit" if use_4bit else "adamw_torch",
        max_grad_norm=1.0, seed=a.seed)
    # transformers 4.x calls it evaluation_strategy before 4.41; drop/rename args this version lacks
    import inspect
    accepted = inspect.signature(TrainingArguments.__init__).parameters
    if "eval_strategy" not in accepted:
        kwargs["evaluation_strategy"] = kwargs.pop("eval_strategy")
    args = TrainingArguments(**{k: v for k, v in kwargs.items() if k in accepted})
    trainer = Trainer(model=model, args=args, train_dataset=train, eval_dataset=val,
                      data_collator=Collator(tok.pad_token_id))
    t0 = time.time()
    trainer.train()
    minutes = (time.time() - t0) / 60
    final_eval = trainer.evaluate()

    os.makedirs(a.out, exist_ok=True)
    model.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    res_dir = os.path.join(ROOT, "results", "phase3")
    os.makedirs(res_dir, exist_ok=True)
    tag = os.path.basename(a.out.rstrip("/"))
    plot_losses(trainer.state.log_history, os.path.join(res_dir, f"{tag}_loss.png"))
    log = {"base_model": a.model, "quantization": "4-bit NF4 + double quant (QLoRA)" if use_4bit else "fp16 LoRA",
           "r": a.r, "alpha": a.alpha, "scaling_alpha_over_r": a.alpha / a.r, "lora_dropout": a.dropout,
           "target_modules": a.targets, "trainable_params": trainable, "total_params": base_total,
           "trainable_pct": pct, "epochs": a.epochs, "lr": a.lr, "effective_batch": a.batch_size * a.grad_accum,
           "max_len": a.max_len, "train_examples": len(train), "val_examples": len(val),
           "final_eval_loss": final_eval.get("eval_loss"), "train_minutes": round(minutes, 1),
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
           "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None,
           "log_history": trainer.state.log_history}
    json.dump(log, open(os.path.join(res_dir, f"{tag}_train_log.json"), "w"), indent=2)
    print(json.dumps({k: v for k, v in log.items() if k != "log_history"}, indent=2))
    print(f"adapter saved -> {a.out}")


if __name__ == "__main__":
    main()
