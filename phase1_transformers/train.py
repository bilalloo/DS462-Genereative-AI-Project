"""
Train one of the three Phase 1 variants and save:
    results/phase1/<variant>_loss.png       train/val loss curves
    results/phase1/<variant>_history.json   per-epoch numbers
    results/phase1/<variant>_samples.md     >=3 qualitative input/output sanity checks
    checkpoints/phase1/<variant>.pt         weights + config

Usage:
    python phase1_transformers/train.py --variant encoder --epochs 8
    python phase1_transformers/train.py --variant decoder --epochs 10
    python phase1_transformers/train.py --variant seq2seq --epochs 15
    python phase1_transformers/train.py --variant all --synthetic --epochs 2   # offline smoke test

Runs on CPU in minutes for ~4.5k abstracts; on a T4 it takes seconds per epoch.
"""
import argparse
import json
import math
import os
import random
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import (LABELS, ClassificationDataset, LMDataset, Seq2SeqDataset, load_abstracts,  # noqa: E402
                  load_scitldr, make_collate, split, synthetic_abstracts)
from models import DecoderLM, EncoderClassifier, Seq2SeqTransformer, count_params  # noqa: E402
from tokenizer import WordTokenizer  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def set_seed(s):
    random.seed(s)
    torch.manual_seed(s)


def plot_history(hist, path, title, extra_key=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ep = [h["epoch"] for h in hist]
    fig, ax = plt.subplots(figsize=(5, 3.4), dpi=150)
    ax.plot(ep, [h["train_loss"] for h in hist], marker="o", ms=3, label="train")
    ax.plot(ep, [h["val_loss"] for h in hist], marker="s", ms=3, label="validation")
    ax.set_xlabel("epoch")
    ax.set_ylabel("cross-entropy loss")
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3)
    if extra_key:
        ax2 = ax.twinx()
        ax2.plot(ep, [h[extra_key] for h in hist], color="gray", ls="--", label=extra_key)
        ax2.set_ylabel(extra_key)
        ax2.legend(loc="center right", fontsize=8)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def run_epoch(model, loader, step_fn, opt=None, sched=None, clip=1.0):
    train = opt is not None
    model.train(train)
    tot, n, extra = 0.0, 0, {}
    with torch.set_grad_enabled(train):
        for batch in loader:
            loss, k, stats = step_fn(model, batch)
            if train:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), clip)
                opt.step()
                sched.step()
            tot += loss.item() * k
            n += k
            for key, v in stats.items():
                extra[key] = extra.get(key, 0) + v
    return tot / max(n, 1), extra


def cosine_schedule(opt, total_steps, warmup=100):
    def f(step):
        if step < warmup:
            return (step + 1) / warmup
        p = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))
    return torch.optim.lr_scheduler.LambdaLR(opt, f)


# ---------------------------------------------------------------- step functions
def make_steps(variant, pad_id, device):
    if variant == "encoder":
        def step(model, batch):
            x, y = (t.to(device) for t in batch)
            logits = model(x)                                    # (B, C)
            loss = F.cross_entropy(logits, y)
            correct = (logits.argmax(-1) == y).sum().item()
            return loss, y.size(0), {"correct": correct, "count": y.size(0)}
    elif variant == "decoder":
        def step(model, batch):
            x, y = (t.to(device) for t in batch)
            logits = model(x)                                    # (B, T, V)
            # ignore_index=pad -> padded positions contribute nothing to the loss
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=pad_id)
            ntok = (y != pad_id).sum().item()
            return loss, ntok, {}
    else:
        def step(model, batch):
            src, tin, tout = (t.to(device) for t in batch)
            logits = model(src, tin)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tout.reshape(-1), ignore_index=pad_id)
            ntok = (tout != pad_id).sum().item()
            return loss, ntok, {}
    return step


# ---------------------------------------------------------------- sanity checks
def sanity_encoder(model, tok, rows, device, n=5):
    model.eval()
    out = ["| # | abstract (first 25 words) | gold | predicted (p) |", "|---|---|---|---|"]
    for i, r in enumerate(rows[:n]):
        x = torch.tensor([tok.encode(r["abstract"], add_cls=True, max_len=model.encoder.pos.pe.size(1))],
                         device=device)
        with torch.no_grad():
            p = F.softmax(model(x), -1)[0]
        j = int(p.argmax())
        snippet = " ".join(r["abstract"].split()[:25]).replace("|", "/")
        out.append(f"| {i+1} | {snippet} ... | {r['label']} | {LABELS[j]} ({p[j]:.2f}) |")
    return "\n".join(out)


def sanity_decoder(model, tok, rows, device, n=4):
    out = []
    prompts = [" ".join(r["abstract"].split()[:8]) for r in rows[:n - 1]] + ["in this paper we propose"]
    for i, pr in enumerate(prompts):
        ids = torch.tensor([[tok.bos_id] + tok.encode(pr)], device=device)
        gen = model.generate(ids, max_new_tokens=40, temperature=0.8, top_k=40, eos_id=tok.eos_id)
        out.append(f"**{i+1}. Prompt:** `{pr}`\n\n**Continuation:** {tok.decode(gen[0, ids.size(1):])}\n")
    return "\n".join(out)


def sanity_seq2seq(model, tok, rows, device, src_len, n=5):
    out = ["| # | abstract (first 25 words) | reference TL;DR | generated TL;DR |", "|---|---|---|---|"]
    for i, r in enumerate(rows[:n]):
        src = torch.tensor([tok.encode(r["abstract"], add_eos=True, max_len=src_len)], device=device)
        ys = model.greedy_decode(src, tok.bos_id, tok.eos_id, max_len=24)
        snippet = " ".join(r["abstract"].split()[:25]).replace("|", "/")
        out.append(f"| {i+1} | {snippet} ... | {r['title'].replace('|','/')} | {tok.decode(ys[0, 1:])} |")
    return "\n".join(out)


def perplexity(loss):
    return math.exp(min(loss, 20))


# ---------------------------------------------------------------- main
def train_variant(variant, rows, args, device):
    set_seed(args.seed)
    train_rows, val_rows, test_rows = split(rows)
    tok = WordTokenizer.train([r["abstract"] + " " + r["title"] for r in train_rows],
                              vocab_size=args.vocab_size)
    cfg = dict(d_model=args.d_model, n_heads=args.n_heads, n_layers=args.n_layers,
               d_ff=4 * args.d_model, max_len=args.max_len, pad_id=tok.pad_id, dropout=args.dropout)

    if variant == "encoder":
        mk = lambda rs: ClassificationDataset(rs, tok, args.max_len)  # noqa: E731
        model = EncoderClassifier(len(tok), len(LABELS), **cfg)
        kind = "cls"
    elif variant == "decoder":
        mk = lambda rs: LMDataset(rs, tok, args.max_len)  # noqa: E731
        model = DecoderLM(len(tok), **cfg)
        kind = "lm"
    else:
        mk = lambda rs: Seq2SeqDataset(rs, tok, args.max_len, args.tgt_len)  # noqa: E731
        model = Seq2SeqTransformer(len(tok), **cfg)
        kind = "s2s"
    model.to(device)
    collate = make_collate(tok.pad_id, kind)
    dl_tr = DataLoader(mk(train_rows), batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    dl_va = DataLoader(mk(val_rows), batch_size=args.batch_size, collate_fn=collate)
    dl_te = DataLoader(mk(test_rows), batch_size=args.batch_size, collate_fn=collate)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.98))
    sched = cosine_schedule(opt, args.epochs * len(dl_tr), warmup=min(200, len(dl_tr)))
    step = make_steps(variant, tok.pad_id, device)
    n_params = count_params(model)
    print(f"\n=== {variant}: {n_params/1e6:.2f}M params | vocab {len(tok)} | "
          f"train {len(train_rows)} val {len(val_rows)} test {len(test_rows)} | {device}")

    hist, best, best_state = [], float("inf"), None
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_x = run_epoch(model, dl_tr, step, opt, sched)
        va_loss, va_x = run_epoch(model, dl_va, step)
        h = {"epoch": ep, "train_loss": tr_loss, "val_loss": va_loss}
        if variant == "encoder":
            h["val_acc"] = va_x["correct"] / va_x["count"]
        else:
            h["val_ppl"] = perplexity(va_loss)
        hist.append(h)
        print(f"ep {ep:2d} | train {tr_loss:.4f} | val {va_loss:.4f} | "
              + " ".join(f"{k} {v:.3f}" for k, v in h.items() if k.startswith("val_") and k != "val_loss")
              + f" | {time.time()-t0:.1f}s")
        if va_loss < best:
            best, best_state = va_loss, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    te_loss, te_x = run_epoch(model, dl_te, step)
    test = {"test_loss": te_loss}
    if variant == "encoder":
        test["test_acc"] = te_x["correct"] / te_x["count"]
    else:
        test["test_ppl"] = perplexity(te_loss)
    print("test:", {k: round(v, 4) for k, v in test.items()})

    res_dir = os.path.join(ROOT, "results", "phase1")
    ck_dir = os.path.join(ROOT, "checkpoints", "phase1")
    os.makedirs(res_dir, exist_ok=True)
    os.makedirs(ck_dir, exist_ok=True)
    titles = {"encoder": "Encoder-only: topic classification",
              "decoder": "Decoder-only: next-token LM",
              "seq2seq": "Encoder-decoder: abstract -> TL;DR"}
    plot_history(hist, os.path.join(res_dir, f"{variant}_loss.png"), titles[variant],
                 "val_acc" if variant == "encoder" else None)
    with open(os.path.join(res_dir, f"{variant}_history.json"), "w") as f:
        json.dump({"config": cfg, "params": n_params, "vocab": len(tok), "history": hist, **test}, f, indent=2)
    if variant == "encoder":
        samples = sanity_encoder(model, tok, test_rows, device)
    elif variant == "decoder":
        samples = sanity_decoder(model, tok, test_rows, device)
    else:
        samples = sanity_seq2seq(model, tok, test_rows, device, args.max_len)
    with open(os.path.join(res_dir, f"{variant}_samples.md"), "w") as f:
        f.write(f"# {titles[variant]} - sanity checks (held-out test set)\n\n{samples}\n")
    print(samples)
    torch.save({"state_dict": model.state_dict(), "config": cfg, "itos": tok.itos},
               os.path.join(ck_dir, f"{variant}.pt"))
    return {"variant": variant, "params": n_params, **test, "final_train": hist[-1]["train_loss"],
            "final_val": hist[-1]["val_loss"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["encoder", "decoder", "seq2seq", "all"], default="all")
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "abstracts.jsonl"))
    ap.add_argument("--synthetic", action="store_true", help="offline smoke test with fake abstracts")
    ap.add_argument("--tldr_source", choices=["title", "scitldr"], default="title")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--d_model", type=int, default=192)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--n_layers", type=int, default=3)
    ap.add_argument("--max_len", type=int, default=192)
    ap.add_argument("--tgt_len", type=int, default=32)
    ap.add_argument("--vocab_size", type=int, default=8000)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    assert 128 <= args.d_model <= 256 and 2 <= args.n_layers <= 4 and 2 <= args.n_heads <= 4, \
        "stay within the handout compute limits"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = synthetic_abstracts() if args.synthetic else load_abstracts(args.data)
    variants = ["encoder", "decoder", "seq2seq"] if args.variant == "all" else [args.variant]
    summary = []
    for v in variants:
        r = rows
        if v == "seq2seq" and args.tldr_source == "scitldr" and not args.synthetic:
            r = load_scitldr()
        summary.append(train_variant(v, r, args, device))
    out = os.path.join(ROOT, "results", "phase1", "summary.json")
    old = json.load(open(out)) if os.path.exists(out) else {}
    old.update({s["variant"]: s for s in summary})
    json.dump(old, open(out, "w"), indent=2)


if __name__ == "__main__":
    main()
