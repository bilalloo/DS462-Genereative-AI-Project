"""Open-weights chat LLM wrapper (base model, optionally + Phase 3 LoRA adapter)."""
import torch


class ChatLLM:
    def __init__(self, name, adapter_path="", load_in_4bit=False, device_map="auto"):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.name, self.adapter_path = name, adapter_path
        self.tok = AutoTokenizer.from_pretrained(adapter_path or name)
        kw = {"device_map": device_map}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
        else:
            import transformers
            major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
            key = "dtype" if (major, minor) >= (4, 56) else "torch_dtype"   # renamed in 4.56
            kw[key] = torch.float16 if torch.cuda.is_available() else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(name, **kw)
        if adapter_path:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter_path)
        self.model.eval()
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token

    @torch.no_grad()
    def chat(self, messages, max_new_tokens=350):
        prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = self.tok(prompt, return_tensors="pt").to(self.model.device)
        out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                  repetition_penalty=1.05, pad_token_id=self.tok.pad_token_id)
        return self.tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    @torch.no_grad()
    def chat_batch(self, batch_messages, max_new_tokens=350, batch_size=8):
        """Batched greedy generation (left padding) - ~5-8x faster for dataset building."""
        self.tok.padding_side = "left"
        outs = []
        for i in range(0, len(batch_messages), batch_size):
            prompts = [self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                       for m in batch_messages[i:i + batch_size]]
            enc = self.tok(prompts, return_tensors="pt", padding=True).to(self.model.device)
            gen = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                      repetition_penalty=1.05, pad_token_id=self.tok.pad_token_id)
            for row in gen[:, enc["input_ids"].shape[1]:]:
                outs.append(self.tok.decode(row, skip_special_tokens=True).strip())
        self.tok.padding_side = "right"
        return outs
