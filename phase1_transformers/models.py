"""
The three minimal Transformer variants for Track 1 toy tasks.

    EncoderClassifier  (BERT-style)  abstract -> topic  {NLP, CV, ML}
    DecoderLM          (GPT-style)   next-token language model on abstracts
    Seq2SeqTransformer (T5/BART)     abstract -> one-line TL;DR

Default size (within the handout limits d_model 128-256, layers 2-4, heads 2-4,
max_seq_len 128-256): d_model=192, 3 layers, 4 heads, d_ff=768, max_len=192.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from layers import (
    DecoderBlock,
    EncoderBlock,
    SinusoidalPositionalEncoding,
    TokenEmbedding,
    make_decoder_self_mask,
    make_padding_mask,
)


class Encoder(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, n_layers, d_ff, max_len, pad_id, dropout):
        super().__init__()
        self.pad_id = pad_id
        self.tok = TokenEmbedding(vocab_size, d_model, pad_id)
        self.pos = SinusoidalPositionalEncoding(d_model, max_len, dropout)
        self.blocks = nn.ModuleList(EncoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers))
        self.ln_f = nn.LayerNorm(d_model)

    def forward(self, src):                                  # src (B, S)
        mask = make_padding_mask(src, self.pad_id)           # (B, 1, 1, S)
        x = self.pos(self.tok(src))                          # (B, S, D)
        for blk in self.blocks:
            x = blk(x, mask)
        return self.ln_f(x), mask                            # memory (B, S, D)


class EncoderClassifier(nn.Module):
    """BERT-style: bidirectional encoder, prediction from the <cls> position (index 0)."""

    def __init__(self, vocab_size, n_classes, d_model=192, n_heads=4, n_layers=3,
                 d_ff=768, max_len=192, pad_id=0, dropout=0.1):
        super().__init__()
        self.encoder = Encoder(vocab_size, d_model, n_heads, n_layers, d_ff, max_len, pad_id, dropout)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, n_classes))
        self.apply(init_weights)

    def forward(self, src):                                  # (B, S)
        h, _ = self.encoder(src)                             # (B, S, D)
        return self.head(h[:, 0])                            # (B, n_classes)


class DecoderLM(nn.Module):
    """GPT-style causal LM. Output projection is weight-tied to the input embedding."""

    def __init__(self, vocab_size, d_model=192, n_heads=4, n_layers=3, d_ff=768,
                 max_len=192, pad_id=0, dropout=0.1):
        super().__init__()
        self.pad_id, self.max_len = pad_id, max_len
        self.tok = TokenEmbedding(vocab_size, d_model, pad_id)
        self.pos = SinusoidalPositionalEncoding(d_model, max_len, dropout)
        self.blocks = nn.ModuleList(DecoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers))
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok.emb.weight            # weight tying
        self.apply(init_weights)

    def forward(self, ids):                                  # (B, T)
        mask = make_decoder_self_mask(ids, self.pad_id)      # (B, 1, T, T) causal & pad
        x = self.pos(self.tok(ids))
        for blk in self.blocks:
            x = blk(x, mask)
        return self.lm_head(self.ln_f(x))                    # logits (B, T, V)

    @torch.no_grad()
    def generate(self, ids, max_new_tokens=40, temperature=0.8, top_k=40, eos_id=None):
        self.eval()
        for _ in range(max_new_tokens):
            ctx = ids[:, -self.max_len:]                     # crop to context window
            logits = self(ctx)[:, -1, :] / max(temperature, 1e-5)
            if top_k:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = float("-inf")
            nxt = torch.multinomial(F.softmax(logits, -1), 1)
            ids = torch.cat([ids, nxt], 1)
            if eos_id is not None and (nxt == eos_id).all():
                break
        return ids


class Seq2SeqTransformer(nn.Module):
    """T5/BART-style encoder-decoder with cross-attention. Embeddings shared (same vocab)."""

    def __init__(self, vocab_size, d_model=192, n_heads=4, n_layers=3, d_ff=768,
                 max_len=192, pad_id=0, dropout=0.1):
        super().__init__()
        self.pad_id = pad_id
        self.encoder = Encoder(vocab_size, d_model, n_heads, n_layers, d_ff, max_len, pad_id, dropout)
        self.tok = self.encoder.tok                          # shared embedding table
        self.pos = SinusoidalPositionalEncoding(d_model, max_len, dropout)
        self.blocks = nn.ModuleList(
            DecoderBlock(d_model, n_heads, d_ff, dropout, cross=True) for _ in range(n_layers))
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok.emb.weight
        self.apply(init_weights)

    def decode(self, tgt_in, memory, mem_mask):
        tgt_mask = make_decoder_self_mask(tgt_in, self.pad_id)   # (B, 1, T, T)
        x = self.pos(self.tok(tgt_in))
        for blk in self.blocks:
            x = blk(x, tgt_mask, memory, mem_mask)
        return self.lm_head(self.ln_f(x))                        # (B, T, V)

    def forward(self, src, tgt_in):
        memory, mem_mask = self.encoder(src)                     # (B, S, D), (B,1,1,S)
        return self.decode(tgt_in, memory, mem_mask)

    @torch.no_grad()
    def greedy_decode(self, src, bos_id, eos_id, max_len=32, no_repeat=True):
        self.eval()
        memory, mem_mask = self.encoder(src)
        ys = torch.full((src.size(0), 1), bos_id, dtype=torch.long, device=src.device)
        done = torch.zeros(src.size(0), dtype=torch.bool, device=src.device)
        for _ in range(max_len):
            logits = self.decode(ys, memory, mem_mask)[:, -1]
            if no_repeat:   # forbid emitting the same token twice in a row (common small-model failure)
                logits.scatter_(1, ys[:, -1:], float("-inf"))
            nxt = logits.argmax(-1, keepdim=True)
            nxt[done] = self.pad_id
            ys = torch.cat([ys, nxt], 1)
            done |= nxt.squeeze(1) == eos_id
            if done.all():
                break
        return ys


def init_weights(module):
    """GPT-2 style init. Important with weight tying: nn.Embedding's default N(0,1) init
    makes the tied output logits huge (initial loss ~100+ instead of ~ln V)."""
    if isinstance(module, (nn.Linear, nn.Embedding)):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
    if isinstance(module, nn.Linear) and module.bias is not None:
        nn.init.zeros_(module.bias)
    if isinstance(module, nn.Embedding) and module.padding_idx is not None:
        with torch.no_grad():
            module.weight[module.padding_idx].zero_()


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
