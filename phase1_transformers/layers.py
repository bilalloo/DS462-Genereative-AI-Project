"""
Transformer building blocks written from scratch in PyTorch.
No nn.Transformer / nn.MultiheadAttention is used anywhere.

Shape legend used in every comment:
    B = batch size, T = query length, S = key/value length,
    D = d_model, H = number of heads, Dh = D // H (head dim), V = vocab size

References (cited in the report):
    Vaswani et al., "Attention Is All You Need", 2017.
    Rush, "The Annotated Transformer" (Harvard NLP), 2018.
    Karpathy, minGPT, https://github.com/karpathy/minGPT
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------
# Masks.  Convention: mask is BOOLEAN and True = "this position may be attended".
# All masks broadcast to the attention score shape (B, H, T, S).
# --------------------------------------------------------------------------
def make_padding_mask(ids: torch.Tensor, pad_id: int) -> torch.Tensor:
    """ids (B, S) -> (B, 1, 1, S). Keys that are <pad> are blocked for every query."""
    return (ids != pad_id)[:, None, None, :]


def make_causal_mask(T: int, device=None) -> torch.Tensor:
    """(1, 1, T, T) lower-triangular: query t may only see keys 0..t (no look-ahead)."""
    return torch.tril(torch.ones(T, T, dtype=torch.bool, device=device))[None, None]


def make_decoder_self_mask(ids: torch.Tensor, pad_id: int) -> torch.Tensor:
    """Causal AND padding, (B, 1, T, T). Used by the GPT decoder and the seq2seq decoder."""
    return make_padding_mask(ids, pad_id) & make_causal_mask(ids.size(1), ids.device)


# --------------------------------------------------------------------------
# Embeddings + positional encoding
# --------------------------------------------------------------------------
class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size, d_model, pad_id):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.scale = math.sqrt(d_model)

    def forward(self, ids):            # (B, T) -> (B, T, D)
        # scale by sqrt(D) so embeddings and positional encodings have similar magnitude
        return self.emb(ids) * self.scale


class SinusoidalPositionalEncoding(nn.Module):
    """PE[pos, 2i] = sin(pos / 10000^(2i/D)),  PE[pos, 2i+1] = cos(same)."""

    def __init__(self, d_model, max_len=512, dropout=0.1):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()                       # (L, 1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))                            # (1, L, D), not a parameter
        self.drop = nn.Dropout(dropout)

    def forward(self, x):              # (B, T, D) -> (B, T, D)
        return self.drop(x + self.pe[:, : x.size(1)])


# --------------------------------------------------------------------------
# Attention
# --------------------------------------------------------------------------
def scaled_dot_product_attention(q, k, v, mask=None, dropout=None):
    """
    q: (B, H, T, Dh)  k, v: (B, H, S, Dh)  mask: broadcastable to (B, H, T, S), True = keep
    returns out (B, H, T, Dh), attn weights (B, H, T, S)
    """
    d_k = q.size(-1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)          # (B, H, T, S)
    if mask is not None:
        # blocked positions get -inf -> softmax weight exactly 0
        scores = scores.masked_fill(~mask, float("-inf"))
    attn = F.softmax(scores, dim=-1)
    # a query row whose keys are ALL masked gives NaN (softmax of all -inf); zero it out
    attn = torch.nan_to_num(attn, nan=0.0)
    if dropout is not None:
        attn = dropout(attn)
    return attn @ v, attn                                       # (B, H, T, Dh)


class MultiHeadAttention(nn.Module):
    """Self-attention when kv is None, cross-attention when kv = encoder memory."""

    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.h, self.dh = n_heads, d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.last_attn = None          # kept for visualisation / sanity checks

    def _split(self, x):               # (B, T, D) -> (B, H, T, Dh)
        B, T, _ = x.shape
        return x.view(B, T, self.h, self.dh).transpose(1, 2)

    def forward(self, x, kv=None, mask=None):
        kv = x if kv is None else kv
        q = self._split(self.w_q(x))   # (B, H, T, Dh)
        k = self._split(self.w_k(kv))  # (B, H, S, Dh)
        v = self._split(self.w_v(kv))  # (B, H, S, Dh)
        out, attn = scaled_dot_product_attention(q, k, v, mask, self.drop)
        self.last_attn = attn.detach()
        B, _, T, _ = out.shape
        out = out.transpose(1, 2).contiguous().view(B, T, self.h * self.dh)   # concat heads -> (B, T, D)
        return self.w_o(out)


class FeedForward(nn.Module):
    """Position-wise FFN: D -> 4D -> D with GELU."""

    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model)
        )

    def forward(self, x):
        return self.net(x)


# --------------------------------------------------------------------------
# Blocks.  Pre-LayerNorm residual form:  x = x + Dropout(Sublayer(LN(x)))
# Pre-LN trains stably without learning-rate warm-up tricks on tiny models
# (Xiong et al., 2020). The final LN is applied once at the end of each stack.
# --------------------------------------------------------------------------
class EncoderBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, src_mask):
        x = x + self.drop(self.attn(self.ln1(x), mask=src_mask))   # bidirectional, padding mask only
        x = x + self.drop(self.ffn(self.ln2(x)))
        return x


class DecoderBlock(nn.Module):
    """Causal self-attention, then (optionally) cross-attention over encoder memory, then FFN.
    cross=False gives a GPT block; cross=True gives a T5/BART decoder block."""

    def __init__(self, d_model, n_heads, d_ff, dropout=0.1, cross=False):
        super().__init__()
        self.ln1, self.ln3 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross = cross
        if cross:
            self.ln2 = nn.LayerNorm(d_model)
            self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, tgt_mask, memory=None, mem_mask=None):
        x = x + self.drop(self.self_attn(self.ln1(x), mask=tgt_mask))          # causal + pad
        if self.cross:
            # queries from decoder, keys/values from encoder output; mask = SOURCE padding
            x = x + self.drop(self.cross_attn(self.ln2(x), kv=memory, mask=mem_mask))
        x = x + self.drop(self.ffn(self.ln3(x)))
        return x
