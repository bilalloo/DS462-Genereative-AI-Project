"""
Unit tests that PROVE the masks work (great to show in the code-walkthrough video).

    python -m pytest phase1_transformers/test_masks.py -q
or  python phase1_transformers/test_masks.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from layers import make_causal_mask, make_padding_mask, scaled_dot_product_attention  # noqa: E402
from models import DecoderLM, EncoderClassifier, Seq2SeqTransformer  # noqa: E402

PAD = 0
V = 50


def test_mask_shapes():
    ids = torch.tensor([[5, 6, 7, 0, 0], [5, 6, 0, 0, 0]])
    assert make_padding_mask(ids, PAD).shape == (2, 1, 1, 5)
    c = make_causal_mask(5)
    assert c.shape == (1, 1, 5, 5)
    assert c[0, 0, 1, 2].item() is False and c[0, 0, 2, 1].item() is True


def test_attention_ignores_masked_keys():
    q = torch.randn(1, 1, 3, 4)
    k = torch.randn(1, 1, 3, 4)
    v = torch.randn(1, 1, 3, 4)
    mask = torch.tensor([True, True, False])[None, None, None, :]
    _, attn = scaled_dot_product_attention(q, k, v, mask)
    assert torch.allclose(attn[..., 2], torch.zeros(1, 1, 3))
    assert torch.allclose(attn.sum(-1), torch.ones(1, 1, 3))


def test_decoder_is_causal():
    """Changing token t+1.. must not change the logits at positions <= t."""
    torch.manual_seed(0)
    m = DecoderLM(V, d_model=128, n_heads=2, n_layers=2, d_ff=256, max_len=16, dropout=0.0).eval()
    a = torch.tensor([[2, 10, 11, 12, 13, 14]])
    b = a.clone()
    b[0, 4:] = torch.tensor([40, 41])
    la, lb = m(a), m(b)
    assert torch.allclose(la[:, :4], lb[:, :4], atol=1e-5), "future tokens leaked into the past"
    assert not torch.allclose(la[:, 4:], lb[:, 4:])


def test_encoder_ignores_padding():
    """Adding extra <pad> tokens must not change the classifier output."""
    torch.manual_seed(0)
    m = EncoderClassifier(V, 3, d_model=128, n_heads=2, n_layers=2, d_ff=256, max_len=16, dropout=0.0).eval()
    a = torch.tensor([[4, 10, 11, 12]])
    b = torch.tensor([[4, 10, 11, 12, 0, 0, 0]])
    assert torch.allclose(m(a), m(b), atol=1e-5), "padding changed the prediction"


def test_seq2seq_shapes_and_causality():
    torch.manual_seed(0)
    m = Seq2SeqTransformer(V, d_model=128, n_heads=2, n_layers=2, d_ff=256, max_len=16, dropout=0.0).eval()
    src = torch.tensor([[10, 11, 12, 3, 0], [13, 14, 3, 0, 0]])
    tgt = torch.tensor([[2, 20, 21, 22], [2, 23, 24, 0]])
    out = m(src, tgt)
    assert out.shape == (2, 4, V)
    tgt2 = tgt.clone()
    tgt2[0, 3] = 30
    assert torch.allclose(m(src, tgt2)[0, :3], out[0, :3], atol=1e-5)
    # source padding must not matter either
    src_more_pad = torch.cat([src, torch.zeros(2, 3, dtype=torch.long)], 1)
    assert torch.allclose(m(src_more_pad, tgt), out, atol=1e-5)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
