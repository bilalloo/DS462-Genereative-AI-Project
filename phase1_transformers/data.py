"""
Datasets for the three toy tasks. All read data/abstracts.jsonl produced by
data/fetch_arxiv.py:  {"id", "title", "abstract", "label"}

TL;DR target for the encoder-decoder:
  --tldr_source title    (default) the paper title is used as a one-line summary.
  --tldr_source scitldr  real author/peer-review TL;DRs from allenai/scitldr
                         (needs `pip install datasets` and internet).
"""
import json
import random

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

LABELS = ["NLP", "CV", "ML"]


def load_abstracts(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def load_scitldr():
    from datasets import load_dataset
    ds = load_dataset("allenai/scitldr", "Abstract")
    rows = []
    for split in ("train", "validation", "test"):
        for r in ds[split]:
            rows.append({"abstract": " ".join(r["source"]), "title": r["target"][0], "label": "NLP"})
    return rows


def synthetic_abstracts(n=600, seed=0):
    """Tiny fake corpus so the whole pipeline can be smoke-tested offline."""
    rng = random.Random(seed)
    vocab = {
        "NLP": "language text token translation sentence parsing bert dialogue corpus word".split(),
        "CV": "image pixel segmentation detection convolution video object camera visual scene".split(),
        "ML": "gradient optimization convergence regret bandit kernel generalization bound loss sgd".split(),
    }
    common = "we propose a novel method that improves the results on benchmark and show".split()
    rows = []
    for i in range(n):
        lab = LABELS[i % 3]
        words = [rng.choice(vocab[lab] + common) for _ in range(rng.randint(40, 90))]
        title = " ".join(rng.choice(vocab[lab]) for _ in range(6))
        rows.append({"id": str(i), "title": title, "abstract": " ".join(words) + " .", "label": lab})
    return rows


def split(rows, val_frac=0.1, test_frac=0.1, seed=42):
    rows = rows[:]
    random.Random(seed).shuffle(rows)
    n = len(rows)
    nv, nt = int(n * val_frac), int(n * test_frac)
    return rows[nv + nt:], rows[:nv], rows[nv:nv + nt]


class ClassificationDataset(Dataset):
    def __init__(self, rows, tok, max_len):
        self.x = [torch.tensor(tok.encode(r["abstract"], add_cls=True, max_len=max_len)) for r in rows]
        self.y = [LABELS.index(r["label"]) for r in rows]

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


class LMDataset(Dataset):
    """Each abstract -> <bos> w1 ... wn <eos>, truncated to max_len+1.
    input = seq[:-1], target = seq[1:] (shift by one = next-token prediction)."""

    def __init__(self, rows, tok, max_len):
        self.seqs = [torch.tensor(tok.encode(r["abstract"], add_bos=True, add_eos=True, max_len=max_len + 1))
                     for r in rows]

    def __len__(self):
        return len(self.seqs)

    def __getitem__(self, i):
        return self.seqs[i]


class Seq2SeqDataset(Dataset):
    def __init__(self, rows, tok, src_len, tgt_len):
        self.src = [torch.tensor(tok.encode(r["abstract"], add_eos=True, max_len=src_len)) for r in rows]
        self.tgt = [torch.tensor(tok.encode(r["title"], add_bos=True, add_eos=True, max_len=tgt_len + 1))
                    for r in rows]
        self.raw = rows

    def __len__(self):
        return len(self.src)

    def __getitem__(self, i):
        return self.src[i], self.tgt[i]


def make_collate(pad_id, kind):
    def pad(seqs):
        return pad_sequence(seqs, batch_first=True, padding_value=pad_id)

    def collate(batch):
        if kind == "cls":
            xs, ys = zip(*batch)
            return pad(xs), torch.tensor(ys)
        if kind == "lm":
            seq = pad(batch)
            return seq[:, :-1], seq[:, 1:]            # inputs, next-token targets
        src, tgt = zip(*batch)
        tgt = pad(tgt)
        return pad(src), tgt[:, :-1], tgt[:, 1:]      # src, decoder input (teacher forcing), labels
    return collate
