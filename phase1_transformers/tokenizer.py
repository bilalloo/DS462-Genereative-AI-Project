"""
A from-scratch word-level tokenizer (no HuggingFace).

Why word-level: abstracts are small (a few thousand docs), a word vocabulary of
~8k covers >95% of tokens, and every id maps back to a readable word, which
makes sanity checks and the viva easier. Unknown words map to <unk>.

Special tokens (ids fixed so masks can rely on them):
    0 <pad>   padding, ignored by attention (padding mask) and by the loss
    1 <unk>   out-of-vocabulary word
    2 <bos>   start of sequence (decoder input starts with it)
    3 <eos>   end of sequence (generation stops on it)
    4 <cls>   encoder classification token (its final hidden state -> classifier)
"""
import json
import re
from collections import Counter

PAD, UNK, BOS, EOS, CLS = "<pad>", "<unk>", "<bos>", "<eos>", "<cls>"
SPECIALS = [PAD, UNK, BOS, EOS, CLS]

# words, numbers (incl. 3.5 / 10%), and single punctuation marks
_TOKEN_RE = re.compile(r"[a-z]+(?:[-'][a-z]+)*|\d+(?:\.\d+)?%?|[^\sa-z\d]")


def basic_tokenize(text: str):
    return _TOKEN_RE.findall(text.lower())


class WordTokenizer:
    def __init__(self, itos=None):
        self.itos = list(itos) if itos else list(SPECIALS)
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    # ids of special tokens
    pad_id = property(lambda self: self.stoi[PAD])
    unk_id = property(lambda self: self.stoi[UNK])
    bos_id = property(lambda self: self.stoi[BOS])
    eos_id = property(lambda self: self.stoi[EOS])
    cls_id = property(lambda self: self.stoi[CLS])

    def __len__(self):
        return len(self.itos)

    @classmethod
    def train(cls, texts, vocab_size=8000, min_freq=2):
        counts = Counter()
        for t in texts:
            counts.update(basic_tokenize(t))
        words = [w for w, c in counts.most_common() if c >= min_freq]
        words = words[: vocab_size - len(SPECIALS)]
        return cls(SPECIALS + words)

    def encode(self, text, add_bos=False, add_eos=False, add_cls=False, max_len=None):
        ids = [self.stoi.get(w, self.unk_id) for w in basic_tokenize(text)]
        if add_cls:
            ids = [self.cls_id] + ids
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        if max_len is not None:
            ids = ids[:max_len]
            # keep <eos> at the end if we truncated
            if add_eos and ids[-1] != self.eos_id:
                ids[-1] = self.eos_id
        return ids

    def decode(self, ids, skip_special=True):
        words = []
        for i in ids:
            i = int(i)
            if i == self.eos_id and skip_special:
                break
            w = self.itos[i] if i < len(self.itos) else UNK
            if skip_special and w in SPECIALS:
                continue
            words.append(w)
        text = " ".join(words)
        return re.sub(r" ([.,;:!?%)\]])", r"\1", text).replace("( ", "(")

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.itos, f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(json.load(f))
