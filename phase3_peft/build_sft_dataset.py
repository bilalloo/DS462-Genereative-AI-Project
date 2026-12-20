"""
Build the 300-800 example instruction dataset for QLoRA:
        (Query + Retrieved Context)  ->  Cited Answer   in the EXACT Phase 2 prompt format.

LLM-assisted synthetic pipeline over our own corpus (allowed by the handout, provided the
validation split is manually verified):

  1. Question generation  - a teacher LLM writes a question per sampled chunk.
  2. Realistic context    - the Phase 2 retriever fetches top-k chunks for that question
                            (distractors included); the source chunk is forced into the context.
  3. Teacher answer       - the teacher answers with the Phase 2 system prompt (rules + citations).
  4. Automatic filters    - keep only answers that (a) are format-compliant, (b) cite only chunks in
                            the context, (c) cite the source chunk, (d) pass a lexical support check.
  5. Negatives (~20%)     - same question, but the source paper is removed from the context
                            -> target is the exact fallback string (teaches abstention).
  6. Extraction + related-work examples for the other two Track 1 tasks.
  7. Leakage guard        - chunks that are gold for the evaluation benchmark are never used.
  8. Split 85/15; val split exported to data/sft/val_review.csv for MANUAL verification.

Usage (GPU):  python phase3_peft/build_sft_dataset.py --n 650 --teacher Qwen/Qwen2.5-3B-Instruct
              python phase3_peft/build_sft_dataset.py --n 650 --teacher Qwen/Qwen2.5-7B-Instruct --teacher_4bit
"""
import argparse
import csv
import json
import os
import random
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "phase2_rag"))
from config import RAGConfig, parse_overrides  # noqa: E402
from evaluate import format_compliant  # noqa: E402
from ingest import load_chunks  # noqa: E402
from prompts import FALLBACK, build_messages, cite_tag, parse_citations, split_claims, strip_citations  # noqa: E402
from verify import content_words  # noqa: E402

QGEN = """Read the PASSAGE from the paper "{title}" (section: {section}).
Write ONE question a researcher might ask that this passage answers. {style}
Name the specific method/model/paper so the question is unambiguous. Do not mention "the passage".
Return only the question.

PASSAGE:
{text}"""
STYLES = {
    "qa": "Ask about a concrete fact, design choice, or number.",
    "why": "Ask why or how something works.",
    "extract": "Ask for a list (e.g. the baselines, datasets, metrics, or limitations).",
}


def lexical_support(answer, chunks):
    """Fraction of claims whose content words mostly appear in a cited chunk."""
    claims = [c for c in split_claims(answer) if len(content_words(strip_citations(c))) >= 2]
    if not claims:
        return 0.0
    ok = 0
    for c in claims:
        cits = set(parse_citations(c))
        words = content_words(strip_citations(c))
        if not words:                      # sentence was only a citation tag, e.g. "[P07, Method]."
            continue
        cited = [ch for ch in chunks if (ch["paper_id"], ch["section"]) in cits]
        best = max((sum(w in set(content_words(ch["text"])) for w in words) / len(words) for ch in cited), default=0)
        ok += best >= 0.5
    return ok / len(claims)


class CachedTeacher:
    """Saves every teacher output to disk as it is generated, so a crash or Colab
    disconnect never loses finished work: re-running skips prompts already answered."""

    def __init__(self, llm, path):
        import hashlib
        self.llm, self.path, self._h = llm, path, hashlib.sha1
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.cache = {}
        if os.path.exists(path):
            for line in open(path):
                try:
                    r = json.loads(line)
                    self.cache[r["k"]] = r["out"]
                except (json.JSONDecodeError, KeyError):
                    pass
            print(f"teacher cache: {len(self.cache)} saved outputs reused")

    def key(self, msgs, max_new):
        return self._h((json.dumps(msgs, sort_keys=True) + str(max_new)).encode()).hexdigest()

    def chat_batch(self, batch_messages, max_new_tokens=350, batch_size=8):
        keys = [self.key(m, max_new_tokens) for m in batch_messages]
        todo = [i for i, k in enumerate(keys) if k not in self.cache]
        with open(self.path, "a") as f:
            for s in range(0, len(todo), batch_size):
                idx = todo[s:s + batch_size]
                outs = self.llm.chat_batch([batch_messages[i] for i in idx], max_new_tokens, batch_size)
                for i, o in zip(idx, outs):
                    self.cache[keys[i]] = o
                    f.write(json.dumps({"k": keys[i], "out": o}) + "\n")
                f.flush()
                if (s // batch_size) % 10 == 0:
                    print(f"  teacher: {min(s + batch_size, len(todo))}/{len(todo)} new generations")
        return [self.cache[k] for k in keys]


def benchmark_gold(cfg):
    if not os.path.exists(cfg.benchmark_path):
        return set(), []
    gold, qs = set(), []
    for l in open(cfg.benchmark_path):
        r = json.loads(l)
        gold |= set(r.get("gold_chunk_ids", []))
        qs.append(r["question"].lower())
    return gold, qs


def make_context(retriever, question, source, k, exclude_paper=None):
    res = retriever.search(question, k=k + 3)["results"]
    ctx = [c for c in res if c["paper_id"] != exclude_paper and c["chunk_id"] != source["chunk_id"]][:k]
    if exclude_paper is None:
        ctx = ctx[: k - 1]
        ctx.insert(random.randrange(len(ctx) + 1), source)       # random position: avoid position bias
    return ctx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=650, help="target number of examples (300-800)")
    ap.add_argument("--teacher", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--teacher_4bit", action="store_true")
    ap.add_argument("--neg_frac", type=float, default=0.2)
    ap.add_argument("--rw_frac", type=float, default=0.1)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out_dir", default=os.path.join(ROOT, "data", "sft"))
    ap.add_argument("--set", action="append")
    a = ap.parse_args()
    random.seed(a.seed)
    cfg = parse_overrides(RAGConfig(), a.set)

    from llm import ChatLLM
    from retriever import Retriever
    retriever = Retriever(cfg)
    teacher = CachedTeacher(ChatLLM(a.teacher, load_in_4bit=a.teacher_4bit),
                            os.path.join(a.out_dir, "teacher_cache.jsonl"))

    gold, bench_qs = benchmark_gold(cfg)
    chunks = [c for c in load_chunks(cfg.chunks_path) if c["chunk_id"] not in gold and c["n_words"] >= 60]
    print(f"{len(chunks)} usable chunks (excluded {len(gold)} benchmark gold chunks)")
    random.shuffle(chunks)
    n_pos = int(a.n * (1 - a.neg_frac - a.rw_frac))
    pool = chunks[: int(n_pos * 1.6)]                           # oversample: filters drop ~30%

    # 1. questions
    styles = []
    for c in pool:
        s = "extract" if c["section"] in ("Experiments", "Results", "Limitations") and random.random() < 0.5 else \
            random.choice(["qa", "qa", "why"])
        styles.append(s)
    qmsgs = [[{"role": "user", "content": QGEN.format(title=c["title"], section=c["section"],
                                                       style=STYLES[s], text=c["text"])}] for c, s in zip(pool, styles)]
    questions = teacher.chat_batch(qmsgs, 80, a.batch_size)
    items = []
    for c, q in zip(pool, questions):
        q = q.strip().strip('"').split("\n")[0]
        if 15 < len(q) < 300 and q.endswith("?") and q.lower() not in bench_qs:
            items.append((c, q))
    print(f"{len(items)} questions kept")

    # 2-4. positives
    pos_msgs, pos_meta = [], []
    for c, q in items:
        ctx = make_context(retriever, q, c, a.k)
        pos_msgs.append(build_messages(q, ctx))
        pos_meta.append((c, q, ctx))
    answers = teacher.chat_batch(pos_msgs, cfg.max_new_tokens, a.batch_size)
    examples, rejected = [], {"format": 0, "invalid_cite": 0, "no_source_cite": 0, "support": 0, "abstained": 0}
    for (c, q, ctx), msgs, ans in zip(pos_meta, pos_msgs, answers):
        ans = ans.strip()
        if ans.lower().startswith("insufficient evidence"):
            rejected["abstained"] += 1
            continue
        if not format_compliant(ans):
            rejected["format"] += 1
            continue
        keys = {(x["paper_id"], x["section"]) for x in ctx}
        cits = parse_citations(ans)
        if any(k not in keys for k in cits):
            rejected["invalid_cite"] += 1
            continue
        if (c["paper_id"], c["section"]) not in cits:
            rejected["no_source_cite"] += 1
            continue
        if lexical_support(ans, ctx) < 0.75:
            rejected["support"] += 1
            continue
        examples.append({"type": "extract" if "list" in q.lower() or "which" in q.lower() else "qa",
                         "source_chunk": c["chunk_id"], "messages": msgs + [{"role": "assistant", "content": ans}]})
        if len(examples) >= n_pos:
            break
    print(f"positives kept {len(examples)} | rejected {rejected}")

    # 5. negatives: same question, source paper removed -> must abstain
    n_neg = int(a.n * a.neg_frac)
    for c, q in random.sample(items, min(n_neg, len(items))):
        ctx = make_context(retriever, q, c, a.k, exclude_paper=c["paper_id"])
        if not ctx:
            continue
        examples.append({"type": "abstain", "source_chunk": c["chunk_id"],
                         "messages": build_messages(q, ctx) + [{"role": "assistant", "content": FALLBACK}]})

    # 6. related-work synthesis over abstracts/methods of 2-3 papers retrieved for a topic
    n_rw = int(a.n * a.rw_frac)
    abstracts = [c for c in chunks if c["section"] == "Abstract"]
    rw_msgs, rw_meta = [], []
    for _ in range(n_rw * 2):
        seed_c = random.choice(abstracts)
        topic = " ".join(seed_c["title"].split()[:8])
        q = f"Write a short related-work paragraph on {topic.lower()}."
        ctx = retriever.search(q, k=a.k)["results"]
        if len({x['paper_id'] for x in ctx}) < 2:
            continue
        rw_msgs.append(build_messages(q, ctx, task="related_work"))
        rw_meta.append(ctx)
    for msgs, ans, ctx in zip(rw_msgs, teacher.chat_batch(rw_msgs, cfg.max_new_tokens, a.batch_size), rw_meta):
        if len([e for e in examples if e["type"] == "related_work"]) >= n_rw:
            break
        keys = {(x["paper_id"], x["section"]) for x in ctx}
        cits = parse_citations(ans)
        if format_compliant(ans) and cits and all(k in keys for k in cits) and len({p for p, _ in cits}) >= 2 \
                and lexical_support(ans, ctx) >= 0.6:
            examples.append({"type": "related_work", "source_chunk": None,
                             "messages": msgs + [{"role": "assistant", "content": ans}]})

    random.shuffle(examples)
    n_val = max(30, int(0.15 * len(examples)))
    val, train = examples[:n_val], examples[n_val:]
    os.makedirs(a.out_dir, exist_ok=True)
    for name, rows in (("train", train), ("val", val)):
        with open(os.path.join(a.out_dir, f"{name}.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    with open(os.path.join(a.out_dir, "val_review.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["idx", "type", "verified", "question", "assistant_answer", "context_tags", "notes"])
        for i, r in enumerate(val):
            user = r["messages"][1]["content"]
            q = user.split("QUESTION:", 1)[-1].strip()
            tags = re.findall(r"^\[P\d+, [^\]]+\]", user, re.M)
            w.writerow([i, r["type"], "", q, r["messages"][2]["content"], " ".join(tags), ""])
    stats = {"train": len(train), "val": len(val), "rejected_positives": rejected,
             "by_type": {t: sum(e["type"] == t for e in examples) for t in ("qa", "extract", "abstain", "related_work")},
             "teacher": a.teacher}
    json.dump(stats, open(os.path.join(a.out_dir, "stats.json"), "w"), indent=2)
    print(json.dumps(stats, indent=2))
    print("Now manually check data/sft/val_review.csv (mark verified = Y / fix / delete), then run "
          "python phase3_peft/apply_review.py")


if __name__ == "__main__":
    main()
