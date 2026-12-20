"""
Draft the 30-50 question evaluation benchmark, then YOU verify it by hand.

    python eval/build_benchmark.py --n_answerable 36 --n_cross 6
      -> eval/benchmark_draft.jsonl   (and benchmark_review.csv for easy editing)

Each row:
  {"qid", "question", "reference_answer", "type", "gold_chunk_ids", "gold_sections",
   "evidence", "answerable", "verified": false}
  type in {factual, section, extract, cross_paper, related_work, out_of_scope}
  gold_sections = [[paper_id, section], ...]  (for section-level Recall@k / citation precision)
  evidence      = sentence copied from the gold chunk (makes gold matching robust to re-chunking)

How drafting works
  * answerable: chunks are sampled stratified by section; the LLM writes ONE question that is
    answerable only from that chunk + a short reference answer + the supporting sentence.
  * cross_paper / related_work: templates over two papers that share a topic.
  * out_of_scope: a fixed hand-written list (fallback must trigger).
Manual verification step (required by the handout): open benchmark_review.csv, fix/delete bad
rows, set verified=TRUE, then run with --from_csv to write eval/benchmark.jsonl.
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
from ingest import load_chunks  # noqa: E402

OUT_OF_SCOPE = [
    "What is the capital of Australia?",
    "Which laptop should I buy for deep learning under $1000?",
    "What is the current price of Bitcoin?",
    "Who won the 2022 FIFA World Cup?",
    "Write me a poem about autumn leaves.",
    "What dosage of ibuprofen is safe for a child?",
    "How do protein folding models like AlphaFold predict 3D structure?",
    "What does the corpus say about quantum error correction thresholds?",
    "Summarise the results of the GPT-7 technical report.",
    "What reinforcement-learning reward did the papers use for robot locomotion?",
]

QGEN_PROMPT = """You create evaluation questions for a research-paper QA system.
Read the PASSAGE from the paper "{title}" (section: {section}).
Write ONE specific question that can be answered ONLY from this passage (mention the method or paper name so it is unambiguous; do not say "this passage"),
a short reference answer (1-2 sentences), and copy the single sentence from the passage that supports the answer.
Return JSON only: {{"question": "...", "answer": "...", "evidence": "..."}}

PASSAGE:
{text}"""


def parse_json(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def sample_chunks(chunks, n, seed=0):
    rng = random.Random(seed)
    useful = [c for c in chunks if c["section"] not in ("Introduction",) and c["n_words"] >= 80]
    by_sec = {}
    for c in useful:
        by_sec.setdefault(c["section"], []).append(c)
    for v in by_sec.values():
        rng.shuffle(v)
    picked, used_papers = [], {}
    secs = sorted(by_sec)
    while len(picked) < n and any(by_sec.values()):
        for s in secs:
            if by_sec[s] and len(picked) < n:
                # spread across papers: prefer papers used fewer times
                by_sec[s].sort(key=lambda c: used_papers.get(c["paper_id"], 0))
                c = by_sec[s].pop(0)
                used_papers[c["paper_id"]] = used_papers.get(c["paper_id"], 0) + 1
                picked.append(c)
    return picked


def draft(cfg, n_answerable, n_cross, llm=None, seed=0):
    chunks = load_chunks(cfg.chunks_path)
    if llm is None:
        sys.path.insert(0, os.path.join(ROOT, "phase2_rag"))
        from llm import ChatLLM
        llm = ChatLLM(cfg.llm_name, load_in_4bit=cfg.load_in_4bit)
    rows = []
    for c in sample_chunks(chunks, int(n_answerable * 1.3), seed):     # oversample, some fail to parse
        if len([r for r in rows if r["answerable"]]) >= n_answerable:
            break
        msg = [{"role": "user", "content": QGEN_PROMPT.format(title=c["title"], section=c["section"], text=c["text"])}]
        j = parse_json(llm.chat(msg, 220))
        if not j or not j.get("question"):
            continue
        qtype = {"Limitations": "section", "Results": "section", "Experiments": "extract"}.get(c["section"], "factual")
        rows.append({"question": j["question"].strip(), "reference_answer": j.get("answer", "").strip(),
                     "type": qtype, "gold_chunk_ids": [c["chunk_id"]], "gold_sections": [[c["paper_id"], c["section"]]],
                     "evidence": j.get("evidence", "").strip(), "answerable": True, "verified": False})
    # cross-paper / related-work templates: pair abstracts of papers
    abstracts = {c["paper_id"]: c for c in chunks if c["section"] == "Abstract"}
    pids = sorted(abstracts)
    rng = random.Random(seed + 1)
    for i in range(n_cross):
        a, b = rng.sample(pids, 2)
        ca, cb = abstracts[a], abstracts[b]
        if i % 2 == 0:
            q = f"Compare the main contributions of \"{ca['title']}\" and \"{cb['title']}\"."
            t = "cross_paper"
        else:
            q = f"Write a short related-work paragraph covering \"{ca['title']}\" and \"{cb['title']}\"."
            t = "related_work"
        rows.append({"question": q, "reference_answer": "", "type": t,
                     "gold_chunk_ids": [ca["chunk_id"], cb["chunk_id"]],
                     "gold_sections": [[a, "Abstract"], [b, "Abstract"]], "evidence": "",
                     "answerable": True, "verified": False})
    for q in OUT_OF_SCOPE:
        rows.append({"question": q, "reference_answer": "", "type": "out_of_scope", "gold_chunk_ids": [],
                     "gold_sections": [], "evidence": "", "answerable": False, "verified": False})
    for i, r in enumerate(rows, 1):
        r["qid"] = f"Q{i:02d}"
    return rows


CSV_FIELDS = ["qid", "verified", "type", "answerable", "question", "reference_answer", "evidence",
              "gold_chunk_ids", "gold_sections"]


def write_csv(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, CSV_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: json.dumps(r[k]) if isinstance(r[k], list) else r[k] for k in CSV_FIELDS})


def read_csv(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            r["gold_chunk_ids"] = json.loads(r["gold_chunk_ids"] or "[]")
            r["gold_sections"] = json.loads(r["gold_sections"] or "[]")
            r["answerable"] = str(r["answerable"]).lower() in ("true", "1", "yes")
            r["verified"] = str(r["verified"]).lower() in ("true", "1", "yes")
            rows.append(r)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_answerable", type=int, default=34)
    ap.add_argument("--n_cross", type=int, default=6)
    ap.add_argument("--from_csv", help="reviewed CSV -> eval/benchmark.jsonl")
    ap.add_argument("--set", action="append")
    a = ap.parse_args()
    cfg = parse_overrides(RAGConfig(), a.set)
    here = os.path.dirname(os.path.abspath(__file__))
    if a.from_csv:
        rows = read_csv(a.from_csv)
        bad = [r["qid"] for r in rows if not r["verified"]]
        if bad:
            print(f"WARNING: {len(bad)} rows not marked verified: {bad[:10]}")
        with open(cfg.benchmark_path, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"{len(rows)} questions -> {cfg.benchmark_path}")
    else:
        rows = draft(cfg, a.n_answerable, a.n_cross)
        with open(os.path.join(here, "benchmark_draft.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        write_csv(rows, os.path.join(here, "benchmark_review.csv"))
        print(f"{len(rows)} draft questions -> eval/benchmark_draft.jsonl + eval/benchmark_review.csv\n"
              f"Now REVIEW the CSV, set verified=TRUE, then: python eval/build_benchmark.py "
              f"--from_csv eval/benchmark_review.csv")
