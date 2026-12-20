"""
Evaluate retrieval and generation on the 30-50 question benchmark.

  python phase2_rag/evaluate.py --retrieval_only            # Recall@k, MRR, section Recall@k
  python phase2_rag/evaluate.py --calibrate                 # pick the fallback similarity threshold
  python phase2_rag/evaluate.py --tag base                  # full run, base LLM
  python phase2_rag/evaluate.py --tag lora --set adapter_path=checkpoints/phase3/qwen-lora

Outputs in results/phase2/<tag>/: outputs.jsonl (every answer + retrieval + verification),
metrics.json. Then `python phase2_rag/compare.py base lora` builds the before/after tables.

Generation metrics (computed on the RAW model output, i.e. before guardrails, so the
base vs LoRA comparison measures the model itself; guarded-output numbers are reported too):
  format_compliance   answer is the exact fallback string, OR every claim carries >=1 well-formed citation
                      and the text contains no citation-like brackets that fail to parse
  citation_validity   citations that point to a chunk actually in the context / all citations
  citation_precision  citations whose (paper, section) is a gold section / all citations
  citation_recall     gold (paper, section) pairs that are cited / all gold pairs
  faithfulness        supported claims / claims (NLI, verify.py)
  conflation_rate     claims supported only by a different paper than the one cited
  rougeL_f            vs. reference answer (answerable rows with a reference)
  refusal_accuracy    out-of-scope questions answered with the fallback
  false_refusal_rate  answerable questions answered with the fallback
"""
import argparse
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import RAGConfig, parse_overrides  # noqa: E402
from prompts import is_fallback, parse_citations, split_claims  # noqa: E402
from verify import content_words  # noqa: E402


def load_benchmark(path):
    with open(path) as f:
        rows = [json.loads(l) for l in f if l.strip()]
    nv = sum(not r.get("verified", False) for r in rows)
    if nv:
        print(f"WARNING: {nv}/{len(rows)} benchmark rows are not marked verified")
    return rows


# ------------------------------------------------------------------ retrieval
def matches_gold(chunk, row):
    if chunk["chunk_id"] in row.get("gold_chunk_ids", []):
        return True
    ev = row.get("evidence") or ""
    gold_papers = {p for p, _ in row.get("gold_sections", [])}
    if ev and chunk["paper_id"] in gold_papers:
        ew = content_words(ev)
        if ew:
            cw = set(content_words(chunk["text"]))
            return sum(w in cw for w in ew) / len(ew) >= 0.8
    return False


def section_match(chunk, row):
    return [chunk["paper_id"], chunk["section"]] in row.get("gold_sections", [])


def retrieval_metrics(retriever, rows, ks=(1, 3, 5, 10), mode=None):
    rows = [r for r in rows if r["answerable"]]
    K = max(ks)
    hits = {k: 0 for k in ks}
    sec_hits = {k: 0 for k in ks}
    rr, per_q = [], []
    for r in rows:
        res = retriever.search(r["question"], k=K, mode=mode)["results"]
        ranks = [i for i, c in enumerate(res, 1) if matches_gold(c, r)]
        sranks = [i for i, c in enumerate(res, 1) if section_match(c, r)]
        first = ranks[0] if ranks else None
        rr.append(1.0 / first if first else 0.0)
        for k in ks:
            hits[k] += bool(first and first <= k)
            sec_hits[k] += bool(sranks and sranks[0] <= k)
        per_q.append({"qid": r["qid"], "first_gold_rank": first, "retrieved": [c["chunk_id"] for c in res]})
    n = max(1, len(rows))
    m = {f"recall@{k}": hits[k] / n for k in ks}
    m.update({f"section_recall@{k}": sec_hits[k] / n for k in ks})
    m["mrr"] = float(np.mean(rr)) if rr else 0.0
    m["n"] = len(rows)
    return m, per_q


def calibrate_threshold(retriever, rows, results_dir):
    sims = [(retriever.search(r["question"], k=1)["max_sim"], r["answerable"]) for r in rows]
    s = np.array([x for x, _ in sims])
    y = np.array([a for _, a in sims])
    best = None
    for tau in np.arange(0.30, 0.90, 0.01):
        ans = s >= tau
        tpr = (ans & y).sum() / max(1, y.sum())               # answerable kept
        tnr = (~ans & ~y).sum() / max(1, (~y).sum())          # out-of-scope refused
        bal = (tpr + tnr) / 2
        if best is None or bal > best[1] + 1e-9:
            best = (round(float(tau), 2), float(bal), float(tpr), float(tnr))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5, 3.2), dpi=150)
        ax.hist(s[y], bins=20, alpha=0.7, label="answerable")
        ax.hist(s[~y], bins=20, alpha=0.7, label="out-of-scope")
        ax.axvline(best[0], color="k", ls="--", label=f"threshold {best[0]:.2f}")
        ax.set_xlabel("max dense cosine similarity (top-1)")
        ax.set_ylabel("questions")
        ax.legend(fontsize=8)
        fig.tight_layout()
        os.makedirs(results_dir, exist_ok=True)
        fig.savefig(os.path.join(results_dir, "threshold_calibration.png"))
    except Exception as e:  # noqa: BLE001
        print("plot skipped:", e)
    print(f"best threshold {best[0]} | balanced acc {best[1]:.3f} | answerable kept {best[2]:.3f} | "
          f"out-of-scope refused {best[3]:.3f}")
    return best


# ------------------------------------------------------------------ generation
def lcs(a, b):
    dp = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b, 1):
            cur = dp[j]
            dp[j] = prev + 1 if x == y else max(dp[j], dp[j - 1])
            prev = cur
    return dp[-1]


def rouge_l(pred, ref):
    p, r = re.findall(r"\w+", pred.lower()), re.findall(r"\w+", ref.lower())
    if not p or not r:
        return 0.0
    l = lcs(p, r)
    if l == 0:
        return 0.0
    prec, rec = l / len(p), l / len(r)
    return 2 * prec * rec / (prec + rec)


def format_compliant(answer):
    if is_fallback(answer):
        return True
    claims = [c for c in split_claims(answer) if len(content_words(c)) >= 2]
    if not claims:
        return False
    if any(not parse_citations(c) for c in claims):
        return False
    # malformed citation-like brackets, e.g. [Doc 3], [P7 Method], (P07, Method)
    brackets = re.findall(r"\[[^\]]*\]", answer)
    if len(brackets) != len(re.findall(r"\[P\d{2,3},\s*[A-Za-z][A-Za-z ]{1,30}?\]", answer)):
        return False
    return True


def score_answer(answer, row, context, verifier):
    cits = parse_citations(answer)
    ctx_keys = {(c["paper_id"], c["section"]) for c in context}
    gold = {tuple(g) for g in row.get("gold_sections", [])}
    m = {"format_compliant": format_compliant(answer), "fallback": is_fallback(answer), "n_citations": len(cits)}
    if cits:
        m["citation_validity"] = sum(c in ctx_keys for c in cits) / len(cits)
        if gold:
            m["citation_precision"] = sum(c in gold for c in cits) / len(cits)
    if gold and not m["fallback"]:
        m["citation_recall"] = len(gold & set(cits)) / len(gold)
    if not m["fallback"] and verifier is not None:
        v = verifier.verify(answer, context)
        if v["n_claims"]:
            m["faithfulness"] = v["faithfulness"]
            m["conflation_rate"] = v["conflations"] / v["n_claims"]
        m["verification"] = v
    if row.get("reference_answer") and not m["fallback"]:
        m["rougeL_f"] = rouge_l(re.sub(r"\[[^\]]*\]", "", answer), row["reference_answer"])
    return m


def mean_of(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    return float(np.mean(vals)) if vals else None


def aggregate(scored, prefix=""):
    ans = [s for s in scored if s["answerable"]]
    oos = [s for s in scored if not s["answerable"]]
    agg = {
        "format_compliance": mean_of([{"v": float(s[prefix + "m"]["format_compliant"])} for s in scored], "v"),
        "citation_validity": mean_of([s[prefix + "m"] for s in ans], "citation_validity"),
        "citation_precision": mean_of([s[prefix + "m"] for s in ans], "citation_precision"),
        "citation_recall": mean_of([s[prefix + "m"] for s in ans], "citation_recall"),
        "faithfulness": mean_of([s[prefix + "m"] for s in ans], "faithfulness"),
        "conflation_rate": mean_of([s[prefix + "m"] for s in ans], "conflation_rate"),
        "rougeL_f": mean_of([s[prefix + "m"] for s in ans], "rougeL_f"),
        "refusal_accuracy": mean_of([{"v": float(s[prefix + "m"]["fallback"])} for s in oos], "v"),
        "false_refusal_rate": mean_of([{"v": float(s[prefix + "m"]["fallback"])} for s in ans], "v"),
        "avg_citations": mean_of([s[prefix + "m"] for s in ans], "n_citations"),
    }
    return agg


def bertscore(preds, refs):
    try:
        from bert_score import score
        _, _, f = score(preds, refs, lang="en", rescale_with_baseline=True, verbose=False)
        return float(f.mean())
    except Exception as e:  # noqa: BLE001
        print("BERTScore skipped:", e)
        return None


def run_generation_eval(cfg, rows, tag, use_bertscore=False, rag=None, verifier=None):
    from rag import RAGPipeline
    from verify import ClaimVerifier
    verifier = verifier or ClaimVerifier(cfg)
    rag = rag or RAGPipeline(cfg)
    out_dir = os.path.join(cfg.results_dir, tag)
    os.makedirs(out_dir, exist_ok=True)
    scored = []
    with open(os.path.join(out_dir, "outputs.jsonl"), "w") as f:
        for i, r in enumerate(rows, 1):
            o = rag.answer(r["question"])
            ctx = o["retrieved"]
            raw_m = score_answer(o["raw_answer"], r, ctx, verifier)
            grd_m = score_answer(o["answer"], r, ctx, None)
            rec = {"qid": r["qid"], "type": r["type"], "answerable": r["answerable"], "question": r["question"],
                   "reference_answer": r.get("reference_answer", ""), "raw_answer": o["raw_answer"],
                   "answer": o["answer"], "fallback_reason": o["fallback_reason"], "max_sim": o["max_sim"],
                   "latency_s": o["latency_s"], "invalid_citations": o["invalid_citations"],
                   "retrieved": [{k: c[k] for k in ("chunk_id", "paper_id", "section", "dense_sim", "text")}
                                 for c in ctx],
                   "gold_retrieved": any(matches_gold(c, r) for c in ctx), "m": raw_m, "guarded_m": grd_m}
            scored.append(rec)
            f.write(json.dumps(rec) + "\n")
            print(f"[{i}/{len(rows)}] {r['qid']} {r['type']:<12} fmt={raw_m['format_compliant']!s:<5} "
                  f"faith={raw_m.get('faithfulness', '-')} fallback={raw_m['fallback']} ({o['latency_s']}s)")
    metrics = {"tag": tag, "config": cfg.to_dict(), "n": len(rows),
               "raw": aggregate(scored), "guarded": aggregate(scored, "guarded_")}
    metrics["avg_latency_s"] = mean_of(scored, "latency_s")
    if use_bertscore:
        pairs = [(s["raw_answer"], s["reference_answer"]) for s in scored
                 if s["answerable"] and s["reference_answer"] and not s["m"]["fallback"]]
        if pairs:
            metrics["raw"]["bertscore_f"] = bertscore([p for p, _ in pairs], [r for _, r in pairs])
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps({k: metrics[k] for k in ("raw", "guarded")}, indent=2))
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="base")
    ap.add_argument("--retrieval_only", action="store_true")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--bertscore", action="store_true")
    ap.add_argument("--set", action="append")
    a = ap.parse_args()
    cfg = parse_overrides(RAGConfig(), a.set)
    rows = load_benchmark(cfg.benchmark_path)
    if a.retrieval_only or a.calibrate:
        from retriever import Retriever
        ret = Retriever(cfg)
        os.makedirs(cfg.results_dir, exist_ok=True)
        if a.calibrate:
            calibrate_threshold(ret, rows, cfg.results_dir)
        if a.retrieval_only:
            allm = {}
            for mode in ("dense", "bm25", "hybrid"):
                m, _ = retrieval_metrics(ret, rows, mode=mode)
                allm[mode] = m
                print(mode, json.dumps({k: round(v, 3) for k, v in m.items()}))
            json.dump(allm, open(os.path.join(cfg.results_dir, "retrieval_metrics.json"), "w"), indent=2)
    else:
        run_generation_eval(cfg, rows, a.tag, a.bertscore)
