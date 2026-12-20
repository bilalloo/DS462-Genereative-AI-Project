"""
Retrieval ablation (CEP WP3): chunk size x retrieval mode x top-k.

    python phase2_rag/ablation.py --chunk_words 120 220 350 --modes dense bm25 hybrid

For each chunk size the corpus is re-chunked and re-indexed into a temp folder; gold chunks
are matched by the benchmark's evidence sentence, so gold labels survive re-chunking.
Writes results/phase2/ablation.json, ablation.md, ablation_tex.tex and ablation_recall.png.
"""
import argparse
import copy
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import RAGConfig, parse_overrides  # noqa: E402
from evaluate import load_benchmark, retrieval_metrics  # noqa: E402
from ingest import ingest  # noqa: E402
from retriever import Embedder, Retriever, build_index  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk_words", type=int, nargs="+", default=[120, 220, 350])
    ap.add_argument("--modes", nargs="+", default=["dense", "bm25", "hybrid"])
    ap.add_argument("--set", action="append")
    a = ap.parse_args()
    base = parse_overrides(RAGConfig(), a.set)
    rows = load_benchmark(base.benchmark_path)
    emb = Embedder(base.embed_model, base.query_instruction)
    table = []
    for cw in a.chunk_words:
        cfg = copy.deepcopy(base)
        cfg.chunk_words, cfg.overlap_words = cw, max(20, cw // 5)
        tmp = os.path.join(base.index_dir, f"ablation_{cw}")
        cfg.chunks_path, cfg.index_dir = os.path.join(tmp, "chunks.jsonl"), tmp
        os.makedirs(tmp, exist_ok=True)
        n_chunks = len(ingest(cfg, verbose=False))
        build_index(cfg, emb)
        ret = Retriever(cfg, emb)
        for mode in a.modes:
            m, _ = retrieval_metrics(ret, rows, mode=mode)
            table.append({"chunk_words": cw, "n_chunks": n_chunks, "mode": mode, **m})
            print(cw, mode, {k: round(v, 3) for k, v in m.items() if k != "n"})
    out = base.results_dir
    os.makedirs(out, exist_ok=True)
    json.dump(table, open(os.path.join(out, "ablation.json"), "w"), indent=2)
    md = ["| chunk words | #chunks | mode | R@1 | R@3 | R@5 | R@10 | Sec-R@5 | MRR |", "|---|---|---|---|---|---|---|---|---|"]
    tex = [r"\begin{table}[t]", r"\centering", r"\caption{Retrieval ablation: chunk size and retrieval mode.}",
           r"\label{tab:retrieval}", r"\small", r"\begin{tabular}{rlccccc}", r"\toprule",
           r"Words & Mode & R@1 & R@3 & R@5 & Sec-R@5 & MRR \\", r"\midrule"]
    for r in table:
        md.append(f"| {r['chunk_words']} | {r['n_chunks']} | {r['mode']} | {r['recall@1']:.3f} | {r['recall@3']:.3f} | "
                  f"{r['recall@5']:.3f} | {r['recall@10']:.3f} | {r['section_recall@5']:.3f} | {r['mrr']:.3f} |")
        tex.append(f"{r['chunk_words']} & {r['mode']} & {r['recall@1']:.2f} & {r['recall@3']:.2f} & "
                   f"{r['recall@5']:.2f} & {r['section_recall@5']:.2f} & {r['mrr']:.2f} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(out, "ablation.md"), "w").write("\n".join(md) + "\n")
    open(os.path.join(out, "ablation_tex.tex"), "w").write("\n".join(tex) + "\n")
    print("\n".join(md))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5, 3.2), dpi=150)
        ks = [1, 3, 5, 10]
        best_cw = base.chunk_words if base.chunk_words in a.chunk_words else a.chunk_words[0]
        for mode in a.modes:
            r = [t for t in table if t["mode"] == mode and t["chunk_words"] == best_cw][0]
            ax.plot(ks, [r[f"recall@{k}"] for k in ks], marker="o", label=mode)
        ax.set_xlabel("k")
        ax.set_ylabel("Recall@k")
        ax.set_title(f"Recall@k by retrieval mode ({best_cw}-word chunks)", fontsize=9)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "ablation_recall.png"))
    except Exception as e:  # noqa: BLE001
        print("plot skipped:", e)
