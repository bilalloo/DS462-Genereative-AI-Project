"""
Before-vs-after ablation: Base LLM + RAG  vs  LoRA/QLoRA LLM + RAG on the same benchmark.

    python phase2_rag/compare.py base lora

Writes to results/comparison/:
  comparison.md / comparison_table.tex   side-by-side metric table (raw model output + guarded)
  comparison_bars.png                    grouped bar chart for the slides/report
  per_type.md                            faithfulness / compliance per question type
  failure_cases.md                       auto-shortlisted failures to pick 2-3 for the error analysis
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import RAGConfig  # noqa: E402

METRICS = [
    ("format_compliance", "Format compliance", True),
    ("citation_validity", "Citation validity", True),
    ("citation_precision", "[PaperID, Sec] citation precision", True),
    ("citation_recall", "Gold-section citation recall", True),
    ("faithfulness", "Faithfulness (NLI claim support)", True),
    ("conflation_rate", "Cross-paper conflation rate", False),
    ("rougeL_f", "ROUGE-L F1", True),
    ("bertscore_f", "BERTScore F1", True),
    ("refusal_accuracy", "Out-of-scope refusal accuracy", True),
    ("false_refusal_rate", "False refusal rate", False),
]


def load(tag, cfg):
    d = os.path.join(cfg.results_dir, tag)
    m = json.load(open(os.path.join(d, "metrics.json")))
    outs = [json.loads(l) for l in open(os.path.join(d, "outputs.jsonl"))]
    return m, outs


def fmt(v):
    return "-" if v is None else f"{v:.3f}"


def main(base_tag, lora_tag):
    cfg = RAGConfig()
    mb, ob = load(base_tag, cfg)
    ml, ol = load(lora_tag, cfg)
    out_dir = os.path.join(os.path.dirname(cfg.results_dir), "comparison")
    os.makedirs(out_dir, exist_ok=True)

    md = [f"# Base RAG vs LoRA RAG ({mb['n']} questions)\n",
          "Raw = model output before guardrails; Guarded = after citation validation / fallback.\n",
          "| Metric | Base (raw) | LoRA (raw) | Delta | Base (guarded) | LoRA (guarded) |",
          "|---|---|---|---|---|---|"]
    tex = [r"\begin{table}[t]", r"\centering", r"\caption{Base vs.\ LoRA RAG on the %d-question benchmark "
           r"(raw model output; $\uparrow$ higher is better).}" % mb["n"], r"\label{tab:ablation}",
           r"\small", r"\begin{tabular}{lccc}", r"\toprule", r"Metric & Base & LoRA & $\Delta$ \\", r"\midrule"]
    for key, name, up in METRICS:
        b, l = mb["raw"].get(key), ml["raw"].get(key)
        d = None if b is None or l is None else l - b
        gb, gl = mb["guarded"].get(key), ml["guarded"].get(key)
        md.append(f"| {name} {'(higher better)' if up else '(lower better)'} | {fmt(b)} | {fmt(l)} | "
                  f"{'-' if d is None else f'{d:+.3f}'} | {fmt(gb)} | {fmt(gl)} |")
        if b is not None or l is not None:
            arrow = r"$\uparrow$" if up else r"$\downarrow$"
            bold_l = d is not None and ((d > 0) == up) and d != 0
            lv = fmt(l) if not bold_l else r"\textbf{" + fmt(l) + "}"
            tex.append(f"{name} {arrow} & {fmt(b)} & {lv} & {'-' if d is None else f'{d:+.3f}'} \\\\")
    md.append(f"| Avg latency (s) | {fmt(mb.get('avg_latency_s'))} | {fmt(ml.get('avg_latency_s'))} | | | |")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(out_dir, "comparison.md"), "w").write("\n".join(md) + "\n")
    open(os.path.join(out_dir, "comparison_table.tex"), "w").write("\n".join(tex) + "\n")
    print("\n".join(md))

    # per question type
    types = sorted({o["type"] for o in ob})
    pt = ["| Type | n | Faith. base | Faith. LoRA | Format base | Format LoRA |", "|---|---|---|---|---|---|"]
    for t in types:
        b = [o for o in ob if o["type"] == t]
        l = [o for o in ol if o["type"] == t]

        def avg(rows, k):
            v = [r["m"].get(k) for r in rows if r["m"].get(k) is not None]
            return sum(v) / len(v) if v else None
        fb = sum(r["m"]["format_compliant"] for r in b) / len(b)
        fl = sum(r["m"]["format_compliant"] for r in l) / max(1, len(l))
        pt.append(f"| {t} | {len(b)} | {fmt(avg(b, 'faithfulness'))} | {fmt(avg(l, 'faithfulness'))} | "
                  f"{fb:.2f} | {fl:.2f} |")
    open(os.path.join(out_dir, "per_type.md"), "w").write("\n".join(pt) + "\n")

    # chart
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
        keys = [(k, n) for k, n, _ in METRICS if mb["raw"].get(k) is not None and ml["raw"].get(k) is not None]
        x = np.arange(len(keys))
        fig, ax = plt.subplots(figsize=(7.5, 3.4), dpi=160)
        ax.bar(x - 0.2, [mb["raw"][k] for k, _ in keys], 0.4, label="Base + RAG", color="#8c8c8c")
        ax.bar(x + 0.2, [ml["raw"][k] for k, _ in keys], 0.4, label="LoRA + RAG", color="#2b6cb0")
        ax.set_xticks(x)
        ax.set_xticklabels([n.split(" (")[0] for _, n in keys], rotation=30, ha="right", fontsize=7)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("score")
        ax.legend(fontsize=8, frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "comparison_bars.png"))
    except Exception as e:  # noqa: BLE001
        print("chart skipped:", e)

    # failure shortlist
    lb = {o["qid"]: o for o in ol}
    fails = []
    for o in ob:
        l = lb.get(o["qid"])
        if not l:
            continue
        for name, rec in (("Base", o), ("LoRA", l)):
            m = rec["m"]
            reasons = []
            if not rec["answerable"] and not m["fallback"]:
                reasons.append("answered an out-of-scope question (missed refusal)")
            if rec["answerable"] and m["fallback"]:
                reasons.append("false refusal" + ("" if rec.get("gold_retrieved") else " (gold chunk NOT retrieved -> retrieval failure)"))
            if m.get("faithfulness") is not None and m["faithfulness"] < 0.5:
                reasons.append(f"low faithfulness {m['faithfulness']:.2f}")
            if m.get("conflation_rate"):
                reasons.append(f"cross-paper conflation ({m['conflation_rate']:.2f} of claims)")
            if not m["format_compliant"]:
                reasons.append("format violation")
            if rec.get("invalid_citations"):
                reasons.append(f"invented citations {rec['invalid_citations']}")
            if reasons:
                fails.append((name, rec, reasons))
    lines = ["# Failure shortlist (pick 2-3 for the report + video, diagnose the ROOT CAUSE)\n"]
    for name, rec, reasons in fails:
        lines.append(f"## {rec['qid']} [{name}] {rec['type']} - {'; '.join(reasons)}\n")
        lines.append(f"**Q:** {rec['question']}\n\n**max_sim:** {rec['max_sim']:.3f} | gold retrieved: "
                     f"{rec.get('gold_retrieved')}\n")
        lines.append(f"**Raw answer:**\n\n> {rec['raw_answer'][:900].replace(chr(10), chr(10) + '> ')}\n")
        if rec["m"].get("verification"):
            for c in rec["m"]["verification"]["claims"]:
                if not c["supported"]:
                    lines.append(f"- unsupported claim (support {c['support']}): {c['claim'][:200]}"
                                 + (" **[conflation]**" if c["conflation"] else ""))
        lines.append("\n**Retrieved:** " + ", ".join(f"{c['chunk_id']}({c['section']}, {c['dense_sim']:.2f})"
                                                    for c in rec["retrieved"]) + "\n")
    open(os.path.join(out_dir, "failure_cases.md"), "w").write("\n".join(lines))
    print(f"\nwrote tables, chart and {len(fails)} failure candidates -> {out_dir}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "base", sys.argv[2] if len(sys.argv) > 2 else "lora")
