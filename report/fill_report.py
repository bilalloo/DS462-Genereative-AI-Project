"""
Turn result files into LaTeX snippets + copy figures into report/figures/.
Run after the experiments:  python report/fill_report.py
Missing results produce clearly marked placeholder rows, so the report always compiles.
"""
import json
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "report", "generated")
FIG = os.path.join(ROOT, "report", "figures")
os.makedirs(OUT, exist_ok=True)
os.makedirs(FIG, exist_ok=True)


def jload(*p):
    path = os.path.join(R, *p)
    return json.load(open(path)) if os.path.exists(path) else None


def w(name, text):
    open(os.path.join(OUT, name), "w").write(text)


def copy(src, dst):
    s = os.path.join(R, src)
    if os.path.exists(s):
        shutil.copy(s, os.path.join(FIG, dst))
        return True
    return False


def f(v, d=3):
    return "--" if v is None else f"{v:.{d}f}"


# ---- Phase 1 table
rows = []
for v, name, metric in (("encoder", "Encoder-only (BERT-style)", "test_acc"),
                        ("decoder", "Decoder-only (GPT-style)", "test_ppl"),
                        ("seq2seq", "Enc--Dec (T5-style)", "test_ppl")):
    h = jload("phase1", f"{v}_history.json")
    if h:
        m = f"Acc {h['test_acc']:.3f}" if metric == "test_acc" else f"PPL {h['test_ppl']:.1f}"
        rows.append(f"{name} & {h['params']/1e6:.2f}M & {h['history'][-1]['train_loss']:.3f} & "
                    f"{min(x['val_loss'] for x in h['history']):.3f} & {m} \\\\")
    else:
        rows.append(f"{name} & -- & -- & -- & \\textit{{run train.py}} \\\\")
    copy(f"phase1/{v}_loss.png", f"p1_{v}_loss.png")
w("phase1_table.tex", "\n".join([
    r"\begin{table}[t]", r"\centering", r"\caption{Phase 1 models ($d_{model}{=}192$, 3 layers, 4 heads, "
    r"$d_{ff}{=}768$, max length 192) on held-out test splits.}", r"\label{tab:phase1}", r"\small",
    r"\begin{tabular}{lcccc}", r"\toprule", r"Variant & Params & Train loss & Best val & Test \\", r"\midrule",
    *rows, r"\bottomrule", r"\end{tabular}", r"\end{table}"]) + "\n")

# ---- Phase 2 retrieval table
rm = jload("phase2", "retrieval_metrics.json")
rows = []
for mode in ("dense", "bm25", "hybrid"):
    m = (rm or {}).get(mode)
    rows.append(f"{mode} & " + (" & ".join(f(m.get(k)) for k in ("recall@1", "recall@3", "recall@5",
                                                                     "section_recall@5", "mrr")) if m else
                                " & ".join(["--"] * 5)) + r" \\")
w("retrieval_table.tex", "\n".join([
    r"\begin{table}[t]", r"\centering", r"\caption{Retrieval on the answerable benchmark questions (220-word chunks).}",
    r"\label{tab:retr}", r"\small", r"\begin{tabular}{lccccc}", r"\toprule",
    r"Mode & R@1 & R@3 & R@5 & Sec-R@5 & MRR \\", r"\midrule", *rows, r"\bottomrule", r"\end{tabular}",
    r"\end{table}"]) + "\n")
ab = os.path.join(R, "phase2", "ablation_tex.tex")
if os.path.exists(ab):
    shutil.copy(ab, os.path.join(OUT, "ablation_table.tex"))
else:
    w("ablation_table.tex", r"\begin{table}[t]\centering\caption{Retrieval ablation (run ablation.py).}"
      r"\label{tab:retrieval}\small\begin{tabular}{rlccccc}\toprule Words & Mode & R@1 & R@3 & R@5 & Sec-R@5 & MRR\\"
      r"\midrule -- & -- & -- & -- & -- & -- & --\\\bottomrule\end{tabular}\end{table}" + "\n")
copy("phase2/threshold_calibration.png", "threshold.png")
copy("phase2/ablation_recall.png", "ablation_recall.png")

# ---- Phase 3 hyperparameters
lg = jload("phase3", "qwen-lora_train_log.json")
sft = None
p = os.path.join(ROOT, "data", "sft", "stats.json")
if os.path.exists(p):
    sft = json.load(open(p))
rv = None
p = os.path.join(ROOT, "data", "sft", "review_summary.json")
if os.path.exists(p):
    rv = json.load(open(p))
def g(k, fmt="{}"):
    return fmt.format(lg[k]) if lg and lg.get(k) is not None else "--"
hp = [
    ("Base model", g("base_model").replace("_", r"\_")),
    ("Quantisation", g("quantization")),
    ("LoRA rank $r$ / $\\alpha$", f"{g('r')} / {g('alpha')}"),
    ("Scaling $\\alpha/r$", g("scaling_alpha_over_r")),
    ("Dropout", g("lora_dropout")),
    ("Target modules", ", ".join(m.replace("_proj", "") for m in lg["target_modules"]) if lg else "--"),
    ("Trainable params", f"{lg['trainable_params']/1e6:.2f}M ({lg['trainable_pct']:.2f}\\%)" if lg else "--"),
    ("LR / schedule", f"{g('lr')} / cosine, 5\\% warm-up"),
    ("Effective batch / epochs", f"{g('effective_batch')} / {g('epochs')}"),
    ("Train / val examples", f"{g('train_examples')} / {g('val_examples')}"),
    ("Final val loss", g("final_eval_loss", "{:.3f}")),
    ("GPU / time / peak VRAM", f"{g('gpu')} / {g('train_minutes')} min / {g('peak_vram_gb')} GB"),
]
w("lora_table.tex", "\n".join([
    r"\begin{table}[t]", r"\centering", r"\caption{QLoRA configuration and training log.}", r"\label{tab:lora}",
    r"\small", r"\begin{tabular}{ll}", r"\toprule", *[f"{a} & {b} \\\\" for a, b in hp], r"\bottomrule",
    r"\end{tabular}", r"\end{table}"]) + "\n")
copy("phase3/qwen-lora_loss.png", "lora_loss.png")
bt = (sft or {}).get("by_type", {})
w("sft_stats.tex", (
    f"The final set has {sft['train'] + sft['val']} examples ({bt.get('qa', 0)} QA, {bt.get('extract', 0)} extraction, "
    f"{bt.get('related_work', 0)} related-work, {bt.get('abstain', 0)} abstention). "
    f"The automatic filters rejected {sum(sft['rejected_positives'].values())} teacher answers "
    f"({', '.join(f'{k}: {v}' for k, v in sft['rejected_positives'].items())}). "
    if sft else r"\textit{[dataset statistics: run build\_sft\_dataset.py]} ")
  + (f"We manually reviewed all {rv['reviewed']} validation examples, editing {rv['edited']} and removing {rv['removed']}."
     if rv else r"\textit{[review numbers: run apply\_review.py]}") + "\n")

# ---- comparison
cmp_tex = os.path.join(R, "comparison", "comparison_table.tex")
if os.path.exists(cmp_tex):
    shutil.copy(cmp_tex, os.path.join(OUT, "comparison_table.tex"))
else:
    w("comparison_table.tex", r"\begin{table}[t]\centering\caption{Base vs.\ LoRA RAG (run compare.py).}"
      r"\label{tab:ablation}\small\begin{tabular}{lccc}\toprule Metric & Base & LoRA & $\Delta$\\\midrule"
      r"-- & -- & -- & --\\\bottomrule\end{tabular}\end{table}" + "\n")
copy("comparison/comparison_bars.png", "comparison_bars.png")
print("generated:", sorted(os.listdir(OUT)), "\nfigures:", sorted(os.listdir(FIG)))

# fit every generated table to the column width
for fn in os.listdir(OUT):
    pth = os.path.join(OUT, fn)
    t = open(pth).read()
    if r"\begin{tabular}" in t and r"\resizebox" not in t:
        t = t.replace(r"\begin{tabular}", r"\resizebox{\linewidth}{!}{\begin{tabular}", 1)
        t = t.replace(r"\end{tabular}", r"\end{tabular}}", 1)
        open(pth, "w").write(t)
