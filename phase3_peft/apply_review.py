"""
Apply your manual review of the validation split.

In data/sft/val_review.csv set the `verified` column to:
    Y      example is correct (you may also edit `assistant_answer` - your edit is kept)
    N      example is wrong -> removed
Then:  python phase3_peft/apply_review.py
Writes data/sft/val.jsonl (verified rows only) and prints how many you checked/fixed/removed
(report these numbers in the IEEE report).
"""
import csv
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "data", "sft")

if __name__ == "__main__":
    val = [json.loads(l) for l in open(os.path.join(D, "val.jsonl"))]
    if not os.path.exists(os.path.join(D, "val_unreviewed.jsonl")):
        os.replace(os.path.join(D, "val.jsonl"), os.path.join(D, "val_unreviewed.jsonl"))
    else:
        val = [json.loads(l) for l in open(os.path.join(D, "val_unreviewed.jsonl"))]
    rows = list(csv.DictReader(open(os.path.join(D, "val_review.csv"))))
    kept, removed, edited, unchecked = [], 0, 0, 0
    for r in rows:
        ex = val[int(r["idx"])]
        v = r["verified"].strip().upper()
        if v == "N":
            removed += 1
            continue
        if v != "Y":
            unchecked += 1
            continue
        if r["assistant_answer"].strip() != ex["messages"][2]["content"].strip():
            ex["messages"][2]["content"] = r["assistant_answer"].strip()
            edited += 1
        ex["verified"] = True
        kept.append(ex)
    with open(os.path.join(D, "val.jsonl"), "w") as f:
        for ex in kept:
            f.write(json.dumps(ex) + "\n")
    summary = {"reviewed": len(rows) - unchecked, "kept": len(kept), "edited": edited, "removed": removed,
               "unchecked_dropped": unchecked}
    json.dump(summary, open(os.path.join(D, "review_summary.json"), "w"), indent=2)
    print(summary)
