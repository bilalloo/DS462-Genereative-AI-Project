# Base RAG vs LoRA RAG (44 questions)

Raw = model output before guardrails; Guarded = after citation validation / fallback.

| Metric | Base (raw) | LoRA (raw) | Delta | Base (guarded) | LoRA (guarded) |
|---|---|---|---|---|---|
| Format compliance (higher better) | 0.227 | 0.864 | +0.636 | 1.000 | 0.955 |
| Citation validity (higher better) | 1.000 | 0.979 | -0.021 | 1.000 | 1.000 |
| [PaperID, Sec] citation precision (higher better) | 1.000 | 0.609 | -0.391 | 1.000 | 0.610 |
| Gold-section citation recall (higher better) | 0.031 | 0.543 | +0.512 | 1.000 | 0.658 |
| Faithfulness (NLI claim support) (higher better) | 0.000 | 0.128 | +0.128 | - | - |
| Cross-paper conflation rate (lower better) | 0.000 | 0.000 | +0.000 | - | - |
| ROUGE-L F1 (higher better) | 0.351 | 0.379 | +0.028 | 0.438 | 0.375 |
| BERTScore F1 (higher better) | 0.353 | 0.289 | -0.064 | - | - |
| Out-of-scope refusal accuracy (higher better) | 0.700 | 1.000 | +0.300 | 1.000 | 1.000 |
| False refusal rate (lower better) | 0.059 | 0.324 | +0.265 | 0.971 | 0.441 |
| Avg latency (s) | 4.195 | 4.650 | | | |
