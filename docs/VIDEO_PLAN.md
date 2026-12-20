# Video plan (12-minute hard cap per video; aim for about 9 minutes)

The rubric penalises "members read AI comments off a script". These are **talking points and timings, not a script**. Each person should explain the code in their own words, and be ready for the viva questions at the end.

Ownership split for a group of 3 (for 2 people, merge Members B and C):

| Member | Owns (writes / modifies / explains) |
|---|---|
| **A: Muhammad Bilal** | Phase 1: `phase1_transformers/*`, `data/fetch_arxiv.py` |
| **B** | Phase 2: `ingest.py`, `retriever.py`, `prompts.py`, `rag.py`, `app.py` |
| **C** | Phase 3 + evaluation: `build_sft_dataset.py`, `train_qlora.py`, `verify.py`, `evaluate.py`, `compare.py` |

Before recording, each member should change something real in their own files (a hyperparameter, a comment, an extra test) and be able to say *why* each line exists. Line numbers below refer to the files as delivered and will shift if you edit them.

---

## Video 1: System demo + evaluation (target 9:00)

| Time | Who | What is on screen | Points to make |
|---|---|---|---|
| 0:00–0:45 | A | Architecture figure from the report | The problem (cited answers over 40 arXiv papers) and the three phases. The final system is RAG + the QLoRA adapter. |
| 0:45–3:30 | B | Gradio app (`app.py --set adapter_path=...`) | **Normal queries:** a method question ("How does LoRA reduce trainable parameters?") and a limitations question; point out the section intent and the `[Pxx, Sec]` citations. Open the sources panel and show that the cited chunk really says it. **Extraction:** "List the baselines used in P0x". **Related work:** "Write a short related-work paragraph on hallucination detection". |
| 3:30–4:45 | B | Same app | **Edge cases:** a question that names a paper that isn't in the corpus; a vague question; move the threshold slider to show the fallback switching on and off. **Out of scope:** "capital of Australia", "ibuprofen dose for a child". The fallback triggers *before* the LLM is called (show the max-sim value). |
| 4:45–7:00 | C | `results/comparison/comparison_bars.png`, the comparison table, `per_type.md`, the threshold histogram, the retrieval ablation | Benchmark size and how it was verified. Retrieval: Recall@k / MRR and why hybrid helps. Base vs LoRA: which metrics moved and **why**. Say honestly which metrics did *not* improve. |
| 7:00–9:00 | C (+A) | `failure_cases.md`, two or three cases | For each case: the question, the wrong output, the **root cause** (parsing → chunking → retrieval → generation), and the fix. Show the NLI verifier flagging a conflation if you have one. |

Demo checklist: run each query once beforehand so the models are warm, keep latency visible, and record in 1080p with the browser zoomed to 125%.

---

## Video 2: Code walkthrough (target 10:00, everyone on camera or audio)

### Member A: Phase 1 (3:00)
- `layers.py:25–38`: the padding mask has shape (B,1,1,S) and the causal mask is `torch.tril` with shape (1,1,T,T). Explain why the decoder ANDs them together and why they broadcast to (B,H,T,S).
- `layers.py:74–89`: scaled dot-product attention. Explain the √d_k scaling, `masked_fill(~mask, -inf)`, and why `nan_to_num` is needed for fully masked rows.
- `layers.py:92–119`: multi-head attention. Walk the `_split` reshape (B,T,D)→(B,H,T,Dh), the concat back, and how `kv=memory` turns it into cross-attention.
- `layers.py:154–175`: the decoder block. Self-attention takes the causal mask; cross-attention takes the **source** padding mask.
- Show `test_masks.py` running: the causality and padding-invariance tests pass.
- About 20 seconds on the loss curves and one sanity-check sample.

### Member B: Phase 2 (3:30)
- `ingest.py:100–150`: heading detection and canonical sections. Explain why an unknown numbered heading becomes "Method", and why parsing stops at References.
- `ingest.py:156–197`: chunking happens *within* a section. Explain step = chunk − overlap, why there is overlap, and the metadata fields.
- `retriever.py:111–160`: FAISS inner product on normalised vectors equals cosine; the section-intent boost; the paper filter; RRF fusion. Explain why the threshold uses only the dense score.
- `prompts.py:12–58`: the system rules and how every context block is labelled with its citation tag.
- `rag.py:30–90`: guard 1 (the threshold), guard 2 (`validate_citations`), guard 3 (strict mode).

### Member C: Phase 3 + evaluation (3:30)
- `build_sft_dataset.py`: question generation → retrieval context with the source chunk inserted → teacher answer → the four filters → negatives → leakage guard. Show the val-review CSV that you checked by hand.
- `train_qlora.py:32–45`: chat template, and `labels = -100` on the prompt tokens (loss on the answer only).
- `train_qlora.py:116–140`: NF4 + double quantisation, `LoraConfig` (r, α, targets), the fp32 cast of the trainable weights, and the printed trainable %.
- `train_qlora.py:142–150`: effective batch, cosine LR, paged 8-bit AdamW.
- `verify.py`: how a claim is checked against its cited chunks with NLI, and how conflation is detected.

---

## Viva prep: questions you should each be able to answer
1. What happens if you remove the causal mask in the decoder at training time? (Train loss collapses because the model can copy the next token; generation then fails.)
2. Why divide by √d_k? What breaks with fp16 and −inf for a fully padded row?
3. Shape of Q, K, V and of the attention weights in cross-attention when the source has length S and the target has length T.
4. Pre-LN vs Post-LN: why did we choose Pre-LN?
5. Top-k from 5 to 1: what happens to recall, faithfulness and latency? What does raising τ do to false refusals?
6. Chunk size 120 vs 350: what is the trade-off?
7. LoRA: what are A and B, why is B initialised to zero, what does α/r do, and what happens with r = 64 or r = 2?
8. Why QLoRA (NF4 + double quantisation) on a T4? Why can't we use bf16 there?
9. Why is the loss masked on the prompt tokens?
10. How do you know the adapter didn't just memorise the benchmark? (Leakage guard: gold chunks are excluded.)
