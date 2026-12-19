# DS462 GenAI Project: Academic Research Copilot (Track 1)

An end-to-end, domain-specific GenAI system that digests arXiv papers, answers questions about them, extracts baselines and limitations, and drafts related-work paragraphs. Every claim carries a `[PaperID, Section]` citation.

| Phase | Folder | What it does |
|---|---|---|
| 1. Foundations | `phase1_transformers/` | Encoder-only, decoder-only and encoder–decoder Transformers written from scratch in PyTorch: topic classification, next-token LM, abstract → TL;DR |
| 2. Grounding | `phase2_rag/` | PDF ingestion → section-aware chunks → bge-small + FAISS (+ BM25 hybrid) → cited generation with a similarity-threshold fallback → evaluation |
| 3. Adaptation | `phase3_peft/` | Synthetic plus manually verified instruction set → 4-bit QLoRA on Qwen2.5-1.5B-Instruct → adapter plugged back into the RAG pipeline |

Bonus parts: hybrid BM25 + dense retrieval (RRF), a Gradio UI (`phase2_rag/app.py`), and automated claim-level citation verification with NLI (`phase2_rag/verify.py`).

## Quick start (Colab T4)
1. Upload this folder (or the zip) to Google Drive.
2. Open `colab_runbook.ipynb` and pick Runtime → T4 GPU.
3. Run the cells from top to bottom. Two steps are **manual**: reviewing the benchmark CSV and reviewing the SFT validation CSV.

Offline smoke test (CPU, about a minute): `python phase1_transformers/test_masks.py && python phase1_transformers/train.py --synthetic --epochs 2`

## Repository layout
```
data/fetch_arxiv.py              arXiv API -> abstracts.jsonl (Phase 1), papers/P01..P40.pdf + metadata.json + refs.bib
phase1_transformers/
  tokenizer.py                   word-level tokenizer from scratch (<pad>=0 <unk> <bos> <eos> <cls>)
  layers.py                      sinusoidal PE, scaled dot-product MHA, FFN, Pre-LN blocks, padding/causal masks
  models.py                      EncoderClassifier, DecoderLM, Seq2SeqTransformer (+ generation)
  data.py, train.py              datasets, training loop, loss curves, sanity checks
  test_masks.py                  proves causality and padding invariance
phase2_rag/
  config.py                      every setting in one dataclass (override with --set key=value)
  ingest.py                      PyMuPDF parse, clean, section detection, overlapping chunks + metadata
  retriever.py                   FAISS IndexFlatIP (cosine), BM25, RRF hybrid, section-aware boost, paper filter
  prompts.py                     system prompt, [PaperID, Sec] context tags, citation parsing (shared with Phase 3)
  llm.py                         HF chat model (+ optional LoRA adapter)
  rag.py                         pipeline + guardrails (threshold fallback, citation validation, strict mode)
  verify.py                      NLI claim verification: faithfulness, cross-paper conflation
  evaluate.py                    Recall@k/MRR/section-Recall@k, threshold calibration, generation metrics
  ablation.py                    chunk size x retrieval mode x k
  compare.py                     Base vs LoRA tables (md + LaTeX), chart, failure shortlist
  app.py                         Gradio demo
eval/build_benchmark.py          draft -> manual review CSV -> eval/benchmark.jsonl
phase3_peft/
  build_sft_dataset.py           teacher-LLM pipeline with automatic filters + negatives + leakage guard
  apply_review.py                applies your manual review of the validation split
  train_qlora.py                 NF4 QLoRA, completion-only loss, logs r/alpha/targets/trainable %, loss curve
report/                          IEEE LaTeX report (auto-includes the generated tables/figures)
docs/VIDEO_PLAN.md               timing and who-explains-what for both videos
```

## Key design decisions
- **Citations are `[PaperID, Section]`** (the Track 1 format). Every context chunk is shown under its tag, so the model only has to copy tags. Citations not in the context are removed by `validate_citations`. In strict mode, an answer left with no valid citation becomes the fallback.
- **Chunks never cross sections**, so a chunk's section label is always correct for citation. The default is 220 words with 40 words of overlap (about 290 bge tokens, under the 512 limit).
- **Fallback threshold** is applied to the top-1 *dense* cosine similarity (BM25 scores have no fixed scale). It is calibrated on the benchmark (`evaluate.py --calibrate`), which picks the value that maximises balanced accuracy between answerable and out-of-scope questions.
- **Same prompt for training and inference**: Phase 3 builds its examples with `prompts.build_messages`, so the adapter learns the exact format it is used with.
- **Base vs LoRA is measured on the raw model output** (before guardrails), so the comparison reflects the model itself. Guarded numbers are reported next to it.
- **Leakage guard**: benchmark gold chunks are excluded from the SFT data.

## Reproducing the results
```
python data/fetch_arxiv.py --abstracts 1500 --papers 40
python phase1_transformers/train.py --variant all
python phase2_rag/ingest.py && python phase2_rag/retriever.py --build
python eval/build_benchmark.py --set llm_name=Qwen/Qwen2.5-3B-Instruct   # then review the CSV
python eval/build_benchmark.py --from_csv eval/benchmark_review.csv
python phase2_rag/evaluate.py --calibrate
python phase2_rag/evaluate.py --retrieval_only --set sim_threshold=<tau>
python phase2_rag/ablation.py
python phase2_rag/evaluate.py --tag base --set sim_threshold=<tau>
python phase3_peft/build_sft_dataset.py --n 650                          # then review data/sft/val_review.csv
python phase3_peft/apply_review.py
python phase3_peft/train_qlora.py
python phase2_rag/evaluate.py --tag lora --set sim_threshold=<tau> --set adapter_path=checkpoints/phase3/qwen-lora
python phase2_rag/compare.py base lora
python phase2_rag/app.py --share --set adapter_path=checkpoints/phase3/qwen-lora
```

## References
- Vaswani et al., *Attention Is All You Need*, 2017. Rush, *The Annotated Transformer*, 2018. Karpathy, *minGPT*. Phase 1 follows these; no `nn.Transformer` or `nn.MultiheadAttention` is used.
- Lewis et al., *Retrieval-Augmented Generation*, 2020. Xiao et al., *C-Pack / BGE embeddings*, 2023. Cormack et al., *Reciprocal Rank Fusion*, 2009.
- Hu et al., *LoRA*, 2021. Dettmers et al., *QLoRA*, 2023.
