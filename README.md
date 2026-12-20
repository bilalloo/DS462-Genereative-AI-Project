# DS462 Generative AI Project: Academic Research Copilot (Track 1)

**Team:** Muhammad Bilal (2023395) · Hasnain Ali Ahmed (2023234)
**Course:** DS-462 Generative AI with Large Language Models, GIK Institute, Fall 2026

| Deliverable | Link |
|---|---|
| IEEE report | [`DS462 IEEE Report.pdf`](DS462%20IEEE%20Report.pdf) |
| Video 1: demo and evaluation | [Google Drive videos folder](https://drive.google.com/drive/folders/1Q6HwJ6O7bGLRCHORFcoaF68sS8jan26S) |
| Video 2: code walkthrough | [Google Drive videos folder](https://drive.google.com/drive/folders/1Q6HwJ6O7bGLRCHORFcoaF68sS8jan26S) |
| Trained QLoRA adapter | [v1.0 release: `qwen-lora.zip`](https://github.com/bilalloo/DS462-Genereative-AI-Project/releases/tag/v1.0) (unzip into `checkpoints/phase3/qwen-lora/`) |

An end-to-end assistant that answers questions about 40 open-access arXiv papers on retrieval augmentation, parameter-efficient fine-tuning and hallucination. Every sentence carries a `[PaperID, Section]` citation, and the system answers "Insufficient evidence" when the papers do not cover the question.

| Phase | Folder | What it does |
|---|---|---|
| 1. Foundations | `phase1_transformers/` | Encoder-only, decoder-only and encoder–decoder Transformers written from scratch in PyTorch (no `nn.Transformer`): topic classification, next-token LM, abstract → title |
| 2. Grounding | `phase2_rag/` | PDF ingestion → section-aware chunks → bge-small + FAISS + BM25 hybrid retrieval → similarity gate → cited generation → citation validation and NLI claim checking |
| 3. Adaptation | `phase3_peft/` | Teacher-generated, filtered, hand-checked instruction data → 4-bit QLoRA on Qwen2.5-1.5B-Instruct → adapter plugged back into the RAG pipeline |

Bonus parts: hybrid BM25 + dense retrieval (RRF), a Gradio demo app (`phase2_rag/app.py`), and automated claim-level citation verification (`phase2_rag/verify.py`).

## Results

**Phase 1** (450 held-out abstracts): encoder 80.7% test accuracy · decoder LM test perplexity 169.1 · encoder–decoder test perplexity 152.6.

**Phase 2 retrieval** (34 answerable benchmark questions, 220-word chunks):

| Mode | R@1 | R@5 | Section R@5 | MRR |
|---|---|---|---|---|
| Dense | 0.382 | 0.676 | 0.706 | 0.525 |
| BM25 | 0.529 | 0.853 | 0.882 | 0.662 |
| Hybrid | 0.500 | 0.941 | 0.941 | 0.649 |

**Base RAG vs. LoRA RAG** (44-question benchmark, raw model output):

| Metric | Base | LoRA |
|---|---|---|
| Format compliance | 0.227 | 0.864 |
| Gold-section citation recall | 0.031 | 0.543 |
| Citation precision | 1.000 | 0.609 |
| Faithfulness (NLI) | 0.000 | 0.128 |
| Out-of-scope refusal | 0.70 | 1.00 |
| False refusal (lower is better) | 0.059 | 0.324 |

Fine-tuning taught the model the citation format and made it refuse every out-of-scope question, but it also refuses about a third of answerable questions. The cause is the training set: only 151 examples survived the filters, and half of them are refusals. The report discusses this and the other failure cases in detail.

## Repository layout
```
data/                 fetch_arxiv.py, abstracts (Phase 1), paper metadata, processed chunks, SFT dataset
eval/                 build_benchmark.py, the hand-checked 44-question benchmark
phase1_transformers/  tokenizer, layers (attention, masks), models, training, mask unit tests
phase2_rag/           config, ingestion, retrieval, prompts, LLM wrapper, RAG pipeline, verification,
                      evaluation, ablation, comparison, Gradio app
phase3_peft/          instruction-data builder, review script, QLoRA training
results/              loss curves, metrics, retrieval ablation, Base vs LoRA comparison, failure cases
checkpoints/          trained QLoRA adapter (download qwen-lora.zip from the v1.0 release)
colab_runbook.ipynb   the full run on a Colab T4, with outputs
```

## How to reproduce
1. Open `colab_runbook.ipynb` in Google Colab with a **T4 GPU**.
2. Run the cells from top to bottom. The notebook downloads the papers from arXiv itself, so no dataset needs to be uploaded.
3. Two steps are manual: reviewing `eval/benchmark_review.csv` and `data/sft/val_review.csv`.

Live demo: `python phase2_rag/app.py --share --set sim_threshold=0.60 --set adapter_path=checkpoints/phase3/qwen-lora`

## Notes
- All reported runs use a similarity threshold of 0.60; calibration on the benchmark suggested 0.75.
- The fine-tuning set has 151 examples, below the 300 the project asks for, because the format filter rejected 79% of the teacher's answers.
- PDFs are not included in the repo for copyright reasons; `data/fetch_arxiv.py` downloads them again.

## References
Vaswani et al. 2017 (Transformer) · Lewis et al. 2020 (RAG) · Hu et al. 2022 (LoRA) · Dettmers et al. 2023 (QLoRA) · Xiao et al. 2023 (BGE embeddings) · Cormack et al. 2009 (RRF) · Qwen Team 2024 (Qwen2.5)
