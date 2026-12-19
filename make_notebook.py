"""Generates colab_runbook.ipynb (run once: python make_notebook.py)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []


def md(s):
    C.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    C.append(nbf.v4.new_code_cell(s.strip()))


md("""
# DS462 GenAI Project - Track 1: Academic Research Copilot
End-to-end runbook for **Google Colab (T4 GPU)** or Kaggle. Run top to bottom.
Every step is a separate `!python` call, so GPU memory is freed between steps.

Steps marked **MANUAL** need a human: reviewing the benchmark and the SFT validation split.
""")
md("## 0. Setup\nWork inside Google Drive so nothing is lost if Colab disconnects.")
code("""
from google.colab import drive
drive.mount('/content/drive')
%cd /content/drive/MyDrive
# first time only: upload ds462-genai.zip to MyDrive, then unzip it
# !unzip -q ds462-genai.zip
%cd /content/drive/MyDrive/ds462-genai
!pip install -q -r requirements.txt
!nvidia-smi --query-gpu=name,memory.total --format=csv
""")
md("## 1. Data: arXiv abstracts (Phase 1) + 40 open-access papers (Phase 2/3)")
code("!python data/fetch_arxiv.py --abstracts 1500 --papers 40")
code("!head -c 600 data/abstracts.jsonl; echo; ls data/papers | head; wc -l data/abstracts.jsonl")

md("## 2. Phase 1 - Transformers from scratch\nMask unit tests first, then the three variants.")
code("!python -m pytest phase1_transformers/test_masks.py -q")
code("!python phase1_transformers/train.py --variant encoder --epochs 8")
code("!python phase1_transformers/train.py --variant decoder --epochs 12")
code("!python phase1_transformers/train.py --variant seq2seq --epochs 20")
code("""
from IPython.display import Image, Markdown, display
for v in ['encoder', 'decoder', 'seq2seq']:
    display(Image(f'results/phase1/{v}_loss.png'))
    display(Markdown(open(f'results/phase1/{v}_samples.md').read()))
""")

md("## 3. Phase 2 - RAG pipeline")
code("!python phase2_rag/ingest.py")
code("!python phase2_rag/retriever.py --build")
code('!python phase2_rag/retriever.py --query "What are the limitations of LoRA?"')
code('!python phase2_rag/rag.py --verify "How does LoRA reduce the number of trainable parameters?"')
code('!python phase2_rag/rag.py "What is the capital of Australia?"')

md("""
### 3a. Benchmark (30-50 questions) - **MANUAL**
1. Draft with the LLM.  2. Open `eval/benchmark_review.csv` (Drive -> Google Sheets or Excel), fix or delete bad
rows, add your own cross-paper questions, set `verified` to TRUE.  3. Convert to `eval/benchmark.jsonl`.
""")
code("!python eval/build_benchmark.py --n_answerable 34 --n_cross 6 --set llm_name=Qwen/Qwen2.5-3B-Instruct")
code("# AFTER editing the CSV:\n!python eval/build_benchmark.py --from_csv eval/benchmark_review.csv")

md("### 3b. Calibrate the fallback threshold, retrieval metrics, ablation")
code("!python phase2_rag/evaluate.py --calibrate")
code("# put the printed best threshold here\nTHRESH = 0.60")
code("!python phase2_rag/evaluate.py --retrieval_only --set sim_threshold={THRESH}")
code("!python phase2_rag/ablation.py --chunk_words 120 220 350")
md("### 3c. Base RAG generation evaluation (before fine-tuning)")
code("!python phase2_rag/evaluate.py --tag base --bertscore --set sim_threshold={THRESH}")

md("## 4. Phase 3 - QLoRA")
md("### 4a. Instruction dataset (300-800 examples) - teacher LLM over our corpus")
code("!python phase3_peft/build_sft_dataset.py --n 650 --teacher Qwen/Qwen2.5-3B-Instruct --batch_size 8")
md("**MANUAL:** open `data/sft/val_review.csv`, mark every row `Y` (correct, edits allowed) or `N` (wrong). Then:")
code("!python phase3_peft/apply_review.py")
md("### 4b. Train")
code("!python phase3_peft/train_qlora.py --r 16 --alpha 32 --epochs 2")
code("""
import json
display(Image('results/phase3/qwen-lora_loss.png'))
log = json.load(open('results/phase3/qwen-lora_train_log.json'))
print({k: v for k, v in log.items() if k != 'log_history'})
""")
md("### 4c. Before-vs-after on the SAME benchmark")
code("!python phase2_rag/evaluate.py --tag lora --bertscore --set sim_threshold={THRESH} --set adapter_path=checkpoints/phase3/qwen-lora")
code("""
!python phase2_rag/compare.py base lora
display(Image('results/comparison/comparison_bars.png'))
display(Markdown(open('results/comparison/per_type.md').read()))
""")
code("!head -c 4000 results/comparison/failure_cases.md")

md("## 5. Live demo (Gradio, bonus) - use this for Video 1")
code("!python phase2_rag/app.py --share --set sim_threshold={THRESH} --set adapter_path=checkpoints/phase3/qwen-lora")

nb["cells"] = C
nb["metadata"] = {"accelerator": "GPU", "colab": {"provenance": []},
                  "kernelspec": {"name": "python3", "display_name": "Python 3"}}
nbf.write(nb, "colab_runbook.ipynb")
print("wrote colab_runbook.ipynb")
