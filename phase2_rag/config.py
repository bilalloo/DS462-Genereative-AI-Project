"""Single place for every Phase 2/3 setting. Override any field from the CLI with --set key=value."""
import os
from dataclasses import asdict, dataclass, field

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@dataclass
class RAGConfig:
    # paths
    papers_dir: str = os.path.join(ROOT, "data", "papers")
    chunks_path: str = os.path.join(ROOT, "data", "processed", "chunks.jsonl")
    index_dir: str = os.path.join(ROOT, "indexes")
    benchmark_path: str = os.path.join(ROOT, "eval", "benchmark.jsonl")
    results_dir: str = os.path.join(ROOT, "results", "phase2")

    # chunking (words; 1 word ~ 1.3 bge tokens, so 220 words ~ 290 tokens < 512 limit)
    chunk_words: int = 220
    overlap_words: int = 40
    min_chunk_words: int = 30

    # retrieval
    embed_model: str = "BAAI/bge-small-en-v1.5"
    query_instruction: str = "Represent this sentence for searching relevant passages: "
    top_k: int = 5
    retrieval_mode: str = "hybrid"          # dense | bm25 | hybrid  (hybrid = RRF fusion, bonus)
    rrf_k: int = 60
    candidate_pool: int = 50                # candidates before section boost / fusion
    section_boost: float = 0.05             # added to dense score when chunk section matches query intent
    # fallback: if the best DENSE cosine similarity is below this, refuse without calling the LLM.
    # Calibrate it with `python phase2_rag/evaluate.py --calibrate` (prints the best value).
    sim_threshold: float = 0.60

    # generation
    llm_name: str = "Qwen/Qwen2.5-1.5B-Instruct"
    adapter_path: str = ""                  # Phase 3 LoRA adapter dir; "" = base model
    load_in_4bit: bool = False
    max_new_tokens: int = 350
    max_context_chunks: int = 5
    strict_citations: bool = True           # guardrail: drop invalid citations; uncited answer -> fallback

    # claim verification / faithfulness
    nli_model: str = "cross-encoder/nli-deberta-v3-xsmall"
    nli_threshold: float = 0.5

    extra: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


def parse_overrides(cfg, pairs):
    """--set top_k=3 --set retrieval_mode=dense"""
    for p in pairs or []:
        k, v = p.split("=", 1)
        cur = getattr(cfg, k)
        if isinstance(cur, bool):
            v = v.lower() in ("1", "true", "yes")
        elif isinstance(cur, int):
            v = int(v)
        elif isinstance(cur, float):
            v = float(v)
        setattr(cfg, k, v)
    return cfg
