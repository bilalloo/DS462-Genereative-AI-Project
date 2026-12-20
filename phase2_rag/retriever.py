"""
Indexing + retrieval.

  build_index(cfg)  : embeds every chunk with bge-small-en-v1.5 (L2-normalised), stores a FAISS
                      IndexFlatIP (inner product on unit vectors = cosine similarity) + BM25 tokens.
  Retriever.search  : dense | bm25 | hybrid (Reciprocal Rank Fusion, bonus) top-k, with
                      section-aware boosting and an explicit paper filter ("in P07 ...").

The fallback decision always uses the best DENSE cosine score (`max_sim`), because BM25 scores
are not on a fixed scale and cannot be thresholded across queries.

Usage:  python phase2_rag/retriever.py --build      (after ingest.py)
        python phase2_rag/retriever.py --query "What baselines does P03 compare against?"
"""
import argparse
import json
import os
import pickle
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import RAGConfig, parse_overrides  # noqa: E402
from ingest import load_chunks  # noqa: E402

# query words -> sections that usually hold the answer (Track 1: section-aware retrieval)
SECTION_INTENT = [
    (r"\b(limitation|weakness|drawback|shortcoming|future work|fail)", {"Limitations", "Conclusion", "Discussion"}),
    (r"\b(baseline|compare[ds]? (against|with|to)|outperform|benchmark|dataset|metric|accuracy|score|f1|bleu|rouge)",
     {"Experiments", "Results"}),
    (r"\b(result|finding|improv|gain|ablation|perform)", {"Results", "Experiments", "Abstract"}),
    (r"\b(method|approach|architecture|how does|propose|algorithm|objective|loss function|train)",
     {"Method", "Abstract"}),
    (r"\b(related work|prior work|previous work|earlier)", {"Related Work", "Introduction"}),
    (r"\b(motivation|problem|why|contribution|main idea|summar)", {"Abstract", "Introduction", "Conclusion"}),
]
_BM25_TOKEN = re.compile(r"[a-z0-9]+")
STOP = set("the a an of to in and or for on with by is are was were be this that these those as at from it its "
           "we our their which what how does do paper papers".split())


def bm25_tokenize(text):
    return [t for t in _BM25_TOKEN.findall(text.lower()) if t not in STOP]


def query_sections(q):
    secs = set()
    for pat, s in SECTION_INTENT:
        if re.search(pat, q.lower()):
            secs |= s
    return secs


class Embedder:
    def __init__(self, name, instruction=""):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(name)
        self.instruction = instruction

    def encode_docs(self, texts, bs=64):
        return self.model.encode(texts, batch_size=bs, normalize_embeddings=True,
                                 show_progress_bar=len(texts) > 200, convert_to_numpy=True).astype("float32")

    def encode_query(self, q):
        return self.model.encode([self.instruction + q], normalize_embeddings=True,
                                 convert_to_numpy=True).astype("float32")


def build_index(cfg, embedder=None):
    import faiss
    from rank_bm25 import BM25Okapi
    chunks = load_chunks(cfg.chunks_path)
    embedder = embedder or Embedder(cfg.embed_model, cfg.query_instruction)
    X = embedder.encode_docs([c["embed_text"] for c in chunks])
    index = faiss.IndexFlatIP(X.shape[1])
    index.add(X)
    os.makedirs(cfg.index_dir, exist_ok=True)
    faiss.write_index(index, os.path.join(cfg.index_dir, "dense.faiss"))
    toks = [bm25_tokenize(c["embed_text"]) for c in chunks]
    with open(os.path.join(cfg.index_dir, "bm25.pkl"), "wb") as f:
        pickle.dump(BM25Okapi(toks), f)
    with open(os.path.join(cfg.index_dir, "meta.json"), "w") as f:
        json.dump({"embed_model": cfg.embed_model, "n": len(chunks), "dim": int(X.shape[1]),
                   "chunk_words": cfg.chunk_words, "overlap_words": cfg.overlap_words,
                   "chunks_path": cfg.chunks_path}, f, indent=2)
    print(f"indexed {len(chunks)} chunks (dim {X.shape[1]}) -> {cfg.index_dir}")
    return index


class Retriever:
    def __init__(self, cfg, embedder=None):
        import faiss
        self.cfg = cfg
        self.chunks = load_chunks(cfg.chunks_path)
        self.index = faiss.read_index(os.path.join(cfg.index_dir, "dense.faiss"))
        assert self.index.ntotal == len(self.chunks), "index and chunks.jsonl out of sync: rebuild the index"
        with open(os.path.join(cfg.index_dir, "bm25.pkl"), "rb") as f:
            self.bm25 = pickle.load(f)
        self.embedder = embedder or Embedder(cfg.embed_model, cfg.query_instruction)
        self.paper_ids = sorted({c["paper_id"] for c in self.chunks})

    def dense_scores(self, q):
        qv = self.embedder.encode_query(q)
        sims, idx = self.index.search(qv, len(self.chunks))      # exact search, corpus is small
        out = np.empty(len(self.chunks), dtype="float32")
        out[idx[0]] = sims[0]
        return out

    def search(self, query, k=None, mode=None, use_sections=True):
        cfg = self.cfg
        k = k or cfg.top_k
        mode = mode or cfg.retrieval_mode
        dense = self.dense_scores(query)
        max_sim = float(dense.max())

        # explicit paper mention ("P07", "paper 7") -> restrict candidates to those papers
        mentioned = {f"P{int(n):02d}" for n in re.findall(r"\bP(?:aper\s*)?0?(\d{1,2})\b", query, re.I)}
        mentioned &= set(self.paper_ids)
        allowed = np.array([(not mentioned) or c["paper_id"] in mentioned for c in self.chunks])

        boost = np.zeros(len(self.chunks), dtype="float32")
        secs = query_sections(query) if use_sections else set()
        if secs:
            boost = np.array([cfg.section_boost if c["section"] in secs else 0.0 for c in self.chunks],
                             dtype="float32")

        dense_b = np.where(allowed, dense + boost, -1e9)
        if mode == "dense":
            final = dense_b
        else:
            bm = np.array(self.bm25.get_scores(bm25_tokenize(query)), dtype="float32")
            bm = np.where(allowed, bm, -1e9)
            if mode == "bm25":
                final = bm + boost * (bm.max() if bm.max() > 0 else 1)
            else:  # hybrid: Reciprocal Rank Fusion  score = sum 1/(rrf_k + rank)
                rd = np.argsort(-dense_b)[: cfg.candidate_pool]
                rb = np.argsort(-bm)[: cfg.candidate_pool]
                final = np.full(len(self.chunks), -1e9, dtype="float32")
                fused = {}
                for rank, i in enumerate(rd):
                    fused[i] = fused.get(i, 0) + 1.0 / (cfg.rrf_k + rank + 1)
                for rank, i in enumerate(rb):
                    fused[i] = fused.get(i, 0) + 1.0 / (cfg.rrf_k + rank + 1)
                for i, s in fused.items():
                    final[i] = s
        order = [i for i in np.argsort(-final)[:k] if final[i] > -1e8]
        results = []
        for rank, i in enumerate(order, 1):
            c = dict(self.chunks[i])
            c.update(rank=rank, score=float(final[i]), dense_sim=float(dense[i]))
            results.append(c)
        return {"query": query, "results": results, "max_sim": max_sim,
                "section_intent": sorted(secs), "paper_filter": sorted(mentioned)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--query")
    ap.add_argument("--set", action="append")
    a = ap.parse_args()
    cfg = parse_overrides(RAGConfig(), a.set)
    if a.build:
        build_index(cfg)
    if a.query:
        r = Retriever(cfg).search(a.query)
        print(f"max dense sim {r['max_sim']:.3f} | section intent {r['section_intent']}")
        for c in r["results"]:
            print(f"{c['rank']}. {c['chunk_id']} [{c['paper_id']}, {c['section']}] p{c['page_start']} "
                  f"score={c['score']:.4f} sim={c['dense_sim']:.3f} :: {c['text'][:110]}")
