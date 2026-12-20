"""
End-to-end RAG pipeline with guardrails.

    query
      -> Retriever.search (hybrid top-k, section-aware)
      -> GUARD 1  max dense similarity < sim_threshold  => fallback, LLM is NOT called
      -> prompt (system rules + [PaperID, Sec]-tagged context)  -> LLM
      -> GUARD 2  citation validation: citations not in the retrieved context are removed
      -> GUARD 3  (strict) answer with no valid citation left => fallback
      -> optional claim-level verification (verify.py, bonus)

The raw LLM output is kept too, so evaluation can measure what the model itself does
(base vs LoRA) separately from what the guardrails fix.

Usage:  python phase2_rag/rag.py "What are the limitations of LoRA reported in P03?"
        python phase2_rag/rag.py --set adapter_path=checkpoints/phase3/qwen-lora "..."
"""
import argparse
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import RAGConfig, parse_overrides  # noqa: E402
from prompts import (FALLBACK, CITATION_RE, build_messages, detect_task, is_fallback,  # noqa: E402
                     parse_citations, split_claims)


def validate_citations(answer, chunks):
    """Remove citations whose (paper, section) is not among the context chunks."""
    allowed = {(c["paper_id"], c["section"]) for c in chunks}
    invalid = []

    def repl(m):
        key = (m.group(1), m.group(2).strip())
        if key in allowed:
            return f"[{key[0]}, {key[1]}]"
        invalid.append(key)
        return ""

    cleaned = CITATION_RE.sub(repl, answer)
    # malformed citation-like brackets the model sometimes invents: [Doc 3], [Source 2], [Chunk 4]
    for m in re.findall(r"\[(?:doc|source|chunk|passage|ref)[^\]]{0,25}\]", cleaned, re.I):
        invalid.append((m, ""))
    cleaned = re.sub(r"\[(?:doc|source|chunk|passage|ref)[^\]]{0,25}\]", "", cleaned, flags=re.I)
    cleaned =re.sub(r"\s+([.,;])", r"\1", re.sub(r"[ \t]{2,}", " ", cleaned)).strip()
    return cleaned, invalid


class RAGPipeline:
    def __init__(self, cfg: RAGConfig, retriever=None, llm=None, verifier=None):
        from retriever import Retriever
        self.cfg = cfg
        self.retriever = retriever or Retriever(cfg)
        if llm is None:
            from llm import ChatLLM
            llm = ChatLLM(cfg.llm_name, cfg.adapter_path, cfg.load_in_4bit)
        self.llm = llm
        self.verifier = verifier

    def answer(self, question, k=None, verify=False):
        t0 = time.time()
        cfg = self.cfg
        ret = self.retriever.search(question, k=k or cfg.top_k)
        ctx = ret["results"][: cfg.max_context_chunks]
        out = {"question": question, "task": detect_task(question), "retrieved": ctx,
               "max_sim": ret["max_sim"], "section_intent": ret["section_intent"],
               "fallback_reason": None, "invalid_citations": []}

        if ret["max_sim"] < cfg.sim_threshold or not ctx:
            out.update(raw_answer=FALLBACK, answer=FALLBACK, fallback=True,
                       fallback_reason=f"retrieval: max sim {ret['max_sim']:.3f} < {cfg.sim_threshold}")
        else:
            raw = self.llm.chat(build_messages(question, ctx, out["task"]), cfg.max_new_tokens)
            out["raw_answer"] = raw
            if is_fallback(raw):
                out.update(answer=FALLBACK, fallback=True, fallback_reason="model abstained")
            else:
                cleaned, invalid = validate_citations(raw, ctx)
                out["invalid_citations"] = invalid
                if cfg.strict_citations and not parse_citations(cleaned):
                    out.update(answer=FALLBACK, fallback=True, fallback_reason="no valid citation in answer")
                else:
                    out.update(answer=cleaned, fallback=False)
        out["citations"] = parse_citations(out["answer"])
        if verify and self.verifier and not out["fallback"]:
            out["verification"] = self.verifier.verify(out["answer"], ctx)
        out["latency_s"] = round(time.time() - t0, 2)
        return out


def pretty(out):
    lines = [f"Q: {out['question']}", f"(task={out['task']}, max_sim={out['max_sim']:.3f}, "
             f"fallback={out['fallback']} {out['fallback_reason'] or ''})", "", out["answer"], "", "Sources:"]
    for c in out["retrieved"]:
        lines.append(f"  [{c['paper_id']}, {c['section']}] {c['chunk_id']} p{c['page_start']} "
                     f"sim={c['dense_sim']:.3f} - {c['title'][:70]}")
    if out.get("invalid_citations"):
        lines.append(f"Removed invalid citations: {out['invalid_citations']}")
    if out.get("verification"):
        v = out["verification"]
        lines.append(f"Claim verification: {v['supported']}/{v['n_claims']} claims supported")
        for c in v["claims"]:
            lines.append(f"  [{'OK' if c['supported'] else '??'}] {c['claim'][:100]}")
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="+")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--set", action="append")
    a = ap.parse_args()
    cfg = parse_overrides(RAGConfig(), a.set)
    verifier = None
    if a.verify:
        from verify import ClaimVerifier
        verifier = ClaimVerifier(cfg)
    rag = RAGPipeline(cfg, verifier=verifier)
    print(pretty(rag.answer(" ".join(a.question), verify=a.verify)))
