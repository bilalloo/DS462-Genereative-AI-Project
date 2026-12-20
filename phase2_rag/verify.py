"""
Automated claim-level citation verification (bonus) and the faithfulness metric.

For every claim (sentence/bullet) in an answer:
  * cited chunks = context chunks whose (paper, section) matches the claim's citations
  * supported    = an NLI cross-encoder says some cited chunk ENTAILS the claim
                   (premise = chunk text window, hypothesis = claim without citations)
  * conflation   = not supported by its cited chunks, but entailed by a chunk of a
                   DIFFERENT paper in the context  -> Track 1 "cross-paper conflation" error
  * uncited      = claim has no citation at all

Faithfulness = supported claims / all claims.
If the NLI model cannot be loaded, a lexical fallback is used (fraction of claim content
words found in the cited chunk >= 0.6); the report must state which one was used.
"""
import re

from prompts import parse_citations, split_claims, strip_citations

_W = re.compile(r"[a-z0-9]+")
_STOP = set("the a an of to in and or for on with by is are was were be this that these as at from it its "
            "we our their which also can than more most such into".split())


def content_words(t):
    return [w for w in _W.findall(t.lower()) if w not in _STOP and len(w) > 2]


def windows(text, size=120, stride=60):
    w = text.split()
    if len(w) <= size:
        return [text]
    return [" ".join(w[i:i + size]) for i in range(0, len(w) - size // 2, stride)]


class ClaimVerifier:
    def __init__(self, cfg, use_nli=True):
        self.cfg = cfg
        self.nli = None
        self.mode = "lexical"
        if use_nli:
            try:
                from sentence_transformers import CrossEncoder
                self.nli = CrossEncoder(cfg.nli_model)
                # label order for cross-encoder/nli-deberta-v3-*: contradiction, entailment, neutral
                labels = getattr(self.nli.model.config, "id2label", {0: "contradiction", 1: "entailment", 2: "neutral"})
                self.ent_idx = [i for i, l in labels.items() if "entail" in l.lower()][0]
                self.mode = "nli"
            except Exception as e:  # noqa: BLE001
                print(f"[verify] NLI model unavailable ({e}); using lexical support check")

    def support_score(self, claim, chunk_text):
        if self.nli is not None:
            import numpy as np
            pairs = [(w, claim) for w in windows(chunk_text)]
            logits = self.nli.predict(pairs, convert_to_numpy=True)
            probs = np.exp(logits) / np.exp(logits).sum(-1, keepdims=True)
            return float(probs[:, self.ent_idx].max())
        cw = content_words(claim)
        if not cw:
            return 1.0
        doc = set(content_words(chunk_text))
        return sum(w in doc for w in cw) / len(cw)

    def threshold(self):
        return self.cfg.nli_threshold if self.mode == "nli" else 0.6

    def verify(self, answer, context_chunks):
        res = []
        for claim in split_claims(answer):
            cits = set(parse_citations(claim))
            text = strip_citations(claim)
            if len(content_words(text)) < 2:          # headers / fragments
                continue
            cited = [c for c in context_chunks if (c["paper_id"], c["section"]) in cits]
            best_cited = max((self.support_score(text, c["text"]) for c in cited), default=0.0)
            supported = best_cited >= self.threshold()
            conflation = False
            if not supported and cits:
                cited_papers = {p for p, _ in cits}
                others = [c for c in context_chunks if c["paper_id"] not in cited_papers]
                best_other = max((self.support_score(text, c["text"]) for c in others), default=0.0)
                conflation = best_other >= self.threshold()
            res.append({"claim": claim, "citations": sorted(cits), "uncited": not cits,
                        "support": round(best_cited, 3), "supported": supported, "conflation": conflation})
        n = len(res)
        return {"mode": self.mode, "n_claims": n, "supported": sum(r["supported"] for r in res),
                "faithfulness": (sum(r["supported"] for r in res) / n) if n else None,
                "conflations": sum(r["conflation"] for r in res),
                "uncited": sum(r["uncited"] for r in res), "claims": res}
