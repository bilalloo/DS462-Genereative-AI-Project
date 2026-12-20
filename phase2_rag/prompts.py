"""
Prompt templates + citation parsing.  Shared by Phase 2 (inference) and Phase 3
(training data), so the fine-tuned model sees EXACTLY the format it is used with.

Citation format (Track 1):  [P07, Method]   -> paper id + canonical section.
Every context chunk is shown with its citation tag, so the model only has to copy tags.
"""
import re

FALLBACK = "Insufficient evidence: the indexed papers do not contain enough information to answer this question."

SYSTEM_PROMPT = """You are an academic research copilot. You answer questions about a fixed set of research papers.

Rules:
1. Use ONLY the information in the CONTEXT passages. Never use outside knowledge.
2. Every sentence (or bullet) of your answer must end with at least one citation copied exactly from the passage headers, e.g. [P07, Method]. Use several citations like [P03, Results][P11, Abstract] when a sentence combines passages.
3. Never cite a passage that does not support the sentence. Never invent paper ids or sections.
4. Do not merge findings from different papers into one claim unless each paper is cited for its own part.
5. If the passages do not contain the answer, reply with exactly:
""" + FALLBACK + """
6. Be concise: at most 6 sentences or bullets. No preamble, no closing remarks."""

TASK_HINTS = {
    "qa": "Answer the question.",
    "related_work": "Write one related-work paragraph (4-6 sentences) synthesising the passages, comparing approaches and citing each claim.",
    "extract": "List the requested items (e.g. baselines, datasets, limitations) as bullets '- item [PaperID, Section]'.",
}

CITATION_RE = re.compile(r"\[(P\d{2,3}),\s*([A-Za-z][A-Za-z ]{1,30}?)\]")


def cite_tag(chunk):
    return f"[{chunk['paper_id']}, {chunk['section']}]"


def format_context(chunks):
    blocks = []
    for c in chunks:
        title = c.get("title", "")
        blocks.append(f"{cite_tag(c)} (paper: \"{title}\", page {c.get('page_start', '?')})\n{c['text']}")
    return "\n\n".join(blocks)


def detect_task(question):
    q = question.lower()
    if re.search(r"related[- ]work|write a paragraph|synthesi[sz]e|survey paragraph", q):
        return "related_work"
    if re.search(r"\b(list|what baselines|which baselines|which datasets|limitations of|enumerate)\b", q):
        return "extract"
    return "qa"


def build_messages(question, chunks, task=None):
    task = task or detect_task(question)
    user = (f"CONTEXT:\n{format_context(chunks)}\n\n"
            f"TASK: {TASK_HINTS[task]}\n"
            f"QUESTION: {question}")
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def parse_citations(text):
    """-> list of (paper_id, section) in order of appearance."""
    return [(p, s.strip()) for p, s in CITATION_RE.findall(text)]


def split_claims(answer):
    """Split an answer into claims (sentences or bullets), keeping their citations attached."""
    lines = [l.strip() for l in answer.strip().splitlines() if l.strip()]
    claims = []
    for line in lines:
        if re.match(r"^[-*•]|\d+[.)]\s", line):
            claims.append(re.sub(r"^([-*•]|\d+[.)])\s*", "", line))
            continue
        # a sentence ends at . ! ? plus any citations right after it, followed by a capital letter.
        # "et al. (2020)" / "e.g. the" are not split because a lowercase/digit/paren follows.
        start = 0
        for m in _SENT_END.finditer(line):
            claims.append(line[start:m.end()].strip())
            start = m.end()
        if line[start:].strip():
            claims.append(line[start:].strip())
    return [c for c in claims if c]


_SENT_END = re.compile(r"[.!?](?:\s*\[[^\]]+\])*(?=\s+[A-Z\[])")


def strip_citations(text):
    return CITATION_RE.sub("", text).strip()


def is_fallback(text):
    return text.strip().lower().startswith("insufficient evidence")
