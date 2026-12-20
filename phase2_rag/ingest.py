"""
PDF -> clean text -> section-aware, overlapping chunks with metadata.

Output: data/processed/chunks.jsonl, one chunk per line:
    {chunk_id, paper_id, arxiv_id, title, section, page_start, page_end, n_words, text, embed_text}

Pipeline
  1. Extract text line-by-line with PyMuPDF (keeps page numbers).
  2. Clean: ligatures, de-hyphenation across line breaks, arXiv side stamp,
     repeated running headers/footers, bare page numbers, figure/table junk lines.
  3. Detect section headings (numbered or known names) and map them to a
     canonical label: Abstract, Introduction, Related Work, Method, Experiments,
     Results, Discussion, Limitations, Conclusion. Stop at References.
  4. Chunk WITHIN each section: windows of `chunk_words` words with `overlap_words`
     overlap, so a chunk never mixes two sections (needed for [PaperID, Sec] citations).

Usage:  python phase2_rag/ingest.py [--set chunk_words=300 --set overlap_words=50]
"""
import argparse
import json
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import RAGConfig, parse_overrides  # noqa: E402

CANONICAL = [
    ("Abstract", r"abstract"),
    ("Introduction", r"introduction|overview"),
    ("Related Work", r"related work|background|preliminar(y|ies)|literature review|prior work"),
    ("Method", r"method(s|ology)?|approach|proposed|model|framework|architecture|our "),
    ("Experiments", r"experiment(s|al)?( setup| settings| details)?|setup|evaluation|implementation|datasets?|benchmarks?"),
    ("Results", r"results?|analysis|ablations?|findings|main results"),
    ("Discussion", r"discussion"),
    ("Limitations", r"limitations?|ethic|broader impact|risks"),
    ("Conclusion", r"conclusions?|future work|summary|concluding"),
]
STOP_SECTIONS = re.compile(r"^(references|bibliography|acknowledg(e)?ments?)$", re.I)
HEADING_RE = re.compile(r"^(?:(\d{1,2}(?:\.\d{1,2})*)\.?\s+|([IVX]{1,5})\.\s+)?([A-Z][A-Za-z0-9 ,:&\-/()']{2,70})$")
ARXIV_STAMP = re.compile(r"arXiv:\d{4}\.\d{4,5}(v\d+)?\s*\[[^\]]+\]\s*\d{1,2}\s\w{3}\s\d{4}")
LIGATURES = {"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl", "’": "'",
             "‘": "'", "“": '"', "”": '"', "–": "-", "—": " - ", " ": " "}


def canonical_section(name):
    n = name.lower().strip(" .:")
    for label, pat in CANONICAL:
        if re.fullmatch(rf"({pat}).*", n) or re.search(rf"\b({pat})\b", n):
            return label
    return None


def extract_lines(pdf_path):
    import fitz  # PyMuPDF
    doc = fitz.open(pdf_path)
    pages = []
    for pno, page in enumerate(doc, 1):
        lines = []
        for b in page.get_text("blocks"):          # content-stream order: follows 2-column layout
            if b[6] != 0:                          # skip image blocks
                continue
            for ln in b[4].splitlines():
                lines.append(ln)
        pages.append((pno, lines))
    return pages


def clean_line(s):
    for k, v in LIGATURES.items():
        s = s.replace(k, v)
    s = ARXIV_STAMP.sub("", s)
    return re.sub(r"\s+", " ", s).strip()


def clean_pages(pages):
    # running headers/footers: short lines that repeat on more than 40% of pages
    freq = Counter()
    for _, lines in pages:
        freq.update({clean_line(l) for l in lines if 0 < len(clean_line(l)) < 80})
    n = len(pages)
    repeated = {l for l, c in freq.items() if n >= 4 and c > 0.4 * n}
    out = []
    for pno, lines in pages:
        kept = []
        for l in lines:
            l = clean_line(l)
            if not l or l in repeated:
                continue
            if re.fullmatch(r"\d{1,3}", l):                       # bare page number
                continue
            if len(l) < 25 and sum(ch.isdigit() for ch in l) > 0.5 * len(l):   # table number rows
                continue
            kept.append(l)
        out.append((pno, kept))
    return out


def is_heading(line, prev_line):
    if len(line) > 72 or line.endswith((".", ",", ";")) and not re.match(r"^\d", line):
        return None
    m = HEADING_RE.match(line)
    if not m:
        return None
    num, roman, name = m.group(1), m.group(2), m.group(3).strip()
    if STOP_SECTIONS.match(name):
        return ("STOP", num)
    label = canonical_section(name)
    if num or roman:
        if len(name.split()) > 9:
            return None
        return (label or "UNKNOWN", num or roman)
    # un-numbered heading: accept only exact known names (avoid treating sentences as headings)
    if label and len(name.split()) <= 4 and (name.isupper() or name.istitle() or name.lower() == name.lower()):
        if re.fullmatch(r"(abstract|introduction|related work|background|conclusions?|limitations|discussion"
                        r"|results|experiments|method(s|ology)?|approach)", name.lower()):
            return (label, None)
    return None


def sectionize(pages):
    """-> list of (section_label, page_no, text_line). Unknown numbered headings inherit
    a sensible label: after Intro/Related Work/Method they are usually method sections."""
    out, cur, seen_abstract = [], "Abstract", False
    for pno, lines in pages:
        for i, line in enumerate(lines):
            # "Abstract" sometimes is glued to the first sentence: "Abstract—We propose..."
            m = re.match(r"^abstract[\s.:—-]+(.+)", line, re.I)
            if m and not seen_abstract:
                cur, seen_abstract = "Abstract", True
                out.append((cur, pno, m.group(1)))
                continue
            h = is_heading(line, lines[i - 1] if i else "")
            if h:
                label, num = h
                if label == "STOP":
                    return out
                is_sub = num is not None and "." in str(num)
                if label == "UNKNOWN":
                    if is_sub:
                        continue                                  # subsection of current section
                    label = "Method" if cur in ("Introduction", "Related Work", "Method") else cur
                cur = label
                if label == "Abstract":
                    seen_abstract = True
                continue
            out.append((cur, pno, line))
    return out


def dehyphenate(text):
    return re.sub(r"(\w)- (\w)", lambda m: m.group(1) + m.group(2) if m.group(2).islower() else m.group(0), text)


def chunk_sections(lines, paper, cfg):
    # group consecutive lines by section
    groups, prev = [], None
    for sec, pno, line in lines:
        if sec != prev:
            groups.append([sec, []])
            prev = sec
        groups[-1][1].append((pno, line))
    chunks = []
    step = cfg.chunk_words - cfg.overlap_words
    for sec, items in groups:
        words, wpages = [], []
        for pno, line in items:
            for w in line.split():
                words.append(w)
                wpages.append(pno)
        text_all = dehyphenate(" ".join(words))
        words = text_all.split()
        # page numbers per word after de-hyphenation (approximate by proportional index)
        ratio = len(wpages) / max(1, len(words))
        if len(words) < cfg.min_chunk_words:
            if chunks and chunks[-1]["section"] == sec:
                continue
            if len(words) < 10:
                continue
        for start in range(0, max(1, len(words) - cfg.overlap_words), step):
            piece = words[start:start + cfg.chunk_words]
            if len(piece) < cfg.min_chunk_words and start > 0:
                break
            p0 = wpages[min(int(start * ratio), len(wpages) - 1)]
            p1 = wpages[min(int((start + len(piece) - 1) * ratio), len(wpages) - 1)]
            text = " ".join(piece)
            chunks.append({
                "paper_id": paper["paper_id"], "arxiv_id": paper.get("arxiv_id", ""),
                "title": paper.get("title", ""), "section": sec,
                "page_start": p0, "page_end": p1, "n_words": len(piece), "text": text,
                "embed_text": f"{paper.get('title', '')} | {sec} | {text}",
            })
    for i, c in enumerate(chunks):
        c["chunk_id"] = f"{paper['paper_id']}_C{i:03d}"
    return chunks


def ingest(cfg, verbose=True):
    meta_path = os.path.join(cfg.papers_dir, "metadata.json")
    if os.path.exists(meta_path):
        papers = json.load(open(meta_path))
    else:   # no metadata: every PDF in the folder, id = file name
        papers = [{"paper_id": f[:-4], "title": f[:-4]} for f in sorted(os.listdir(cfg.papers_dir)) if f.endswith(".pdf")]
    all_chunks, stats = [], []
    for p in papers:
        path = os.path.join(cfg.papers_dir, f"{p['paper_id']}.pdf")
        if not os.path.exists(path):
            continue
        lines = sectionize(clean_pages(extract_lines(path)))
        ch = chunk_sections(lines, p, cfg)
        all_chunks.extend(ch)
        secs = Counter(c["section"] for c in ch)
        stats.append((p["paper_id"], len(ch), dict(secs)))
        if verbose:
            print(f"{p['paper_id']}: {len(ch):3d} chunks  {dict(secs)}")
    os.makedirs(os.path.dirname(cfg.chunks_path), exist_ok=True)
    with open(cfg.chunks_path, "w") as f:
        for c in all_chunks:
            f.write(json.dumps(c) + "\n")
    print(f"{len(all_chunks)} chunks from {len(stats)} papers -> {cfg.chunks_path}")
    return all_chunks


def load_chunks(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", help="override config, e.g. --set chunk_words=300")
    a = ap.parse_args()
    ingest(parse_overrides(RAGConfig(), a.set))
