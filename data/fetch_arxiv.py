"""
Fetch all data for the project from the public arXiv API (no key needed).

Two outputs:
  1. data/abstracts.jsonl  -> Phase 1 toy tasks
       {"id", "title", "abstract", "label"}   label in {NLP, CV, ML}
     NLP = cs.CL, CV = cs.CV, ML = cs.LG / stat.ML (primary category only).
  2. data/papers/          -> Phase 2/3 RAG corpus (30-50 open-access PDFs)
       data/papers/P01.pdf ... + data/papers/metadata.json + data/papers/refs.bib

Usage (run on Colab/Kaggle/your laptop - needs internet):
    python data/fetch_arxiv.py --abstracts 1500 --papers 40

The RAG corpus is a focused topic (LLM grounding / adaptation) so that
cross-paper questions ("which papers use LoRA as a baseline?") make sense.
Change PAPER_QUERIES to change the corpus.
"""
import argparse
import json
import os
import re
import time
import xml.etree.ElementTree as ET

import requests

API = "http://export.arxiv.org/api/query"
NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
HERE = os.path.dirname(os.path.abspath(__file__))

LABEL_QUERIES = {
    "NLP": "cat:cs.CL",
    "CV": "cat:cs.CV",
    "ML": "cat:cs.LG",
}
LABEL_OF_PRIMARY = {"cs.CL": "NLP", "cs.CV": "CV", "cs.LG": "ML", "stat.ML": "ML"}

# Focused corpus for the research copilot: retrieval augmentation, PEFT, hallucination.
PAPER_QUERIES = [
    'ti:"retrieval-augmented generation"',
    'ti:"low-rank adaptation" OR ti:LoRA',
    'ti:"parameter-efficient fine-tuning"',
    'ti:hallucination AND cat:cs.CL',
    'ti:"dense retrieval"',
]


def query_arxiv(search, start=0, max_results=100, sort="submittedDate"):
    params = {
        "search_query": search,
        "start": start,
        "max_results": max_results,
        "sortBy": sort,
        "sortOrder": "descending",
    }
    for attempt in range(5):
        r = requests.get(API, params=params, timeout=60)
        if r.status_code == 200:
            return parse_feed(r.text)
        time.sleep(5 * (attempt + 1))
    r.raise_for_status()


def parse_feed(xml_text):
    root = ET.fromstring(xml_text)
    out = []
    for e in root.findall("a:entry", NS):
        arxiv_url = e.find("a:id", NS).text.strip()
        arxiv_id = arxiv_url.rsplit("/abs/", 1)[-1]
        prim = e.find("arxiv:primary_category", NS)
        pdf = None
        for link in e.findall("a:link", NS):
            if link.attrib.get("title") == "pdf":
                pdf = link.attrib["href"]
        out.append(
            {
                "arxiv_id": arxiv_id,
                "title": " ".join(e.find("a:title", NS).text.split()),
                "abstract": " ".join(e.find("a:summary", NS).text.split()),
                "authors": [a.find("a:name", NS).text for a in e.findall("a:author", NS)],
                "published": e.find("a:published", NS).text[:10],
                "primary": prim.attrib["term"] if prim is not None else None,
                "pdf_url": pdf or arxiv_url.replace("/abs/", "/pdf/"),
            }
        )
    return out


def fetch_abstracts(n_per_label, out_path):
    seen, rows = set(), []
    for label, q in LABEL_QUERIES.items():
        got = 0
        start = 0
        while got < n_per_label:
            batch = query_arxiv(q, start=start, max_results=200)
            if not batch:
                break
            start += len(batch)
            for p in batch:
                # keep only papers whose PRIMARY category matches -> cleaner labels
                if LABEL_OF_PRIMARY.get(p["primary"]) != label or p["arxiv_id"] in seen:
                    continue
                seen.add(p["arxiv_id"])
                rows.append({"id": p["arxiv_id"], "title": p["title"],
                             "abstract": p["abstract"], "label": label})
                got += 1
                if got >= n_per_label:
                    break
            time.sleep(3)  # arXiv asks for >=3s between calls
        print(f"{label}: {got} abstracts")
    with open(out_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} abstracts -> {out_path}")


def bibtex_entry(key, p):
    authors = " and ".join(p["authors"])
    year = p["published"][:4]
    title = p["title"].replace("{", "").replace("}", "")
    return (
        f"@article{{{key},\n  title={{{title}}},\n  author={{{authors}}},\n"
        f"  journal={{arXiv preprint arXiv:{p['arxiv_id']}}},\n  year={{{year}}},\n"
        f"  url={{https://arxiv.org/abs/{p['arxiv_id']}}}\n}}\n"
    )


def fetch_papers(n_papers, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    per_q = max(1, n_papers // len(PAPER_QUERIES) + 2)
    chosen, seen = [], set()
    for q in PAPER_QUERIES:
        batch = query_arxiv(q, max_results=per_q * 2, sort="relevance")
        time.sleep(3)
        k = 0
        for p in batch:
            base_id = re.sub(r"v\d+$", "", p["arxiv_id"])
            if base_id in seen:
                continue
            seen.add(base_id)
            chosen.append(p)
            k += 1
            if k >= per_q:
                break
    chosen = chosen[:n_papers]
    meta, bib = [], []
    for i, p in enumerate(chosen, 1):
        pid = f"P{i:02d}"
        path = os.path.join(out_dir, f"{pid}.pdf")
        if not os.path.exists(path):
            r = requests.get(p["pdf_url"], timeout=120, headers={"User-Agent": "ds462-student-project"})
            if r.status_code != 200 or not r.content.startswith(b"%PDF"):
                print(f"skip {p['arxiv_id']} (download failed)")
                continue
            with open(path, "wb") as f:
                f.write(r.content)
            time.sleep(3)
        key = f"{pid}_{re.sub(r'[^A-Za-z]', '', p['authors'][0].split()[-1])}{p['published'][:4]}"
        meta.append({"paper_id": pid, "bibkey": key, **p})
        bib.append(bibtex_entry(key, p))
        print(f"{pid}  {p['arxiv_id']}  {p['title'][:70]}")
    with open(os.path.join(out_dir, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)
    with open(os.path.join(out_dir, "refs.bib"), "w") as f:
        f.write("\n".join(bib))
    print(f"{len(meta)} papers -> {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--abstracts", type=int, default=1500, help="abstracts PER label")
    ap.add_argument("--papers", type=int, default=40)
    ap.add_argument("--skip_abstracts", action="store_true")
    ap.add_argument("--skip_papers", action="store_true")
    a = ap.parse_args()
    if not a.skip_abstracts:
        fetch_abstracts(a.abstracts, os.path.join(HERE, "abstracts.jsonl"))
    if not a.skip_papers:
        fetch_papers(a.papers, os.path.join(HERE, "papers"))
