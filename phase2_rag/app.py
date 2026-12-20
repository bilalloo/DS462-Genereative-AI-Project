"""
Interactive Research Copilot UI (bonus). Runs the final integrated system:
hybrid retrieval + fallback threshold + Phase 3 LoRA adapter + claim verification.

    python phase2_rag/app.py --set adapter_path=checkpoints/phase3/qwen-lora      # share=True on Colab
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import RAGConfig, parse_overrides  # noqa: E402

EXAMPLES = [
    "What problem does low-rank adaptation solve and how does it work?",
    "What baselines are used to evaluate retrieval-augmented generation in these papers?",
    "What limitations do the authors report for their hallucination detection method?",
    "Write a short related-work paragraph on parameter-efficient fine-tuning.",
    "What is the capital of Australia?",
]


def build_ui(rag, verifier):
    import gradio as gr

    def respond(question, top_k, mode, threshold, do_verify):
        rag.cfg.top_k, rag.cfg.retrieval_mode, rag.cfg.sim_threshold = int(top_k), mode, float(threshold)
        rag.verifier = verifier if do_verify else None
        o = rag.answer(question, verify=do_verify)
        status = ("**Fallback** - " + o["fallback_reason"]) if o["fallback"] else "Grounded answer"
        status += f"  |  max similarity {o['max_sim']:.3f}  |  section intent: {', '.join(o['section_intent']) or '-'}"
        status += f"  |  {o['latency_s']}s"
        src = "\n".join(
            f"| {c['rank']} | [{c['paper_id']}, {c['section']}] | {c['chunk_id']} | p{c['page_start']} | "
            f"{c['dense_sim']:.3f} | {c['title'][:60]} |" for c in o["retrieved"])
        src = "| # | citation | chunk | page | sim | paper |\n|---|---|---|---|---|---|\n" + src
        ver = ""
        if o.get("verification"):
            v = o["verification"]
            ver = f"**{v['supported']}/{v['n_claims']} claims verified** ({v['mode']})\n\n" + "\n".join(
                f"- {'✅' if c['supported'] else '⚠️'} {c['claim']}" + (" *(cross-paper conflation)*" if c["conflation"] else "")
                for c in v["claims"])
        if o.get("invalid_citations"):
            ver += f"\n\nRemoved invented citations: {o['invalid_citations']}"
        return o["answer"], status, src, ver

    with gr.Blocks(title="DS462 Research Copilot") as demo:
        gr.Markdown("# Academic Research Copilot\nAnswers only from the indexed arXiv papers, with "
                    "[PaperID, Section] citations. Model: `%s`%s" % (
                        rag.cfg.llm_name, f" + LoRA `{os.path.basename(rag.cfg.adapter_path)}`" if rag.cfg.adapter_path else ""))
        with gr.Row():
            with gr.Column(scale=3):
                q = gr.Textbox(label="Question", lines=2)
                btn = gr.Button("Ask", variant="primary")
                gr.Examples(EXAMPLES, inputs=q)
            with gr.Column(scale=1):
                k = gr.Slider(1, 10, value=rag.cfg.top_k, step=1, label="top-k")
                mode = gr.Radio(["dense", "bm25", "hybrid"], value=rag.cfg.retrieval_mode, label="retrieval")
                th = gr.Slider(0.3, 0.9, value=rag.cfg.sim_threshold, step=0.01, label="fallback threshold")
                ver = gr.Checkbox(value=True, label="claim-level verification")
        ans = gr.Markdown(label="Answer")
        status = gr.Markdown()
        with gr.Accordion("Retrieved sources", open=True):
            src = gr.Markdown()
        with gr.Accordion("Citation verification", open=False):
            vout = gr.Markdown()
        btn.click(respond, [q, k, mode, th, ver], [ans, status, src, vout])
        q.submit(respond, [q, k, mode, th, ver], [ans, status, src, vout])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append")
    ap.add_argument("--share", action="store_true")
    a = ap.parse_args()
    cfg = parse_overrides(RAGConfig(), a.set)
    from rag import RAGPipeline
    from verify import ClaimVerifier
    verifier = ClaimVerifier(cfg)
    rag = RAGPipeline(cfg, verifier=verifier)
    build_ui(rag, verifier).launch(share=a.share)
