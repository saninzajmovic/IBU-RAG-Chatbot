"""A small Gradio chat interface on top of the RAG pipeline."""

from __future__ import annotations

from .config import Settings
from .pipeline import RAGPipeline, RAGResponse

EXAMPLES = [
    "What are all the university clubs?",
    "What are the working hours of the student affairs office?",
    "Can I get counseling with a psychologist?",
    "What is demo day?",
]


def format_response(response: RAGResponse) -> str:
    """Render an answer with its sources and the re-ranked passages."""
    parts = [response.answer]
    if response.sources:
        parts.append("**Sources**\n" + "\n".join(f"- {url}" for url in response.sources))
    if response.chunks:
        passages = "\n\n".join(
            f"**{i}.** score {c.rerank_score:.2f} · {c.source_url}\n\n> "
            + c.text[:400].replace("\n", "\n> ")
            + ("…" if len(c.text) > 400 else "")
            for i, c in enumerate(response.chunks, start=1)
        )
        parts.append(f"<details><summary>Retrieved passages</summary>\n\n{passages}\n\n</details>")
    return "\n\n".join(parts)


def build_app(pipeline: RAGPipeline | None = None):
    import gradio as gr

    pipeline = pipeline or RAGPipeline(Settings())

    def respond(message: str, history: list) -> str:
        return format_response(pipeline.ask(message))

    return gr.ChatInterface(
        fn=respond,
        title="IBU Assistant",
        description=(
            "Ask about International Burch University. Answers come only from the "
            "university website, retrieved with a two-stage RAG pipeline."
        ),
        examples=EXAMPLES,
        cache_examples=False,
        analytics_enabled=False,
    )


def launch(share: bool = False) -> None:
    build_app().launch(share=share)
