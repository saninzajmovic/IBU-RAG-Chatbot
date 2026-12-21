"""Prompt construction and LLM generation through Groq (Section 4.2.3 - 4.2.4)."""

from __future__ import annotations

import re

from .config import Settings
from .retrieval import RetrievedChunk

FALLBACK_ANSWER = "I don't have information about that in the university documentation."
CONTEXT_SEPARATOR = "\n\n---\n\n"

SYSTEM_PROMPT = (
    "You are an official AI academic assistant for International Burch University (IBU).\n"
    "Your task is to answer user questions accurately using ONLY the provided context snippets.\n\n"
    "INSTRUCTIONS:\n"
    "1. First, analyze the retrieved context line by line inside <thinking>...</thinking> tags. "
    "Synthesize split information and evaluate if the context directly answers the query.\n"
    "2. Provide a clear, professional answer strictly based on the context.\n"
    "3. If the context does not contain enough information, state clearly: "
    f"'{FALLBACK_ANSWER}' Do not hallucinate."
)

_THINKING_BLOCK = re.compile(r"<thinking>(.*?)</thinking>", re.DOTALL | re.IGNORECASE)


def build_context(chunks: list[RetrievedChunk]) -> str:
    return CONTEXT_SEPARATOR.join(chunk.text for chunk in chunks)


def build_messages(question: str, context: str) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Context from IBU website:\n{context}\n\n"
                f"Question: {question}\n\n"
                "Step-by-step reasoning and answer:"
            ),
        },
    ]


def split_reasoning(text: str) -> tuple[str, str]:
    """Separate the ``<thinking>`` block from the user-facing answer."""
    reasoning = "\n".join(m.strip() for m in _THINKING_BLOCK.findall(text))
    answer = _THINKING_BLOCK.sub("", text).strip()
    return reasoning, answer


class Generator:
    def __init__(self, settings: Settings | None = None, client=None):
        self.settings = settings or Settings()
        if client is None:
            from groq import Groq

            client = Groq(api_key=self.settings.require_api_key(), max_retries=3)
        self.client = client

    def generate(self, messages: list[dict]) -> str:
        response = self.client.chat.completions.create(
            model=self.settings.generator_model,
            messages=messages,
            temperature=self.settings.temperature,
            max_tokens=self.settings.max_tokens,
        )
        return response.choices[0].message.content or ""
