"""Length-aware hybrid semantic chunking (Section 4.1.1).

* Pages shorter than ``short_page_chars`` are kept whole.
* Longer pages are split by LangChain's ``SemanticChunker`` at topic shifts,
  while Markdown lists are protected so they are never cut in half.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from .config import Settings

LIST_BREAK = "[[LIST_LINE_BREAK]]"

_EMPTY_LINK = re.compile(r"\[\]\([^)]*\)")          # html2text leaves "[](/)" for icon links
_EXTRA_BLANK_LINES = re.compile(r"\n{3,}")
_LIST_ITEM = r"[ \t]*(?:[-*+]|\d+[.)])[ \t]+"
# A list item line that is directly followed by another list item line.
_LIST_LINE_FOLLOWED_BY_ITEM = re.compile(rf"(?m)^({_LIST_ITEM}.*)\n(?={_LIST_ITEM})")
# Exactly the spaces protect_lists added, so the indentation of nested items survives.
_LIST_BREAK_WITH_SPACES = re.compile(r"[ \t]?" + re.escape(LIST_BREAK) + r"[ \t]?")


@dataclass
class Chunk:
    text: str
    source_url: str
    chunk_id: int

    @property
    def id(self) -> str:
        return f"{self.source_url}#{self.chunk_id}"


def clean_markdown(text: str) -> str:
    """Remove empty anchor links and collapse runs of blank lines."""
    text = _EMPTY_LINK.sub("", text)
    return _EXTRA_BLANK_LINES.sub("\n\n", text).strip()


def protect_lists(text: str) -> str:
    """Join consecutive list items with a placeholder so they stay in one sentence."""
    return _LIST_LINE_FOLLOWED_BY_ITEM.sub(rf"\1 {LIST_BREAK} ", text)


def restore_lists(text: str) -> str:
    """Undo :func:`protect_lists`, including placeholders left at chunk edges."""
    return _LIST_BREAK_WITH_SPACES.sub("\n", text).strip()


def _make_splitter(settings: Settings):
    from langchain_experimental.text_splitter import SemanticChunker
    from langchain_huggingface import HuggingFaceEmbeddings

    embeddings = HuggingFaceEmbeddings(model_name=settings.embedding_model)
    return SemanticChunker(
        embeddings,
        breakpoint_threshold_type=settings.breakpoint_threshold_type,
        breakpoint_threshold_amount=settings.breakpoint_threshold_amount,
        min_chunk_size=settings.min_chunk_size,
    )


def chunk_pages(pages: list[dict], settings: Settings | None = None, splitter=None) -> list[Chunk]:
    """Turn scraped pages into chunks. ``splitter`` can be injected for testing."""
    settings = settings or Settings()
    chunks: list[Chunk] = []

    for page in pages:
        if page.get("status") != "success":
            continue
        text = clean_markdown(page["markdown"])
        if len(text) < settings.min_page_chars:
            continue

        url = page["url"]
        if len(text) <= settings.short_page_chars:
            chunks.append(Chunk(text=text, source_url=url, chunk_id=0))
            continue

        splitter = splitter or _make_splitter(settings)
        pieces = splitter.split_text(protect_lists(text))
        chunks.extend(
            Chunk(text=restore_lists(piece), source_url=url, chunk_id=i)
            for i, piece in enumerate(pieces)
        )

    return chunks


def save_chunks(chunks: list[Chunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")


def load_chunks(path: Path) -> list[Chunk]:
    with path.open(encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f if line.strip()]
