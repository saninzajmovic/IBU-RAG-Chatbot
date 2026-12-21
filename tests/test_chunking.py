from ibu_rag.chunking import (
    LIST_BREAK,
    Chunk,
    chunk_pages,
    clean_markdown,
    load_chunks,
    protect_lists,
    restore_lists,
    save_chunks,
)
from ibu_rag.config import Settings


class FakeSplitter:
    """Splits on blank lines, so tests run without downloading a model."""

    def __init__(self):
        self.calls = []

    def split_text(self, text):
        self.calls.append(text)
        return [p for p in text.split("\n\n") if p.strip()]


def test_clean_markdown_removes_empty_links_and_blank_lines():
    raw = "[](/)\n\n[](/search)\n\n# Title\n\n\n\n\nBody [kept](https://x.y)"
    assert clean_markdown(raw) == "# Title\n\nBody [kept](https://x.y)"


def test_protect_lists_joins_consecutive_items():
    text = "Clubs:\n\n* ACM\n* SAP\n* Sport Club\n\nAfter."
    protected = protect_lists(text)
    assert "* ACM " + LIST_BREAK + " * SAP " + LIST_BREAK + " * Sport Club" in protected
    assert restore_lists(protected) == text


def test_protect_lists_handles_numbered_lists():
    text = "1. First\n2. Second\n3) Third"
    assert protect_lists(text).count(LIST_BREAK) == 2
    assert restore_lists(protect_lists(text)) == text


def test_protect_lists_ignores_lines_that_are_not_list_items():
    # The old regex treated "|" and "." as list markers and would join these lines.
    text = "| a | b |\n| c | d |\n.\n. x"
    assert protect_lists(text) == text


def test_restore_lists_removes_placeholders_at_chunk_edges():
    assert restore_lists(f"{LIST_BREAK} * SAP") == "* SAP"
    assert restore_lists(f"* ACM {LIST_BREAK}") == "* ACM"


def test_chunk_pages_rules():
    settings = Settings(min_page_chars=10, short_page_chars=50)
    long_text = "Paragraph one is long enough.\n\nParagraph two is long enough too."
    pages = [
        {"url": "https://a", "markdown": "Short page text.", "status": "success"},
        {"url": "https://b", "markdown": long_text, "status": "success"},
        {"url": "https://c", "markdown": "tiny", "status": "success"},
        {"url": "https://d", "markdown": "Failed page with text", "status": "failed"},
    ]
    splitter = FakeSplitter()
    chunks = chunk_pages(pages, settings, splitter=splitter)

    assert [(c.source_url, c.chunk_id) for c in chunks] == [("https://a", 0), ("https://b", 0), ("https://b", 1)]
    assert len(splitter.calls) == 1  # only the long page is semantically split


def test_chunks_round_trip_through_jsonl(tmp_path):
    chunks = [Chunk("Čćžšđ text", "https://a", 0), Chunk("more", "https://a", 1)]
    path = tmp_path / "chunks.jsonl"
    save_chunks(chunks, path)
    assert load_chunks(path) == chunks
    assert chunks[1].id == "https://a#1"


def test_list_round_trip_keeps_nested_indentation():
    text = "Programs:\n\n  * **Software Engineering**\n  * **Internet of Things**\n    1. Sub item"
    assert restore_lists(protect_lists(text)) == text
