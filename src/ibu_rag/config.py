"""Central configuration for the IBU RAG chatbot.

Every tunable value used in the paper lives here, so experiments only need
changes in one place. Model names and the API key can be overridden with
environment variables (see ``.env.example``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Settings:
    # --- Data locations -----------------------------------------------------
    sitemap_url: str = "https://www.ibu.edu.ba/sitemap-0.xml"
    raw_dataset_path: Path = PROJECT_ROOT / "data" / "raw" / "ibu_scraped_dataset.json"
    chunks_path: Path = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
    chroma_dir: Path = PROJECT_ROOT / "chroma_db"
    collection_name: str = "ibu_knowledge_base"

    # --- Scraping -------------------------------------------------------------
    scrape_concurrency: int = 5
    page_timeout_ms: int = 30_000

    # --- Chunking (Section 4.1.1) ----------------------------------------------
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    min_page_chars: int = 100            # pages shorter than this are dropped
    short_page_chars: int = 1200         # pages up to this length stay as one chunk
    breakpoint_threshold_type: str = "standard_deviation"
    breakpoint_threshold_amount: float = 1.2
    min_chunk_size: int = 250
    index_batch_size: int = 100

    # --- Retrieval (Section 4.2.1 - 4.2.2) -------------------------------------
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    initial_k: int = 10                  # candidates from the vector search
    top_n: int = 3                       # passages kept after re-ranking

    # --- Generation (Section 4.2.4) ---------------------------------------------
    groq_api_key: str | None = field(default_factory=lambda: os.getenv("GROQ_API_KEY"))
    generator_model: str = field(
        default_factory=lambda: os.getenv("IBU_RAG_GENERATOR_MODEL", "openai/gpt-oss-20b")
    )
    temperature: float = 0.2
    max_tokens: int = 600

    # --- Evaluation (Chapter 5) -------------------------------------------------
    judge_model: str = field(
        default_factory=lambda: os.getenv("IBU_RAG_JUDGE_MODEL", "openai/gpt-oss-120b")
    )
    judge_max_tokens: int = 4096
    # A judge call uses ~2-3k tokens, so 20s apart stays under 8k tokens/minute.
    # Set to 0 on a paid Groq tier.
    judge_min_interval_seconds: float = 20.0
    groq_base_url: str = "https://api.groq.com/openai/v1"
    test_questions_path: Path = PROJECT_ROOT / "evaluation" / "test_questions.json"
    results_dir: Path = PROJECT_ROOT / "evaluation" / "results"
    # Each answer uses ~2-3k tokens; 20s apart keeps the generator under the 8k tokens/minute free tier.
    seconds_between_questions: float = 20.0

    def require_api_key(self) -> str:
        if not self.groq_api_key:
            raise RuntimeError(
                "GROQ_API_KEY is not set. Copy .env.example to .env and add your key, "
                "or export it in your shell."
            )
        return self.groq_api_key
