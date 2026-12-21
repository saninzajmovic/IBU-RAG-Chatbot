"""Command line entry point: ``ibu-rag <command>``."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from .config import Settings


def cmd_scrape(args, settings: Settings) -> None:
    from .scraper import scrape_site

    pages = scrape_site(settings.sitemap_url, settings.raw_dataset_path,
                        concurrency=settings.scrape_concurrency, limit=args.limit)
    ok = sum(p["status"] == "success" for p in pages)
    print(f"Scraped {ok}/{len(pages)} pages -> {settings.raw_dataset_path}")


def cmd_chunk(args, settings: Settings) -> None:
    from .chunking import chunk_pages, save_chunks
    from .scraper import load_dataset

    pages = load_dataset(settings.raw_dataset_path)
    chunks = chunk_pages(pages, settings)
    save_chunks(chunks, settings.chunks_path)
    print(f"Created {len(chunks)} chunks from {len(pages)} pages -> {settings.chunks_path}")


def cmd_index(args, settings: Settings) -> None:
    from .chunking import load_chunks
    from .indexing import build_index

    collection = build_index(load_chunks(settings.chunks_path), settings)
    print(f"Indexed {collection.count()} chunks -> {settings.chroma_dir}")


def cmd_ask(args, settings: Settings) -> None:
    from .pipeline import RAGPipeline

    response = RAGPipeline(settings).ask(args.question)
    print(response.answer)
    print("\nSources:")
    for chunk in response.chunks:
        print(f"  [{chunk.rerank_score:6.2f}] {chunk.source_url}")
    if args.show_reasoning and response.reasoning:
        print(f"\nReasoning:\n{response.reasoning}")


def cmd_evaluate(args, settings: Settings) -> None:
    from .evaluation import run_evaluation

    run_evaluation(settings, resume=args.resume)


def cmd_app(args, settings: Settings) -> None:
    from .app import launch

    launch(share=args.share)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="ibu-rag", description="IBU two-stage RAG chatbot")
    parser.add_argument("-v", "--verbose", action="store_true", help="show progress logs")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("scrape", help="scrape the IBU website into data/raw")
    p.add_argument("--limit", type=int, help="only scrape the first N sitemap URLs")
    p.set_defaults(func=cmd_scrape)

    sub.add_parser("chunk", help="split the scraped pages into semantic chunks").set_defaults(func=cmd_chunk)
    sub.add_parser("index", help="embed the chunks into ChromaDB").set_defaults(func=cmd_index)

    p = sub.add_parser("ask", help="ask a single question")
    p.add_argument("question")
    p.add_argument("--show-reasoning", action="store_true", help="print the model's <thinking> block")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("evaluate", help="run the RAGAS evaluation")
    p.add_argument("--resume", type=Path, metavar="CSV",
                   help="only fill in missing scores of an earlier results file")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("app", help="start the Gradio chat UI")
    p.add_argument("--share", action="store_true", help="create a public Gradio link")
    p.set_defaults(func=cmd_app)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    args.func(args, Settings())


if __name__ == "__main__":
    main()
