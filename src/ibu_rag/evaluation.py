"""Automated RAGAS evaluation (Chapter 5).

Runs every test question through the pipeline, then scores the answers with
Faithfulness, Answer Relevancy, Context Precision and Context Recall, using a
Groq-hosted LLM as the judge and Sentence-BERT for the embedding metrics.
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime
from pathlib import Path

from .config import Settings
from .pipeline import RAGPipeline

logger = logging.getLogger(__name__)

METRIC_COLUMNS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]


def load_test_questions(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def collect_samples(pipeline: RAGPipeline, questions: list[dict], pause_seconds: float = 0.0) -> list[dict]:
    """Answer every test question and return rows in the RAGAS sample format."""
    samples = []
    for i, item in enumerate(questions, start=1):
        response = pipeline.ask(item["question"])
        samples.append({
            "user_input": item["question"],
            "response": response.answer,
            "retrieved_contexts": response.contexts,
            "reference": item["ground_truth"],
        })
        logger.info("[%d/%d] answered: %s", i, len(questions), item["question"])
        if pause_seconds and i < len(questions):
            time.sleep(pause_seconds)  # stay under the Groq tokens-per-minute limit
    return samples


def fill_missing_scores(df, samples: list[dict], rescore, rounds: int = 3, wait_seconds: float = 60.0):
    """Re-score only the cells that came back empty (NaN).

    On the Groq free tier a few judge calls can still hit the tokens-per-minute
    limit and fail, which RAGAS records as NaN. Each round waits for the limit
    to reset, then re-runs just the failed metric on just the failed questions.
    ``rescore(samples, metric_name)`` must return one score per sample.
    """
    for attempt in range(1, rounds + 1):
        missing = {name: df.index[df[name].isna()].tolist() for name in METRIC_COLUMNS}
        missing = {name: rows for name, rows in missing.items() if rows}
        if not missing:
            break
        logger.warning("Round %d: re-scoring %d failed metric(s) after a %.0fs pause",
                       attempt, sum(map(len, missing.values())), wait_seconds)
        time.sleep(wait_seconds)
        for name, rows in missing.items():
            df.loc[rows, name] = rescore([samples[i] for i in rows], name)
    return df


def score_samples(samples: list[dict], settings: Settings):
    """Score the samples with RAGAS and return a pandas DataFrame."""
    from langchain_huggingface import HuggingFaceEmbeddings
    from openai import AsyncOpenAI
    from ragas import EvaluationDataset, RunConfig, evaluate
    from ragas.llms import llm_factory
    from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness

    # Groq exposes an OpenAI-compatible endpoint, which is what llm_factory expects.
    # The client itself backs off and retries on 429 rate-limit responses.
    client = AsyncOpenAI(api_key=settings.require_api_key(), base_url=settings.groq_base_url, max_retries=10)
    judge = llm_factory(model=settings.judge_model, client=client, max_tokens=settings.judge_max_tokens)
    embeddings = HuggingFaceEmbeddings(model_name=settings.embedding_model)
    metrics = {m.name: m for m in (faithfulness, answer_relevancy, context_precision, context_recall)}

    def run(batch: list[dict], metric_names: list[str]):
        result = evaluate(
            dataset=EvaluationDataset.from_list(batch),
            metrics=[metrics[name] for name in metric_names],
            llm=judge,
            embeddings=embeddings,
            # Sequential, patient execution: the Groq free tier rate-limits aggressively.
            run_config=RunConfig(max_workers=1, max_retries=10, timeout=180),
            show_progress=len(metric_names) > 1,
        )
        return result.to_pandas()

    df = run(samples, METRIC_COLUMNS)
    return fill_missing_scores(df, samples, lambda batch, name: run(batch, [name])[name].to_numpy())


def run_evaluation(settings: Settings | None = None, pipeline: RAGPipeline | None = None) -> Path:
    settings = settings or Settings()
    pipeline = pipeline or RAGPipeline(settings)

    questions = load_test_questions(settings.test_questions_path)
    samples = collect_samples(pipeline, questions, pause_seconds=settings.seconds_between_questions)
    df = score_samples(samples, settings)

    settings.results_dir.mkdir(parents=True, exist_ok=True)
    output = settings.results_dir / f"ragas_results_{datetime.now():%Y%m%d_%H%M%S}.csv"
    df.to_csv(output, index=False)

    print("\nAverage scores")
    print(df[METRIC_COLUMNS].mean().round(4).to_string())
    print(f"\nPer-question results saved to {output}")
    return output
