"""Automated RAGAS evaluation (Chapter 5).

Runs every test question through the pipeline, then scores the answers with
Faithfulness, Answer Relevancy, Context Precision and Context Recall, using a
Groq-hosted LLM as the judge and Sentence-BERT for the embedding metrics.

Budget: one full run makes 13 generator calls and roughly 90 judge calls. On
Groq's free tier each model allows 100 requests per day and 8k tokens per
minute, so the judge is paced (about 30 minutes per run) and you can do one
full run per day. Use ``--resume`` to fill in scores that failed.
"""

from __future__ import annotations

import ast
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


def throttled_http_client(min_interval_seconds: float):
    """An httpx client that leaves at least ``min_interval_seconds`` between requests."""
    import asyncio

    import httpx

    last_request = 0.0
    lock = asyncio.Lock()

    async def wait_for_slot(request):
        nonlocal last_request
        async with lock:
            delay = last_request + min_interval_seconds - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
            last_request = time.monotonic()

    return httpx.AsyncClient(event_hooks={"request": [wait_for_slot]}, timeout=180)


def fill_missing_scores(df, samples: list[dict], rescore, rounds: int = 2, wait_seconds: float = 65.0):
    """Re-score only the cells that came back empty (NaN).

    On the Groq free tier a few judge calls can hit the tokens-per-minute limit
    and fail, which RAGAS records as NaN. Each round waits for the per-minute
    limit to reset, then re-runs just the failed metric on just the failed
    questions. If a round fixes nothing, the daily request limit is the likely
    cause, so it stops instead of spending more requests.
    ``rescore(samples, metric_name)`` must return one score per sample.
    """
    for attempt in range(1, rounds + 1):
        missing = {name: df.index[df[name].isna()].tolist() for name in METRIC_COLUMNS}
        missing = {name: rows for name, rows in missing.items() if rows}
        if not missing:
            break
        before = sum(map(len, missing.values()))
        logger.warning("Round %d: re-scoring %d failed score(s) after a %.0fs pause", attempt, before, wait_seconds)
        time.sleep(wait_seconds)
        for name, rows in missing.items():
            df.loc[rows, name] = rescore([samples[i] for i in rows], name)
        if int(df[METRIC_COLUMNS].isna().sum().sum()) >= before:
            logger.warning("Re-scoring made no progress; the judge's daily request limit is probably used up.")
            break
    return df


def score_samples(samples: list[dict], settings: Settings, df=None):
    """Score the samples with RAGAS and return a pandas DataFrame.

    Pass ``df`` (a previous results table) to score only its missing cells.
    """
    from langchain_huggingface import HuggingFaceEmbeddings
    from openai import AsyncOpenAI
    from ragas import EvaluationDataset, RunConfig, evaluate
    from ragas.llms import llm_factory
    from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness

    # Groq exposes an OpenAI-compatible endpoint, which is what llm_factory expects.
    # Requests are spaced out to respect the free tier's tokens-per-minute limit, and
    # client retries stay low because every retry also counts against the daily limit.
    client = AsyncOpenAI(
        api_key=settings.require_api_key(),
        base_url=settings.groq_base_url,
        max_retries=2,
        http_client=throttled_http_client(settings.judge_min_interval_seconds),
    )
    judge = llm_factory(model=settings.judge_model, client=client, max_tokens=settings.judge_max_tokens)
    embeddings = HuggingFaceEmbeddings(model_name=settings.embedding_model)
    metrics = {m.name: m for m in (faithfulness, answer_relevancy, context_precision, context_recall)}

    def run(batch: list[dict], metric_names: list[str]):
        result = evaluate(
            dataset=EvaluationDataset.from_list(batch),
            metrics=[metrics[name] for name in metric_names],
            llm=judge,
            embeddings=embeddings,
            run_config=RunConfig(max_workers=1, max_retries=3, max_wait=60, timeout=180),
            show_progress=len(metric_names) > 1,
        )
        return result.to_pandas()

    if df is None:
        df = run(samples, METRIC_COLUMNS)
    return fill_missing_scores(df, samples, lambda batch, name: run(batch, [name])[name].to_numpy())


def samples_from_results(df) -> list[dict]:
    """Rebuild the RAGAS samples from a saved results table."""
    def as_list(value):
        return ast.literal_eval(value) if isinstance(value, str) else list(value)

    return [
        {"user_input": row.user_input, "response": row.response,
         "retrieved_contexts": as_list(row.retrieved_contexts), "reference": row.reference}
        for row in df.itertuples()
    ]


def _report(df, output: Path) -> None:
    df.to_csv(output, index=False)
    print("\nAverage scores")
    print(df[METRIC_COLUMNS].mean().round(4).to_string())
    missing = int(df[METRIC_COLUMNS].isna().sum().sum())
    print(f"\nPer-question results saved to {output}")
    if missing:
        print(f"{missing} score(s) are still missing, so those averages leave some questions out. "
              f"When the Groq limits reset, fill them in with:\n  ibu-rag evaluate --resume {output}")


def run_evaluation(settings: Settings | None = None, pipeline: RAGPipeline | None = None,
                   resume: Path | None = None) -> Path:
    """Run the full evaluation, or with ``resume`` only fill the gaps of an earlier run."""
    settings = settings or Settings()

    if resume:
        import pandas as pd

        df = pd.read_csv(resume)
        df = score_samples(samples_from_results(df), settings, df=df)
        _report(df, Path(resume))
        return Path(resume)

    pipeline = pipeline or RAGPipeline(settings)
    questions = load_test_questions(settings.test_questions_path)
    samples = collect_samples(pipeline, questions, pause_seconds=settings.seconds_between_questions)
    df = score_samples(samples, settings)

    settings.results_dir.mkdir(parents=True, exist_ok=True)
    output = settings.results_dir / f"ragas_results_{datetime.now():%Y%m%d_%H%M%S}.csv"
    _report(df, output)
    return output
