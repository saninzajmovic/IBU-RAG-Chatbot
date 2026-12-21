from ibu_rag.app import format_response
from ibu_rag.config import Settings
from ibu_rag.generation import FALLBACK_ANSWER, build_messages, split_reasoning
from ibu_rag.pipeline import RAGPipeline
from ibu_rag.retrieval import Retriever


class FakeCollection:
    def __init__(self, docs):
        self.docs = docs

    def query(self, query_texts, n_results, include):
        docs = self.docs[:n_results]
        metas = [{"source_url": f"https://ibu/{i}", "chunk_id": i} for i in range(len(docs))]
        return {"documents": [docs], "metadatas": [metas]}


class FakeReranker:
    """Scores a passage by how many question words it contains."""

    def predict(self, pairs):
        return [sum(w in doc.lower() for w in q.lower().split()) for q, doc in pairs]


class FakeGenerator:
    def __init__(self, reply):
        self.reply = reply
        self.messages = None

    def generate(self, messages):
        self.messages = messages
        return self.reply


def make_retriever(docs):
    return Retriever(Settings(), collection=FakeCollection(docs), reranker=FakeReranker())


def test_retriever_reranks_and_truncates():
    docs = ["nothing here", "student clubs list", "clubs", "student affairs clubs list hours"]
    top = make_retriever(docs).retrieve("student clubs list", initial_k=4, top_n=2)
    assert [c.text for c in top] == ["student clubs list", "student affairs clubs list hours"]
    assert top[0].rerank_score >= top[1].rerank_score


def test_pipeline_answers_and_strips_reasoning():
    generator = FakeGenerator("<thinking>The context lists clubs.</thinking>\nACM and SAP.")
    pipeline = RAGPipeline(retriever=make_retriever(["clubs: ACM, SAP"]), generator=generator)

    response = pipeline.ask("Which clubs exist?")

    assert response.answer == "ACM and SAP."
    assert response.reasoning == "The context lists clubs."
    assert response.sources == ["https://ibu/0"]
    assert "clubs: ACM, SAP" in generator.messages[1]["content"]


def test_pipeline_falls_back_without_context():
    pipeline = RAGPipeline(retriever=make_retriever([]), generator=FakeGenerator("unused"))
    assert pipeline.ask("Anything?").answer == FALLBACK_ANSWER


def test_build_messages_and_split_reasoning():
    messages = build_messages("Q?", "CTX")
    assert messages[0]["role"] == "system" and FALLBACK_ANSWER in messages[0]["content"]
    assert "CTX" in messages[1]["content"] and "Q?" in messages[1]["content"]
    assert split_reasoning("No tags at all") == ("", "No tags at all")


def test_format_response_lists_sources():
    pipeline = RAGPipeline(retriever=make_retriever(["clubs: ACM"]), generator=FakeGenerator("ACM."))
    text = format_response(pipeline.ask("clubs"))
    assert text.startswith("ACM.") and "https://ibu/0" in text and "<details>" in text


def test_fill_missing_scores_only_rescores_failed_cells():
    import math

    import pandas as pd

    from ibu_rag.evaluation import METRIC_COLUMNS, fill_missing_scores

    df = pd.DataFrame([{m: 0.5 for m in METRIC_COLUMNS} for _ in range(3)])
    df.loc[0, "context_precision"] = math.nan
    df.loc[2, "faithfulness"] = math.nan
    samples = [{"user_input": f"q{i}"} for i in range(3)]
    calls = []

    def rescore(batch, name):
        calls.append(([s["user_input"] for s in batch], name))
        return [1.0] * len(batch)

    fill_missing_scores(df, samples, rescore, wait_seconds=0)

    assert sorted(calls) == [(["q0"], "context_precision"), (["q2"], "faithfulness")]
    assert not df[METRIC_COLUMNS].isna().any().any()
    assert df.loc[0, "context_precision"] == 1.0 and df.loc[1, "faithfulness"] == 0.5


def test_fill_missing_scores_stops_when_nothing_improves():
    import math

    import pandas as pd

    from ibu_rag.evaluation import METRIC_COLUMNS, fill_missing_scores

    df = pd.DataFrame([{m: 0.5 for m in METRIC_COLUMNS}])
    df.loc[0, "faithfulness"] = math.nan
    calls = []

    def always_fails(batch, name):
        calls.append(name)
        return [math.nan] * len(batch)

    fill_missing_scores(df, [{"user_input": "q"}], always_fails, rounds=5, wait_seconds=0)
    assert calls == ["faithfulness"]  # one attempt, then it gives up


def test_samples_from_results_parses_saved_contexts():
    import pandas as pd

    from ibu_rag.evaluation import samples_from_results

    df = pd.DataFrame([{"user_input": "q", "response": "a", "retrieved_contexts": "['c1', 'c2']",
                        "reference": "r", "faithfulness": 1.0}])
    assert samples_from_results(df) == [
        {"user_input": "q", "response": "a", "retrieved_contexts": ["c1", "c2"], "reference": "r"}
    ]


def test_throttled_http_client_spaces_requests():
    import asyncio
    import time

    import httpx

    from ibu_rag.evaluation import throttled_http_client

    async def main():
        client = throttled_http_client(0.2)
        client._transport = httpx.MockTransport(lambda request: httpx.Response(200))
        start = time.monotonic()
        for _ in range(3):
            await client.get("http://test")
        await client.aclose()
        return time.monotonic() - start

    assert asyncio.run(main()) >= 0.4
