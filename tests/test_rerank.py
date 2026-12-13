"""Tests for the reranking of retrieved cases by rerank models."""

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
from pydantic_core import from_json

import cbrkit
from cbrkit.retrieve.rerank import Rerank
from cbrkit.typing import Batch, Selection


@dataclass(slots=True, frozen=True)
class _StubStorageRetriever:
    """Storage-retriever stand-in: emits a fixed candidate casebase per query."""

    casebase: Mapping[str, str]

    async def __call__(
        self, batches: Sequence[Batch[str, str]]
    ) -> Sequence[Selection[str, str]]:
        return [
            Selection(dict(self.casebase), {k: 1.0 for k in self.casebase})
            for _ in batches
        ]


async def _length(
    query: str, documents: Sequence[str], /, limit: int | None = None
) -> Mapping[int, float]:
    """Toy rerank model preferring documents whose length matches the query's."""
    return {i: -abs(len(d) - len(query)) for i, d in enumerate(documents)}


async def _embed(texts: Sequence[str]) -> list[np.ndarray]:
    return [np.array([float(len(text)), 1.0]) for text in texts]


def test_rerank_composes_after_storage_retriever() -> None:
    """A reranker chains after a storage retriever in the async pipeline."""
    candidates = {"a": "xx", "b": "xxxxxx", "c": "x"}
    result = asyncio.run(
        cbrkit.cycle.run_query(
            None,
            "xx",
            _StubStorageRetriever(candidates),
            Rerank(model=_length, limit=2),
        )
    )
    assert list(result.ranking) == ["a", "c"]


def test_both_engines_run_functions_in_any_order() -> None:
    """Both engines run pure and effectful functions in any order."""
    casebase = {"a": "xx", "b": "xxxxxx", "c": "x"}
    retriever = cbrkit.retrieve.Retriever(measure=lambda case, query: 1.0)
    rerank = Rerank(model=_length)
    result = cbrkit.cycle.run_query_sync(casebase, "xx", retriever, rerank)
    result_async = asyncio.run(
        cbrkit.cycle.run_query(casebase, "xx", rerank, retriever)
    )

    assert list(result.ranking) == ["a", "c", "b"]
    assert set(result_async.casebase) == set(casebase)


def test_rerank_scores_queries_concurrently_and_names_the_limit() -> None:
    """The model scores the queries concurrently and gets the limit by keyword."""
    barrier = asyncio.Barrier(2)

    async def model(
        query: str,
        documents: Sequence[str],
        /,
        *positional: object,
        limit: int | None = None,
    ) -> Mapping[int, float]:
        assert not positional and limit == 1
        _ = await asyncio.wait_for(barrier.wait(), 5)

        return {0: 1.0}

    batches = [Batch({"a": "x"}, "x"), Batch({}, "y"), Batch({"b": "y"}, "y")]
    results = asyncio.run(Rerank(model=model, limit=1)(batches))

    assert [dict(result.similarities) for result in results] == [
        {"a": 1.0},
        {},
        {"b": 1.0},
    ]


def test_rerank_refuses_scores_of_missing_documents() -> None:
    async def model(
        query: str, documents: Sequence[str], /, limit: int | None = None
    ) -> Mapping[int, float]:
        return {-1: 1.0, 1: 1.0}

    with pytest.raises(ValueError, match="scored documents"):
        _ = asyncio.run(Rerank(model=model)([Batch({"a": "x"}, "x")]))


def _run_http_reranker(
    response: dict[str, Any],
    batches: Sequence[Batch[str, str]],
    client_kwargs: Mapping[str, Any] | None = None,
    limit: int | None = None,
    **model_kwargs: Any,
) -> tuple[Sequence[Selection[str, str]], list[Any]]:
    """Run the HTTP reranker against a request-capturing mock endpoint."""
    import httpx2

    from cbrkit.retrieve.rerank import HTTP

    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(200, json=response, request=request)

    async def run() -> Sequence[Selection[str, str]]:
        client = httpx2.AsyncClient(
            transport=httpx2.MockTransport(handler), **(client_kwargs or {})
        )
        try:
            model = HTTP(client=client, **model_kwargs)
            return await Rerank(model=model, limit=limit)(batches)
        finally:
            await client.aclose()

    return asyncio.run(run()), requests


def test_http_reranker_parses_results() -> None:
    """The HTTP reranker maps endpoint results back onto casebase keys."""
    casebase = {"a": "doc a", "b": "doc b", "c": "doc c"}
    results, requests = _run_http_reranker(
        {
            "results": [
                {"index": 0, "relevance_score": 0.1},
                {"index": 1, "relevance_score": 0.9},
                {"index": 2, "relevance_score": 0.5},
            ]
        },
        [Batch(casebase, "query")],
        client_kwargs={"base_url": "https://reranker.test/v1"},
        model="rerank-x",
        url="rerank",
        limit=2,
    )

    ((_, scores),) = results
    assert scores == {"b": 0.9, "c": 0.5}
    assert requests[0].url == "https://reranker.test/v1/rerank"
    body = from_json(requests[0].content)
    assert body == {
        "model": "rerank-x",
        "query": "query",
        "documents": ["doc a", "doc b", "doc c"],
        "top_n": 2,
    }


def test_http_reranker_sends_its_instruction_and_extra_body() -> None:
    """The instruction of an instruction-aware model and the extra body are sent with the request, the body fields beating the extra body."""
    _, requests = _run_http_reranker(
        {"results": [{"index": 0, "relevance_score": 0.5}]},
        [Batch({"a": "doc a"}, "query")],
        model="rerank-x",
        url="https://reranker.test/rerank",
        instruction="Find answers",
        extra_body={"truncate_prompt_tokens": -1, "model": "forged", "documents": []},
    )

    body = from_json(requests[0].content)
    assert body["instruction"] == "Find answers"
    assert body["truncate_prompt_tokens"] == -1
    assert body["model"] == "rerank-x"
    assert body["documents"] == ["doc a"]


def test_http_reranker_sends_api_key_and_headers() -> None:
    """``api_key`` becomes a bearer header alongside any ``extra_headers``."""
    _, requests = _run_http_reranker(
        {"results": []},
        [Batch({"a": "doc a"}, "query")],
        model="rerank-x",
        url="https://reranker.test/rerank",
        api_key="secret",
        extra_headers={"X-Tenant": "acme"},
    )

    assert requests[0].headers["Authorization"] == "Bearer secret"
    assert requests[0].headers["X-Tenant"] == "acme"


def test_retrievers_compare_the_problems_of_split_cases() -> None:
    casebase = {
        "a": cbrkit.typing.Case(problem="xx", solution="s1"),
        "b": cbrkit.typing.Case(problem="xxxxxx", solution="s2"),
    }
    query = cbrkit.typing.Case(problem="xx")

    for func in (
        Rerank(model=_length, limit=1),
        cbrkit.retrieve.BM25(limit=1),
        cbrkit.retrieve.Semantic(embedder=_embed, limit=1),
    ):
        result = cbrkit.cycle.run_query_sync(casebase, query, func)

        assert result.ranking == ("a",)
