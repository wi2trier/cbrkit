"""Retrieval by BM25 text relevance."""

from collections.abc import Sequence
from dataclasses import dataclass
from importlib import import_module
from typing import Any

from .._lazy import EXTRAS
from .._phase import Ranking
from ..aio import to_thread
from ..schema import serializable
from ..typing import Batch, Case, Casebase, Selection
from ._common import query_groups

__all__ = ["BM25"]


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class BM25(Ranking):
    """Retrieves the cases that are most relevant to the query by BM25 using `bm25s`.

    The BM25 index of a casebase is built once and reused by later calls over the same case texts,
    a persistent text index is the sparse search of a storage of `cbrkit.indexable`.
    Split cases are compared by their problems, see `cbrkit.typing.Case`.

    Args:
        language: Language for stemming and stopwords.
        stopwords: The stopwords or the language that has them, those of the language if None.
        normalize_scores: Scale the scores of every query to between 0 and 1,
            otherwise return the raw BM25 scores.
    """

    language: str = "english"
    stopwords: str | Sequence[str] | None = None
    normalize_scores: bool = True

    def __post_init__(self) -> None:
        # the `bm25` extra is optional and the retriever is a member of `RETRIEVERS`, so only its use needs it
        with EXTRAS.hint("cbrkit.retrieve.BM25"):
            _ = import_module("..sim.embed.providers.bm25", __package__)

    async def __call__[K, V: str | Case[str, Any]](
        self, batches: Sequence[Batch[K, V]], /
    ) -> list[Selection[K, V]]:
        return await to_thread(self._retrieve, batches)

    def _retrieve[K, V: str | Case[str, Any]](
        self, batches: Sequence[Batch[K, V]]
    ) -> list[Selection[K, V]]:
        return self.select_scores(
            batches,
            [
                sim_map
                for casebase, queries in query_groups(batches)
                for sim_map in self._score(queries, casebase)
            ],
        )

    def _score[K](
        self, queries: Sequence[str], casebase: Casebase[K, str]
    ) -> Sequence[dict[K, float]]:
        from ..sim.embed.providers.bm25 import index, tokenize

        if not casebase:
            return [{} for _ in queries]

        keys = list(casebase)
        documents, scores = index(
            list(casebase.values()), self.language, self.stopwords
        ).retrieve(
            tokenize(queries, self.language, self.stopwords),
            sorted=False,
            k=len(keys),
            show_progress=False,
        )

        return [
            {
                keys[int(document)]: float(score)
                for document, score in zip(documents[query], scores[query], strict=True)
            }
            for query in range(len(queries))
        ]
