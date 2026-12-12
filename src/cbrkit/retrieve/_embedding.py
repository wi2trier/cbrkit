"""Retrieval by the similarity of embeddings."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Annotated, Any

import numpy as np

from .._phase import Ranking
from ..helpers import batchify
from ..schema import SerializedAs, serializable
from ..sim.embed import Cosine, Embedder, embed_pairs
from ..sim.embed.metrics import VECTOR_METRICS
from ..typing import (
    Batch,
    Case,
    EmbeddingFunc,
    MatrixSimFunc,
    NumpyArray,
    Selection,
    SimFunc,
)
from ._common import query_groups

__all__ = ["Semantic"]


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class Semantic(Ranking):
    """Retrieves the cases whose embeddings are most similar to that of the query.

    Every distinct case text is embedded once per call across all batches, concurrently with the queries,
    while `cbrkit.sim.embed.Embedding` in a `Retriever` embeds every pair of case and query.
    To embed every text only once across calls, pass an explicit `cbrkit.sim.embed.EmbeddingCache`.
    It awaits the embedding function, so it is an asynchronous function of the cycle.
    Split cases are compared by their problems, see `cbrkit.typing.Case`.

    Args:
        embedder: Embeds the cases, and the queries if `query_embedder` is None.
            Any `cbrkit.typing.EmbeddingFunc` in Python and an `Embedder`, its name, when serialized.
        metric: Similarity of two embeddings.
        query_embedder: Embeds the queries, if they need another model or input type.

    Examples:
        >>> import numpy as np
        >>> from cbrkit.cycle import run_query_sync
        >>> async def embed(texts):
        ...     return [np.array([len(text), 1.0]) for text in texts]
        >>> run_query_sync({"a": "x", "b": "xxxxxx"}, "xxxxx", Semantic(embedder=embed, limit=1)).ranking
        ('b',)
    """

    embedder: Annotated[EmbeddingFunc[str, NumpyArray], SerializedAs(Embedder)]
    metric: Annotated[SimFunc[NumpyArray, float], VECTOR_METRICS] = field(
        default_factory=Cosine
    )
    query_embedder: (
        Annotated[EmbeddingFunc[str, NumpyArray], SerializedAs(Embedder)] | None
    ) = None

    async def __call__[K, V: str | Case[str, Any]](
        self, batches: Sequence[Batch[K, V]], /
    ) -> Sequence[Selection[K, V]]:
        groups = query_groups(batches)
        case_vecs, query_vecs = await embed_pairs(
            self.embedder,
            self.query_embedder,
            [text for casebase, _ in groups for text in casebase.values()],
            [query for _, queries in groups for query in queries],
        )
        sim_maps: list[dict[K, float]] = []
        case_start = query_start = 0

        for casebase, queries in groups:
            case_end, query_end = case_start + len(casebase), query_start + len(queries)
            sim_maps.extend(
                self._score(
                    list(casebase),
                    case_vecs[case_start:case_end],
                    query_vecs[query_start:query_end],
                )
            )
            case_start, query_start = case_end, query_end

        return self.select_scores(batches, sim_maps)

    def _score[K](
        self,
        keys: Sequence[K],
        case_vecs: Sequence[NumpyArray],
        query_vecs: Sequence[NumpyArray],
    ) -> list[dict[K, float]]:
        if case_vecs and isinstance(self.metric, MatrixSimFunc):
            sims = self.metric.matrix(np.stack(case_vecs), np.stack(query_vecs))

            return [dict(zip(keys, column, strict=True)) for column in sims.T.tolist()]

        metric = batchify(self.metric)

        return [
            dict(
                zip(
                    keys,
                    metric([(case_vec, query_vec) for case_vec in case_vecs]),
                    strict=True,
                )
            )
            for query_vec in query_vecs
        ]
