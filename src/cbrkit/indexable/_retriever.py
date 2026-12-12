"""Shared skeletons of the retrievers that search a storage backend."""

from abc import ABC, abstractmethod
from collections.abc import Collection, Sequence
from dataclasses import dataclass, replace
from typing import ClassVar, Protocol, assert_never, override

import numpy as np

from .._phase import Ranking
from .._shared.fusion import RRF_K
from .._util import fuse_rankings
from ..aio import gather, invoke_counted
from ..sim.embed import for_queries
from ..typing import (
    Batch,
    Casebase,
    CbrFunc,
    EmbeddingFunc,
    NumpyArray,
    Selection,
    SimMap,
    Unbounded,
    problem,
)


@dataclass(slots=True, frozen=True)
class Dense:
    """Nearest neighbors of the query embedding by the vector metric of the storage."""


@dataclass(slots=True, frozen=True)
class Sparse:
    """Full-text search of the query, ranked by the backend, such as BM25."""


@dataclass(slots=True, frozen=True)
class Hybrid:
    """Dense and sparse search fused by weighted reciprocal rank fusion.

    Args:
        k: Smoothing constant of the fusion, which scores a rank by `1 / (k + rank)`.
        weights: Weights of the dense and the sparse ranking.
    """

    k: int = RRF_K
    weights: tuple[float, float] = (0.7, 0.3)


type Search = Dense | Sparse | Hybrid
"""A dense, sparse, or hybrid search, which a storage indexes for and its retrievers run by default.

A storage takes it as its `index`, so it keeps the dense vector index of a `Dense` or `Hybrid` search
and the full-text index of a `Sparse` or `Hybrid` one, and a retriever takes it as its `search` to run another.
"""

type Ranked[K] = Sequence[tuple[Casebase[K, str], SimMap[K, float]]]
"""The cases and their scores that a search finds for every query."""

type Keys[K] = Sequence[Collection[K] | None]
"""The keys that each query is restricted to, None for the whole storage."""


def has_dense(index: Search) -> bool:
    """Whether a storage with this index keeps a dense vector index.

    Examples:
        >>> has_dense(Hybrid()), has_dense(Sparse())
        (True, False)
    """
    return isinstance(index, Dense | Hybrid)


def has_sparse(index: Search) -> bool:
    """Whether a storage with this index keeps a sparse full-text index.

    Examples:
        >>> has_sparse(Hybrid()), has_sparse(Dense())
        (True, False)
    """
    return isinstance(index, Sparse | Hybrid)


def check_embedder(
    index: Search, embedder: EmbeddingFunc[str, NumpyArray] | None
) -> None:
    """Raises a `ValueError` if a dense index has no embedder."""
    if has_dense(index) and embedder is None:
        raise ValueError(f"embedder is required for index={index!r}")


def dense_embedder(
    index: Search, embedder: EmbeddingFunc[str, NumpyArray] | None
) -> EmbeddingFunc[str, NumpyArray] | None:
    """The embedder of a storage that keeps a dense vector index, None for one that keeps none.

    Examples:
        >>> dense_embedder(Sparse(), print) is None, dense_embedder(Hybrid(), print) is print
        (True, True)
    """
    return embedder if has_dense(index) else None


async def embed_texts(
    embedder: EmbeddingFunc[str, NumpyArray], texts: Sequence[str]
) -> list[NumpyArray]:
    """The embedding of every text.

    Raises:
        ValueError: If the embedder returns another number of vectors than texts.
    """
    return [np.asarray(vector) for vector in await invoke_counted(embedder, texts)]


class VectorStorage(Protocol):
    """A storage with an embedder and the `Search` it indexes for, which a vector retriever searches."""

    @property
    def embedder(self) -> EmbeddingFunc[str, NumpyArray] | None: ...

    @property
    def index(self) -> Search: ...


@dataclass(slots=True, frozen=True, kw_only=True)
class VectorStorageRetriever[K, St: VectorStorage](
    Ranking, CbrFunc[K, str, float], ABC
):
    """Skeleton of the retrievers of storages with dense, sparse and hybrid search.

    It searches its storage, restricted to the keys of the cases it is given unless they are `cbrkit.typing.Unbounded`,
    so it usually comes first and `cbrkit.cycle.run` gets None as the source,
    since a restriction to every case of a large storage is costly.
    A casebase that is empty otherwise yields no hits.
    Subclasses provide the leaves `_search_dense` and `_search_sparse`,
    whose rankings `_search_hybrid` fuses unless a backend searches both at once.
    It keeps the best cases by the fields of `cbrkit.retrieve.Ranking`, normalized by default.

    Args:
        storage: The searched storage.
        search: How the storage is searched, everything it indexes if None.
        query_embedder: Embeds the queries, the `embedder` of the storage if None.
        normalize_scores: Scale the scores of every query to between 0 and 1.
        oversample: Factor of the limit that each ranking of a hybrid search returns before the fusion.
    """

    searches_storage: ClassVar[bool] = True
    storage: St
    search: Search | None = None
    query_embedder: EmbeddingFunc[str, NumpyArray] | None = None
    normalize_scores: bool = True
    oversample: int = 4

    @override
    async def __call__(
        self, batches: Sequence[Batch[K, str]], /
    ) -> Sequence[Selection[K, str]]:
        queries = [problem(query) for _, query in batches]

        if not queries:
            return []

        keys = [
            None if isinstance(casebase, Unbounded) else casebase.keys()
            for casebase, _ in batches
        ]

        search = self.search or self.storage.index

        match search:
            case Dense():
                results = await self._search_dense(queries, keys)
            case Sparse():
                results = await self._search_sparse(queries, keys)
            case Hybrid():
                results = await self._search_hybrid(queries, keys, search)
            case _:
                assert_never(search)

        return self.select(results)

    @property
    def _wide_limit(self) -> int | None:
        """The limit of each ranking of a hybrid search before the fusion."""
        return None if self.limit is None else self.limit * self.oversample

    async def _embed(self, queries: Sequence[str]) -> Sequence[NumpyArray]:
        """Embed the queries with `query_embedder` or the `embedder` of the storage."""
        embedder = self.query_embedder or self.storage.embedder

        if embedder is None:
            raise ValueError("A dense search needs an embedder")

        return await embed_texts(for_queries(embedder), queries)

    @abstractmethod
    async def _search_dense(
        self, queries: Sequence[str], keys: Keys[K]
    ) -> Ranked[K]: ...

    @abstractmethod
    async def _search_sparse(
        self, queries: Sequence[str], keys: Keys[K]
    ) -> Ranked[K]: ...

    async def _search_hybrid(
        self, queries: Sequence[str], keys: Keys[K], search: Hybrid
    ) -> Ranked[K]:
        wide = replace(self, limit=self._wide_limit)
        dense, sparse = await gather(
            lambda run: run(queries, keys), [wide._search_dense, wide._search_sparse]
        )

        return [
            fuse_rankings(rankings, search.weights, search.k, self.limit)
            for rankings in zip(dense, sparse, strict=True)
        ]


__all__ = [
    "Dense",
    "Hybrid",
    "Keys",
    "Ranked",
    "Search",
    "Sparse",
    "VectorStorage",
    "VectorStorageRetriever",
    "check_embedder",
    "dense_embedder",
    "embed_texts",
    "has_dense",
    "has_sparse",
]
