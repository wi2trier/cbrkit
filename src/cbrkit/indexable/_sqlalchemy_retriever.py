"""Retriever base of the SQLAlchemy storages with a vector index."""

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from itertools import batched
from typing import Any, Protocol, override

import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine
from sqlalchemy.pool import SingletonThreadPool, StaticPool

from .._util import fuse_rankings
from ..helpers import bounded_gather
from ..typing import Casebase, NumpyArray, Results, SimMap
from ._retriever import (
    Hybrid,
    VectorStorageRetriever,
    _VectorStorage,
)

type _Search = tuple[sa.Select[Any, Any, Any], int | None, Callable[[float], float]]
"""A statement of a search with its limit and the similarity of its scores."""


def check_vectors(
    backend: str, value_column: str | None, vector_dim: int | None
) -> None:
    """Raises a `ValueError` if a SQLAlchemy storage with a vector index has no text column or an invalid dimension."""
    if value_column is None:
        raise ValueError(f"value_column is required for {backend}")

    if vector_dim is not None and vector_dim <= 0:
        raise ValueError(f"vector_dim must be a positive int (got {vector_dim!r})")


class _SQLAlchemyVectorStorage(_VectorStorage, Protocol):
    """SQLAlchemy storage that a retriever searches."""

    @property
    def engine(self) -> AsyncEngine: ...

    def _has_table(self, sync_conn: sa.Connection) -> bool: ...

    def _scoped(
        self, where: sa.ColumnElement[bool] | None = None
    ) -> sa.ColumnElement[bool]: ...


@dataclass(slots=True, frozen=True, kw_only=True)
class SQLAlchemyVectorRetriever[K, St: _SQLAlchemyVectorStorage](
    VectorStorageRetriever[K, St], ABC
):
    """Retriever of a SQLAlchemy storage, shared by the pgvector and sqlite-vec backends.

    Subclasses provide the statements of a dense and a sparse search and how their rows are scored,
    the retriever adds the filter and the limit and runs the statements of one call concurrently, each on a pooled connection.

    Args:
        where: SQLAlchemy expression over the table or its model, added to every search
            together with the `scope` of the storage.
        oversample: Factor of the limit that each ranking of a hybrid search returns before the fusion,
            and that a filtered dense search of sqlite-vec fetches before the filter.
        concurrency: Most statements of one call running at once, each holding a connection of the pool.
    """

    where: sa.ColumnElement[bool] | None = None
    oversample: int = 4
    concurrency: int = 4

    @abstractmethod
    def _dense_stmt(self, qvec: NumpyArray, k: int | None) -> sa.Select[Any, Any, Any]:
        """Select the `(key, value, distance)` rows nearest to `qvec`, `k` candidates if the backend preselects them."""

    @abstractmethod
    def _sparse_stmt(self, query: str) -> sa.Select[Any, Any, Any]:
        """Select the `(key, value, score)` rows matching the full text of `query`."""

    @property
    @abstractmethod
    def _dense_score(self) -> Callable[[float], float]:
        """Similarity of a distance of `_dense_stmt`."""

    @property
    @abstractmethod
    def _sparse_score(self) -> Callable[[float], float]:
        """Similarity of a score of `_sparse_stmt`."""

    async def _configure(self, conn: AsyncConnection) -> None:
        """Prepare a connection for the searches it runs. No-op by default."""
        return

    async def _dense_k(self, conn: AsyncConnection) -> int | None:
        """Candidates of a dense search, the limit by default."""
        return self.limit

    async def _hybrid_k(self, conn: AsyncConnection) -> int | None:
        """Candidates of each ranking of a hybrid search, the oversampled limit by default."""
        return self.limit * self.oversample if self.limit is not None else None

    async def _collect_rows(
        self,
        conn: AsyncConnection,
        stmt: sa.Select[Any, Any, Any],
        limit: int | None,
        score_fn: Callable[[float], float],
    ) -> tuple[Casebase[K, str], SimMap[K, float]]:
        """Run `stmt` with the filter and `limit` and fold its `(key, value, score)` rows into a result pair, whose consumers rank by score rather than row order."""
        stmt = stmt.where(self.storage._scoped(self.where))

        if limit is not None:
            stmt = stmt.limit(limit)

        cb: dict[K, str] = {}
        sm: dict[K, float] = {}

        for k, v, s in (await conn.execute(stmt)).all():
            cb[k] = v
            sm[k] = score_fn(float(s))

        return cb, sm

    async def _run(
        self, plan: Callable[[AsyncConnection], Awaitable[Sequence[_Search]]]
    ) -> list[tuple[Casebase[K, str], SimMap[K, float]]] | None:
        """Run the searches that `plan` builds, None without a table.

        A single search, or every search of a pool with a single connection such as one of an in-memory SQLite database,
        runs on the connection that planned it, while several run `concurrency` at a time on connections of their own.
        """
        engine = self.storage.engine

        async with engine.connect() as conn:
            if not await conn.run_sync(self.storage._has_table):
                return None

            searches = await plan(conn)

            if len(searches) <= 1 or isinstance(
                engine.pool, StaticPool | SingletonThreadPool
            ):
                await self._configure(conn)

                return [await self._collect_rows(conn, *search) for search in searches]

        async def collect(
            search: _Search,
        ) -> tuple[Casebase[K, str], SimMap[K, float]]:
            async with engine.connect() as conn:
                await self._configure(conn)

                return await self._collect_rows(conn, *search)

        return await bounded_gather(searches, collect, limit=self.concurrency)

    async def _searches(
        self,
        queries: Sequence[str],
        plan: Callable[[AsyncConnection], Awaitable[Sequence[_Search]]],
    ) -> Results[K, str]:
        """The results of `_run`, one empty pair per query without a table."""
        results = await self._run(plan)

        return results if results is not None else [({}, {}) for _ in queries]

    @override
    async def _search_dense(self, queries: Sequence[str]) -> Results[K, str]:
        query_vecs = await self._embed(queries)

        async def plan(conn: AsyncConnection) -> list[_Search]:
            k = await self._dense_k(conn)

            return [
                (self._dense_stmt(qvec, k), self.limit, self._dense_score)
                for qvec in query_vecs
            ]

        return await self._searches(queries, plan)

    @override
    async def _search_sparse(self, queries: Sequence[str]) -> Results[K, str]:
        async def plan(_conn: AsyncConnection) -> list[_Search]:
            return [
                (self._sparse_stmt(query), self.limit, self._sparse_score)
                for query in queries
            ]

        return await self._searches(queries, plan)

    @override
    async def _search_hybrid(
        self, queries: Sequence[str], search: Hybrid
    ) -> Results[K, str]:
        query_vecs = await self._embed(queries)

        async def plan(conn: AsyncConnection) -> list[_Search]:
            k = await self._hybrid_k(conn)

            return [
                stmt
                for query, qvec in zip(queries, query_vecs, strict=True)
                for stmt in (
                    (self._dense_stmt(qvec, k), k, self._dense_score),
                    (self._sparse_stmt(query), k, self._sparse_score),
                )
            ]

        results = await self._run(plan)

        if results is None:
            return [({}, {}) for _ in queries]

        return [
            fuse_rankings(rankings, search.weights, search.k, self.limit)
            for rankings in batched(results, 2, strict=True)
        ]


__all__ = [
    "SQLAlchemyVectorRetriever",
    "check_vectors",
]
