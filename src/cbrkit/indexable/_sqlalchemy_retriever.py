"""Retriever base of the SQLAlchemy storages with a vector index."""

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Collection, Sequence
from dataclasses import dataclass
from itertools import batched
from typing import Any, override

import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncConnection
from sqlalchemy.pool import SingletonThreadPool, StaticPool

from .._util import fuse_rankings
from ..aio import gather
from ..typing import Casebase, NumpyArray, SimMap
from ._retriever import Hybrid, Keys, Ranked, VectorStorageRetriever
from ._sql import SQLStorage

type _Search = tuple[sa.Select[Any, Any, Any], int | None, Callable[[float], float]]
"""A statement of a search with its limit and the similarity of its scores."""


@dataclass(slots=True, frozen=True, kw_only=True)
class SQLAlchemyVectorRetriever[K, St: SQLStorage[Any, Any]](
    VectorStorageRetriever[K, St], ABC
):
    """Retriever of a SQLAlchemy storage, shared by the pgvector and sqlite-vec backends.

    Subclasses provide the statements of a dense and a sparse search and how their rows are scored,
    the retriever adds the filter and the limit and runs the statements of one call concurrently, each on a pooled connection.

    Args:
        where: SQLAlchemy expression over the table or its model, added to every search
            together with the `scope` of the storage.
        oversample: Factor of the limit that a filtered dense search of sqlite-vec fetches before the filter,
            besides that of each ranking of a hybrid search, see `VectorStorageRetriever`.
        concurrency: Most statements of one call running at once, each holding a connection of the pool.
    """

    where: sa.ColumnElement[bool] | None = None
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

    async def _candidates(
        self, conn: AsyncConnection, limit: int | None, restricted: bool
    ) -> int | None:
        """Nearest rows that a dense statement preselects for a `limit`, `restricted` to keys that it filters afterwards, the limit by default."""
        return limit

    async def _collect_rows(
        self,
        conn: AsyncConnection,
        stmt: sa.Select[Any, Any, Any],
        limit: int | None,
        score_fn: Callable[[float], float],
    ) -> tuple[Casebase[K, str], SimMap[K, float]]:
        """Run `stmt` with the filter and `limit` and fold its `(key, value, score)` rows into a result pair, whose consumers rank by score rather than row order.

        Rows of equal score come in the order of their keys.
        """
        stmt = stmt.where(self.storage.scoped(self.where)).order_by(
            stmt.selected_columns[0]
        )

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
    ) -> Ranked[K]:
        """Run the searches that `plan` builds.

        A single search, or every search of a pool with a single connection such as one of an in-memory SQLite database,
        runs on the connection that planned it, while several run `concurrency` at a time on connections of their own.
        """
        engine = self.storage.engine

        async with engine.connect() as conn:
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

        return await gather(collect, searches, limit=self.concurrency)

    def _within(
        self, stmt: sa.Select[Any, Any, Any], keys: Collection[Any] | None
    ) -> sa.Select[Any, Any, Any]:
        """The statement restricted to `keys`, unrestricted if None."""
        return stmt if keys is None else stmt.where(self.storage.in_keys(keys))

    def _dense(
        self,
        qvec: NumpyArray,
        keys: Collection[Any] | None,
        limit: int | None,
        k: int | None,
    ) -> _Search:
        return (
            self._within(self._dense_stmt(qvec, k), keys),
            limit,
            self._dense_score,
        )

    def _sparse(
        self, query: str, keys: Collection[Any] | None, limit: int | None
    ) -> _Search:
        return self._within(self._sparse_stmt(query), keys), limit, self._sparse_score

    @override
    async def _search_dense(self, queries: Sequence[str], keys: Keys[K]) -> Ranked[K]:
        query_vecs = await self._embed(queries)

        async def plan(conn: AsyncConnection) -> list[_Search]:
            k = await self._candidates(
                conn, self.limit, any(key is not None for key in keys)
            )

            return [
                self._dense(qvec, scope, self.limit, k)
                for qvec, scope in zip(query_vecs, keys, strict=True)
            ]

        return await self._run(plan)

    @override
    async def _search_sparse(self, queries: Sequence[str], keys: Keys[K]) -> Ranked[K]:
        async def plan(_conn: AsyncConnection) -> list[_Search]:
            return [
                self._sparse(query, scope, self.limit)
                for query, scope in zip(queries, keys, strict=True)
            ]

        return await self._run(plan)

    @override
    async def _search_hybrid(
        self, queries: Sequence[str], keys: Keys[K], search: Hybrid
    ) -> Ranked[K]:
        query_vecs = await self._embed(queries)
        limit = self._wide_limit

        async def plan(conn: AsyncConnection) -> list[_Search]:
            k = await self._candidates(
                conn, limit, any(key is not None for key in keys)
            )

            return [
                stmt
                for query, qvec, scope in zip(queries, query_vecs, keys, strict=True)
                for stmt in (
                    self._dense(qvec, scope, limit, k),
                    self._sparse(query, scope, limit),
                )
            ]

        return [
            fuse_rankings(rankings, search.weights, search.k, self.limit)
            for rankings in batched(await self._run(plan), 2, strict=True)
        ]


__all__ = ["SQLAlchemyVectorRetriever"]
