"""SQLite storage backend with the sqlite-vec extension."""

from collections.abc import AsyncGenerator, Callable, Collection, Hashable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from operator import neg
from typing import Any, ClassVar, Literal, Self, override

import numpy as np
import sqlalchemy as sa
import sqlite_vec as sqlite_vec_ext
from aiosqlite import Connection as AiosqliteConnection
from pydantic import JsonValue
from pydantic_core import to_json
from sqlalchemy import event
from sqlalchemy.dialects import sqlite
from sqlalchemy.engine import AdaptedConnection
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine, create_async_engine
from sqlalchemy.pool import ConnectionPoolEntry, PoolProxiedConnection

from ..helpers import dist2sim
from ..sim.embed.metrics import Cosine, Euclidean, Manhattan
from ..typing import FilePath, NumpyArray
from ._retriever import Search, has_dense, has_sparse
from ._sql import (
    Prepared,
    SQLStorage,
    build_table,
    fingerprint_matches,
    fingerprint_text,
)
from ._sqlalchemy_retriever import SQLAlchemyVectorRetriever

_VectorType = Literal["float32", "int8"]

type SQLiteVecMetric = Cosine | Euclidean | Manhattan
"""Vector metric of a sqlite-vec index, one of `cbrkit.sim.embed.metrics.VECTOR_METRICS`."""

_SQLITE_VEC_METRICS: Mapping[type[SQLiteVecMetric], str] = {
    Cosine: "cosine",
    Euclidean: "l2",
    Manhattan: "l1",
}
"""The `distance_metric=` keyword of the `vec0` table definition per metric, whose distances all turn into similarities by `dist2sim`."""


@dataclass(slots=True, frozen=True)
class _SQLiteVecType:
    """Per-element-type `vec0` configuration.

    `value` wraps a bound float32-BLOB parameter into the SQL
    expression `vec0` expects for the declared column type, used for
    both inserts and the KNN `MATCH` query, so storage and query stay in
    lock-step.  Embeddings are always serialized as float32, the extension
    performs any quantization at the SQL layer.
    """

    column_type: str
    """`vec0` element type, combined with `[dim]` (e.g. `float` -> `float[384]`)."""
    value: Callable[[sa.BindParameter[bytes]], sa.ColumnElement[Any]]
    """Wraps the parameter, e.g. `vec_f32(param)`."""


_SQLITE_VEC_TYPES: Mapping[_VectorType, _SQLiteVecType] = {
    "float32": _SQLiteVecType("float", sa.func.vec_f32),
    "int8": _SQLiteVecType(
        "int8",
        lambda param: sa.func.vec_quantize_int8(
            sa.func.vec_f32(param), sa.literal_column("'unit'")
        ),
    ),
}

# The largest k that a vec0 KNN query accepts.
_VEC0_MAX_K = 4096

_dialect = sqlite.dialect()
_q = _dialect.identifier_preparer.quote_identifier
"""Quotes an identifier of the raw DDL and trigger text, the one place that does."""


def _literal(value: str) -> str:
    """The SQL string literal of a value, for the DDL where no parameter can stand."""
    return str(
        sa.literal(value, sa.String()).compile(
            dialect=_dialect, compile_kwargs={"literal_binds": True}
        )
    )


def _fts_match(query: str) -> str:
    """An FTS5 query for the words of `query`, which must all occur, each taken literally as an FTS5 string."""
    words = ('"' + word.replace('"', '""') + '"' for word in query.split())

    return " ".join(words) or '""'


_VEC_KEY = "cbrkit_key"
_VEC_VALUE = "cbrkit_vec"
"""The parameters of the `vec0` statements, which no column of the table may be named like."""


def serialize_vector(vec: NumpyArray) -> bytes:
    """Pack an embedding into the `sqlite-vec` `float32` BLOB format."""
    return np.asarray(vec, dtype=np.float32).tobytes()


async def _load_extension(driver: AiosqliteConnection) -> None:
    await driver.enable_load_extension(True)

    try:
        await driver.load_extension(sqlite_vec_ext.loadable_path())
    finally:
        await driver.enable_load_extension(False)


def _load(
    dbapi_conn: AdaptedConnection,
    record: ConnectionPoolEntry,
    _: PoolProxiedConnection,
) -> None:
    """Load the extension once per real connection, which the `record.info` latch tracks."""
    if record.info.get("cbrkit_sqlite_vec_loaded"):
        return

    dbapi_conn.run_async(_load_extension)
    record.info["cbrkit_sqlite_vec_loaded"] = True


def enable_sqlite_vec(engine: AsyncEngine) -> None:
    """Load `sqlite-vec` on every connection of a SQLite async engine, once per engine.

    The real `sqlite3` connection lives in `aiosqlite`'s worker thread,
    so the extension must be loaded in that thread through the adapter's
    `run_async` method.

    Hooked on `checkout` rather than `connect` so connections a host engine
    opened before handing it over get loaded too, instead of failing with `no such module: vec0`.
    `SQLiteVec.open` does it for the engine that it creates, a host calls it for its own engine before it builds the storage.
    """
    sync_engine = engine.sync_engine

    if not event.contains(sync_engine, "checkout", _load):
        event.listen(sync_engine, "checkout", _load)


def _delete(shadow: str, key: str) -> str:
    """The trigger statement that deletes the shadow row of a deleted main row."""
    return f"DELETE FROM {_q(shadow)} WHERE {_q(key)} = old.{_q(key)};"


@dataclass(slots=True, frozen=True, kw_only=True)
class SQLiteVec[K: Hashable, V = str](SQLStorage[K, V]):
    """SQLite/`sqlite-vec` tabular storage.

    Extends `SQLStorage` with a `vec0` shadow table for dense
    KNN and an FTS5 shadow table for sparse search, both derived from the
    inherited `value_column` (the embeddable text column).
    The layout follows SQLite's own primitives rather than mirroring pgvector:

    - **Dense** embeddings live in a `vec0` *virtual table* (`<table>_vec`)
      keyed by the casebase key, queried with the KNN `... MATCH ... AND k = N`.
      Building on `vec0` means the backend inherits future capabilities such as
      approximate nearest-neighbor indexing and supports quantized element types
      via `vector_type`.
    - **Sparse** full-text search uses SQLite's built-in **FTS5** in a second
      shadow table (`<table>_fts`).

    Triggers keep the FTS shadow in sync with the main table, and the `vec0`
    shadow is filled on write in Python (where the embeddings are computed) and
    cleaned by an `AFTER DELETE` trigger.
    The engine must load the extension on every connection, see `enable_sqlite_vec` and `open`.
    Unlike the pgvector columns, a `vec0` virtual table cannot live inside a
    SQLAlchemy model, so cbrkit maintains the shadows regardless of
    `manage_schema`, which only governs the main table.
    An application calls `reconcile` before the storage serves,
    which fits the shadows to their declaration and backfills them from existing rows.

    Filters compose with KNN by joining the `vec0` matches back to the main
    table, and since `vec0` selects a fixed `k` before the join, a filtered
    search oversamples candidates and may under-fill the limit on highly
    selective filters.

    Example:
        async with SQLiteVec.open(
            "cases.db",
            value_column="text",
            vector_dim=384,
            index=Hybrid(),
            embedder=embed,
            scope=Unscoped.TABLE,
        ) as storage:
            await put_index(storage, {"a": "red sedan"})

    Args:
        vector_column: Name of the vector column inside the `vec0` table.
        vector_dim: Embedding dimension.  Required for a `Dense` or `Hybrid`
            `index` (`vec0` declares the column as
            `<type>[dim]`).
        vector_type: `vec0` element type, `"float32"` (exact) or
            `"int8"` (quantized, ~4x smaller, embeddings are quantized by
            `sqlite-vec` assuming unit-normalized vectors).
        index: `Dense` (vector KNN only), `Sparse` (FTS5 only), or `Hybrid` (both),
            and the search that its retrievers run by default.
        metric: Distance metric for the `vec0` table (and mirrored at
            search time by the retriever).
        fts_tokenizer: Optional FTS5 `tokenize=` directive (e.g.
            `"porter unicode61"`), `None` uses the FTS5 default.
    """

    vector_type: _VectorType = "float32"
    metric: SQLiteVecMetric = field(default_factory=Cosine)
    fts_tokenizer: str | None = None
    _serialize_writes: ClassVar[bool] = True

    def __post_init__(self) -> None:
        if has_dense(self.index) and self.vector_dim is None:
            raise ValueError(
                f"vector_dim is required for index={self.index!r} "
                "(the vec0 shadow declares the column as <type>[dim])"
            )

        if self.engine.dialect.name != "sqlite" or not event.contains(
            self.engine.sync_engine, "checkout", _load
        ):
            raise ValueError(
                "The engine must be a SQLite engine that loads sqlite-vec, see enable_sqlite_vec"
            )

        super().__post_init__()

    @classmethod
    @asynccontextmanager
    async def open(
        cls,
        path: FilePath,
        /,
        *,
        key_type: type[K],
        **config: Any,
    ) -> AsyncGenerator[Self]:
        """Open the database file at `path` with the tables of the storage created, and dispose its engine on exit.

        Args:
            path: The SQLite database file.
            key_type: The type of the keys.
            **config: The other fields of the storage.
        """
        engine = create_async_engine(
            sa.URL.create("sqlite+aiosqlite", database=str(path)),
            connect_args={"autocommit": False},
        )
        enable_sqlite_vec(engine)

        try:
            storage = cls(engine, key_type=key_type, **config)
            await storage.create()

            yield storage
        finally:
            await engine.dispose()

    @property
    def vec_table_name(self) -> str:
        """Name of the `vec0` shadow table (`<table>_vec`)."""
        return f"{self.sa_table.name}_vec"

    @property
    def fts_table_name(self) -> str:
        """Name of the FTS5 shadow table (`<table>_fts`)."""
        return f"{self.sa_table.name}_fts"

    @property
    def fingerprint_table_name(self) -> str:
        """Name of the table (`<table>_fingerprint`) that records what the shadows were built from, see `reconcile`."""
        return f"{self.sa_table.name}_fingerprint"

    @property
    def fingerprint_table(self) -> sa.TableClause:
        """The table (`<table>_fingerprint`) that records what the shadows were built from, see `reconcile`."""
        return sa.table(
            self.fingerprint_table_name,
            sa.column("fingerprint", sa.Text()),
            sa.column("complete", sa.Integer()),
        )

    @property
    def vec_table(self) -> sa.TableClause:
        """The `vec0` shadow with its hidden `k` and `distance` columns."""
        return sa.table(
            self.vec_table_name,
            sa.column(self.key, self.sa_table.c[self.key].type),
            sa.column(self.vector_column, sa.LargeBinary()),
            sa.column("k", sa.Integer()),
            sa.column("distance", sa.Float()),
        )

    def vector_value(self, param: sa.BindParameter[bytes]) -> sa.ColumnElement[Any]:
        """The expression that wraps a bound float32 BLOB for the element type."""
        return _SQLITE_VEC_TYPES[self.vector_type].value(param)

    @property
    def fts_table(self) -> sa.Table:
        """A lightweight `sa.Table` over the FTS5 shadow for queries.

        Lives on its own `sa.MetaData` so it never participates in
        the main table's DDL, the retriever joins it back to the main table
        on the key column.
        """
        return build_table(
            self.fts_table_name,
            key_column=self.key,
            key_type=self.sa_table.c[self.key].type,
            columns={self.text_column: sa.Text()},
        )

    @override
    def _create_schema(self, sync_conn: sa.Connection) -> None:
        # The base creates the main data table only when manage_schema=True,
        # the shadow indexes are cbrkit-owned and created either way.
        super()._create_schema(sync_conn)
        self._create_shadows(sync_conn)

    def _shadows(self) -> list[tuple[str, str, str]]:
        """The kind, name, and definition of each schema object that cbrkit owns beside the main table.

        SQLite stores each as `CREATE <kind> "<name>" <definition>`, which `reconcile` compares.
        """
        key, val, main = self.key, self.text_column, self.sa_table.name
        shadows = [
            (
                "TABLE",
                self.fingerprint_table_name,
                "(fingerprint TEXT NOT NULL, complete INTEGER NOT NULL)",
            )
        ]

        if has_dense(self.index):
            vec = self.vec_table_name
            pk_type = (
                "integer"
                if isinstance(self.sa_table.c[key].type, sa.Integer)
                else "text"
            )
            col_type = _SQLITE_VEC_TYPES[self.vector_type].column_type
            metric = _SQLITE_VEC_METRICS[type(self.metric)]
            # vec0's own DDL parser does not accept quoted column identifiers
            for name in (key, self.vector_column):
                if not name.isidentifier():
                    raise ValueError(
                        f"{name!r} is no plain identifier for a vec0 column"
                    )

            columns = f"{key} {pk_type} primary key, {self.vector_column} {col_type}[{self.vector_dim:d}]"
            # The embedding is computed in Python, so only deletes are
            # trigger-maintained, upserts happen in _do_upsert.
            shadows += [
                (
                    "VIRTUAL TABLE",
                    vec,
                    f"USING vec0({columns} distance_metric={metric})",
                ),
                (
                    "TRIGGER",
                    f"{vec}_ad",
                    f"AFTER DELETE ON {_q(main)} BEGIN {_delete(vec, key)} END",
                ),
            ]

        if has_sparse(self.index):
            fts = self.fts_table_name
            tok = (
                f", tokenize={_literal(self.fts_tokenizer)}"
                if self.fts_tokenizer
                else ""
            )
            insert = f"INSERT INTO {_q(fts)}({_q(key)}, {_q(val)}) VALUES (new.{_q(key)}, new.{_q(val)});"
            delete = _delete(fts, key)
            # Triggers keep the FTS shadow in sync with every write path,
            # including the base upsert that updates rows in place.
            shadows += [
                (
                    "VIRTUAL TABLE",
                    fts,
                    f"USING fts5({_q(key)} UNINDEXED, {_q(val)}{tok})",
                ),
                (
                    "TRIGGER",
                    f"{fts}_ai",
                    f"AFTER INSERT ON {_q(main)} BEGIN {insert} END",
                ),
                (
                    "TRIGGER",
                    f"{fts}_ad",
                    f"AFTER DELETE ON {_q(main)} BEGIN {delete} END",
                ),
                (
                    "TRIGGER",
                    f"{fts}_au",
                    f"AFTER UPDATE ON {_q(main)} BEGIN {delete} {insert} END",
                ),
            ]

        return shadows

    def _create_shadows(self, sync_conn: sa.Connection, *, fit: bool = False) -> None:
        schema = sa.table(
            "sqlite_schema", sa.column("type"), sa.column("name"), sa.column("sql")
        )
        stored = {
            name: (kind, sql)
            for kind, name, sql in sync_conn.execute(
                sa.select(schema.c.type, schema.c.name, schema.c.sql)
            )
        }
        pending = [
            (kind, name, definition)
            for kind, name, definition in self._shadows()
            if name not in stored
            or (fit and stored[name][1] != f"CREATE {kind} {_q(name)} {definition}")
        ]

        if pending and self.fingerprint_table_name in stored:
            sync_conn.execute(sa.delete(self.fingerprint_table))

        for kind, name, definition in pending:
            if name in stored:
                live_kind, _ = stored[name]
                sync_conn.exec_driver_sql(f"DROP {live_kind.upper()} {_q(name)}")

            sync_conn.exec_driver_sql(
                f"CREATE {kind} IF NOT EXISTS {_q(name)} {definition}"
            )

    @override
    def retriever(
        self, *, search: Search | None = None, limit: int | None = None
    ) -> SQLiteVecRetriever[K]:
        return SQLiteVecRetriever(storage=self, search=search, limit=limit)

    @override
    def _insert(self) -> sqlite.Insert:
        return sqlite.insert(self.sa_table)

    @override
    async def _lock_writers(self, conn: AsyncConnection) -> None:
        """Take the SQLite write lock before any read, including virtual table reads by triggers."""
        # The fingerprint table has no triggers, so preparing this statement needs no read lock.
        await conn.execute(sa.delete(self.fingerprint_table).where(sa.false()))

    @override
    def in_keys(self, keys: Collection[K]) -> sa.ColumnElement[bool]:
        """Bind one JSON array so even large filters leave room for other parameters."""
        if not keys:
            return sa.false()

        kc = self.sa_table.c[self.key]
        dialect = self.engine.dialect
        bind = kc.type.dialect_impl(dialect).bind_processor(dialect)
        values = list(keys) if bind is None else [bind(key) for key in keys]
        items = sa.func.json_each(to_json(values).decode()).table_valued("value")

        return kc.in_(sa.select(items.c.value))

    @override
    async def _do_upsert(self, conn: AsyncConnection, prepared: Prepared) -> None:
        # The main table upserts in place and triggers refresh fts, but vec0
        # supports no upsert, so the vectors of the rows are replaced here.
        await super()._do_upsert(conn, prepared)

        if has_dense(self.index):
            vec = self.vec_table
            await conn.execute(
                sa.delete(vec).where(vec.c[self.key] == self._vec_key()),
                [{_VEC_KEY: row[self.key]} for row in prepared.rows],
            )
            await self._insert_vectors(conn, prepared)

    def _vec_key(self) -> sa.BindParameter[Any]:
        """The key parameter of a `vec0` statement.

        It binds through the key column's type, so the shadow stores
        the same spelling as the main table (e.g. hex for sa.Uuid).
        """
        return sa.bindparam(_VEC_KEY, type_=self.sa_table.c[self.key].type)

    async def _insert_vectors(self, conn: AsyncConnection, prepared: Prepared) -> None:
        """Insert the vectors of the prepared rows into the `vec0` shadow."""
        vec = self.vec_table
        stmt = sa.insert(vec).values(
            {
                self.key: self._vec_key(),
                self.vector_column: self.vector_value(
                    sa.bindparam(_VEC_VALUE, type_=sa.LargeBinary())
                ),
            }
        )
        params = [
            {_VEC_KEY: row[self.key], _VEC_VALUE: serialize_vector(vector)}
            for row, vector in zip(prepared.rows, prepared.vectors, strict=True)
        ]

        await conn.execute(stmt, params)

    @override
    async def _fit_index(self, conn: AsyncConnection, fingerprint: JsonValue) -> bool:
        """Fit the shadows to their declaration and return whether they are complete for `fingerprint`.

        A missing shadow or one with a different definition is created empty, invalidating the recorded fingerprint.
        """
        table = self.fingerprint_table
        await conn.run_sync(self._create_shadows, fit=True)
        recorded = (
            await conn.execute(sa.select(table.c.fingerprint, table.c.complete))
        ).first()

        if recorded is not None and fingerprint_matches(recorded[0], fingerprint):
            return bool(recorded[1])

        if has_dense(self.index):
            await conn.execute(sa.delete(self.vec_table))

        if has_sparse(self.index):
            await conn.execute(sa.delete(self.fts_table))

        await conn.execute(sa.delete(table))
        await conn.execute(
            sa.insert(table).values(
                fingerprint=fingerprint_text(fingerprint), complete=0
            )
        )

        return False

    @override
    async def _complete_index(self, conn: AsyncConnection) -> None:
        if has_sparse(self.index):
            fts = self.fts_table
            rowid = sa.literal_column("rowid")
            # A row written outside cbrkit after an interrupted rebuild has the
            # entry of its trigger besides the one of the backfill, while
            # deleting it per page would scan the unindexed key every time.
            await conn.execute(
                sa.delete(fts).where(
                    rowid.not_in(
                        sa.select(sa.func.min(rowid))
                        .select_from(fts)
                        .group_by(fts.c[self.key])
                    )
                )
            )

        await conn.execute(sa.update(self.fingerprint_table).values(complete=1))

    @override
    def _unindexed(self) -> sa.ColumnElement[bool]:
        """Match the rows missing from the shadows, which `_write_index` fills together."""
        shadow = self.vec_table_name if has_dense(self.index) else self.fts_table_name
        indexed = sa.table(shadow, sa.column(self.key))

        # A primary key lookup per row, where `NOT IN` would scan the shadow per page.
        return ~sa.exists().where(indexed.c[self.key] == self.sa_table.c[self.key])

    @override
    async def _write_index(self, conn: AsyncConnection, prepared: Prepared) -> None:
        """Insert prepared rows directly into the FTS5 / `vec0` shadows.

        Used by `reconcile` to backfill from existing rows, the normal
        write path keeps FTS in sync via triggers instead.
        """
        if has_sparse(self.index):
            await conn.execute(
                sa.insert(self.fts_table),
                [
                    {
                        self.key: row[self.key],
                        self.text_column: row[self.text_column],
                    }
                    for row in prepared.rows
                ],
            )
        if has_dense(self.index):
            await self._insert_vectors(conn, prepared)


@dataclass(slots=True, frozen=True, kw_only=True)
class SQLiteVecRetriever[K: Hashable](SQLAlchemyVectorRetriever[K, SQLiteVec[K, Any]]):
    """Search of the `value_column` of a `SQLiteVec` storage.

    Several retrievers can share one storage to search it with different settings.
    The casebase of a result holds the text column, read full rows from the storage.
    The statements of one call run concurrently, see `SQLAlchemyVectorRetriever`.
    Since `vec0` selects its candidates before the `where` filter and the `scope` of the storage,
    a filtered dense search fetches `oversample` times the limit.
    """

    @override
    async def _candidates(
        self, conn: AsyncConnection, limit: int | None, restricted: bool
    ) -> int | None:
        """`vec0` KNN `k`, which the join filters afterwards, None to rank the rows by their exact distance instead.

        That is the case if the limit is None, the search restricted to keys, or `k` above what `vec0` returns.
        Otherwise it is the oversampled limit if filtered or scoped, else the bare limit.
        """
        if limit is None or restricted:
            return None

        filtered = self.where is not None or self.storage.is_scoped
        k = limit * self.oversample if filtered else limit

        return k if k <= _VEC0_MAX_K else None

    @override
    def _dense_stmt(self, qvec: NumpyArray, k: int | None) -> sa.Select[Any, Any, Any]:
        storage = self.storage
        main = storage.sa_table
        vec = storage.vec_table
        column = vec.c[storage.vector_column]
        target = storage.vector_value(
            sa.bindparam("qvec", serialize_vector(qvec), type_=sa.LargeBinary())
        )
        metric = _SQLITE_VEC_METRICS[type(storage.metric)]
        knn = (
            sa.select(
                vec.c[storage.key].label("knn_key"),
                getattr(sa.func, f"vec_distance_{metric}")(column, target).label(
                    "distance"
                ),
            )
            if k is None
            else sa.select(vec.c[storage.key].label("knn_key"), vec.c.distance).where(
                column.op("MATCH")(target), vec.c.k == k
            )
        ).subquery("knn")

        return (
            sa.select(
                main.c[storage.key],
                main.c[storage.text_column],
                knn.c.distance,
            )
            .select_from(main.join(knn, main.c[storage.key] == knn.c.knn_key))
            .order_by(knn.c.distance)
        )

    @override
    def _sparse_stmt(self, query: str) -> sa.Select[Any, Any, Any]:
        storage = self.storage
        main = storage.sa_table
        fts = storage.fts_table
        score = sa.func.bm25(sa.column(storage.fts_table_name)).label("score")

        return (
            sa.select(
                main.c[storage.key],
                main.c[storage.text_column],
                score,
            )
            .select_from(fts.join(main, main.c[storage.key] == fts.c[storage.key]))
            .where(
                fts.c[storage.text_column].op("MATCH")(
                    sa.bindparam("ftsq", _fts_match(query))
                )
            )
            .order_by(sa.literal_column("rank"))
        )

    @property
    @override
    def _dense_score(self) -> Callable[[float], float]:
        return dist2sim

    @property
    @override
    def _sparse_score(self) -> Callable[[float], float]:
        """The bm25 score, where more negative is better, negated into a similarity."""
        return neg


__all__ = [
    "SQLiteVec",
    "SQLiteVecMetric",
    "SQLiteVecRetriever",
    "enable_sqlite_vec",
]
