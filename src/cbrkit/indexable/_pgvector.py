"""PostgreSQL/pgvector storage backend."""

from collections.abc import Callable, Collection, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import reduce
from operator import neg
from typing import Any, Literal, override

import numpy as np
import sqlalchemy as sa
from pgvector.sqlalchemy import HALFVEC
from pgvector.sqlalchemy import Vector as PGVECTOR
from pydantic import JsonValue
from sqlalchemy.dialects import postgresql
from sqlalchemy.dialects.postgresql import ARRAY, TSVECTOR
from sqlalchemy.ext.asyncio import AsyncConnection

from .._util import identity
from ..errors import Refused
from ..helpers import dist2sim
from ..sim.embed.metrics import Cosine, Dot, Euclidean
from ..typing import Casebase, CbrFunc, NumpyArray
from ._common import VectorMetric
from ._retriever import Search, has_dense, has_sparse
from ._sql import Prepared, SQLStorage, fingerprint_matches, fingerprint_text
from ._sqlalchemy_retriever import SQLAlchemyVectorRetriever

_VectorType = Literal["float32", "halfvec"]

# vector_type -> (HNSW opclass prefix, SQLAlchemy column type).  Both
# float32 (`vector`) and half-precision (`halfvec`, ~2x smaller) share the
# same distance comparator methods, so only the column type and opclass
# prefix differ.
_PG_VECTOR_TYPES: Mapping[_VectorType, tuple[str, Any]] = {
    "float32": ("vector", PGVECTOR),
    "halfvec": ("halfvec", HALFVEC),
}


def _recastable(live: Any, declared: Any) -> bool:
    """Whether the dense vectors of a column of type `live` cast to `declared`, both of one dimension and only their precision apart."""
    dense = tuple(column_type for _, column_type in _PG_VECTOR_TYPES.values())

    return (
        isinstance(live, dense)
        and isinstance(declared, dense)
        and live.dim == declared.dim
    )


_PG_METRICS: Mapping[type[VectorMetric], tuple[str, str, Callable[[float], float]]] = {
    Cosine: ("cosine", "cosine_distance", dist2sim),
    Dot: ("ip", "max_inner_product", neg),
    Euclidean: ("l2", "l2_distance", dist2sim),
}
"""Per metric the operator-class suffix of the HNSW opclass, such as `vector_cosine_ops` and `halfvec_cosine_ops`,
the `pgvector.sqlalchemy` comparator method that returns the distance, and the similarity of a distance."""


def _fts_configs(config: Sequence[str]) -> tuple[str, ...]:
    """Check the PostgreSQL FTS configurations, at least one.

    A single configuration is the common case.
    Several enable true multi-language indexing: the stored
    `tsvector` and the query `tsquery` become the union of one
    `to_tsvector` / `plainto_tsquery` per configuration, so a corpus
    mixing e.g. German and English is stemmed correctly for both.
    """
    configs = tuple(config)

    if not configs:
        raise ValueError("tsvector_config sequence must be non-empty")

    return configs


def _fts_combine(terms: Iterable[Any]) -> Any:
    """Fold per-config FTS expressions with the PostgreSQL `||` operator.

    `||` concatenates `tsvector` operands and ORs `tsquery` operands,
    so this combines one `to_tsvector` / `plainto_tsquery` per configured
    language into a single multilingual expression.
    """
    return reduce(lambda acc, term: acc.op("||")(term), terms)


_GENERATED_EXPR = sa.text(
    "SELECT pg_get_expr(d.adbin, d.adrelid) "
    "FROM pg_attrdef d JOIN pg_attribute a "
    "ON a.attrelid = d.adrelid AND a.attnum = d.adnum "
    "WHERE d.adrelid = CAST(:table AS regclass) AND a.attname = :column"
)
"""The deparsed expression of a generated column."""


def tsvector_computed(source: str, config: Sequence[str] = ("simple",)) -> sa.Computed:
    """Persisted `to_tsvector` clause over `source`, for host model columns.

    Use this in a host-declared mapped model's `TSVECTOR` column and pass
    the same `config` to the storage's `tsvector_config` so the
    generated column and the query `tsquery` stay in lockstep, declaring
    the clause by hand in two places that must agree is the usual source of
    silently broken sparse search.

    A single configuration builds `to_tsvector(config, source)`, several
    build the union `to_tsvector(c1, source) || to_tsvector(c2, source) || ...`
    for true multi-language indexing (e.g. `("german", "english")`),
    matching the OR-combined `tsquery` the retriever
    builds from the same list.  The default `"simple"` is
    language-agnostic.
    """
    expr = _fts_combine(
        sa.func.to_tsvector(sa.literal(cfg), sa.column(source))
        for cfg in _fts_configs(config)
    )

    return sa.Computed(expr, persisted=True)


@dataclass(slots=True, frozen=True, kw_only=True)
class Pgvector[K: Hashable, V = str](SQLStorage[K, V]):
    """Tabular storage for PostgreSQL 17 or newer with pgvector.

    Extends `SQLStorage` with two system columns derived from
    the inherited `value_column` (the embeddable text column):

    - `vector_column` carries a dense embedding (computed in Python via
      `embedder` and inserted on write).
    - `tsvector_column` is a Postgres-generated `TSVECTOR` over the
      value column.

    The `value_column` is the single text-field knob shared with the other
    backends: with no `model` / `table` cbrkit builds a
    one-column table and `V = str`, with a `model` / host table it names
    which existing column is embedded and FTS-indexed.
    Writes use `INSERT ... ON CONFLICT DO UPDATE` in a single round trip.

    The simplest setup stores plain strings (`V = str`) in a cbrkit-built
    table::

        storage = Pgvector(
            engine,
            value_column="body",
            vector_dim=384,
            embedder=embed,
            scope=Unscoped.TABLE,
        )
        await storage.create()
        await put_index(storage, {"a": "red sedan"})

    For typed rows, pass a SQLAlchemy mapped `model` (host-created) that
    declares the re-exported `PGVECTOR` and `TSVECTOR` columns
    and point `value_column` at the embeddable column::

        from cbrkit.indexable import PGVECTOR, TSVECTOR, tsvector_computed
        from sqlalchemy.orm import Mapped, mapped_column

        class Chunk(Base):
            __tablename__ = "chunks"
            id: Mapped[str] = mapped_column(primary_key=True)
            body: Mapped[str]
            vector: Mapped[Any] = mapped_column(PGVECTOR(384), nullable=False)
            _tsvec: Mapped[Any] = mapped_column(
                TSVECTOR(), tsvector_computed("body"), nullable=False
            )

        storage = Pgvector(engine, model=Chunk, value_column="body", scope=..., ...)
        await storage.create()

    Pass the same `tsvector_config` to `tsvector_computed` and the
    storage so the generated column and the query side agree.
    `reconcile` keeps a host table in line with them before the storage serves:
    it fits the live index columns to their declaration and rebuilds the vectors once what made them changed.

    Args:
        tsvector_column: Column of the generated `TSVECTOR`, underscored to mark it as owned by cbrkit.
        vector_type: Stored element type, `"float32"` (`vector`, exact)
            or `"halfvec"` (half precision, ~2x smaller with negligible
            recall loss).  Both share the same distance metrics, for a
            host-supplied `model`, declare the column with the matching
            re-exported type (`PGVECTOR` / `HALFVEC`).
        tsvector_config: PostgreSQL FTS configurations for the
            `tsvector_column` generator and the matching query
            `tsquery`.  Defaults to the language-agnostic `"simple"`
            (no stemming or stop-words) so non-English text is never
            silently mis-stemmed.  Pass one configuration (e.g.
            `("english",)`) for a known monolingual corpus, or several
            (e.g. `("german", "english")`) for true multi-language
            indexing.
        metric: Distance metric used by the HNSW index (and mirrored
            at search time by the retriever), `Cosine`, `Dot`, or `Euclidean`.
    """

    tsvector_column: str = "_tsvec"
    vector_type: _VectorType = "float32"
    tsvector_config: tuple[str, ...] = ("simple",)
    metric: VectorMetric = field(default_factory=Cosine)

    def __post_init__(self) -> None:
        if self._manages_table and has_dense(self.index) and self.vector_dim is None:
            raise ValueError(
                "vector_dim is required when manage_schema=True and "
                f"index={self.index!r}"
            )

        if has_sparse(self.index):
            _fts_configs(self.tsvector_config)

        super().__post_init__()

    @override
    def _build_table(self) -> sa.Table:
        table = super()._build_table()

        for column in self._system_columns():
            table.append_column(column)

        return table

    def _system_columns(self) -> Sequence[sa.Column[Any]]:
        cols: list[sa.Column[Any]] = []
        if has_dense(self.index):
            _, col_type = _PG_VECTOR_TYPES[self.vector_type]
            cols.append(
                sa.Column(self.vector_column, col_type(self.vector_dim), nullable=False)
            )
        if has_sparse(self.index):
            cols.append(
                sa.Column(
                    self.tsvector_column,
                    TSVECTOR(),
                    tsvector_computed(self.text_column, self.tsvector_config),
                    nullable=False,
                )
            )
        return cols

    def _system_column_names(self) -> frozenset[str]:
        return frozenset(column.name for column in self._system_columns())

    @override
    def _payload_column_names(self, table: sa.Table, key: str) -> tuple[str, ...]:
        system = self._system_column_names()

        return tuple(
            name
            for name in super()._payload_column_names(table, key)
            if name not in system
        )

    def _system_indexes(self, column: str) -> list[sa.Index]:
        """The indexes of a system column, those the host declares or else the one cbrkit names."""
        target = self.sa_table.c[column]

        if declared := [
            index
            for index in self.sa_table.indexes
            if index.columns.contains_column(target)
        ]:
            return declared

        if column == self.vector_column:
            prefix, _ = _PG_VECTOR_TYPES[self.vector_type]
            ops, _, _ = _PG_METRICS[type(self.metric)]
            opclass = f"{prefix}_{ops}_ops"

            return [
                sa.Index(
                    f"ix_{self.sa_table.name}_{column}",
                    target,
                    postgresql_using="hnsw",
                    postgresql_ops={column: opclass},
                )
            ]

        return [
            sa.Index(
                f"ix_{self.sa_table.name}_{column}", target, postgresql_using="gin"
            )
        ]

    @override
    def _create_schema(self, sync_conn: sa.Connection) -> None:
        if not self._manages_table:
            return

        if has_dense(self.index):
            sync_conn.execute(sa.text("CREATE EXTENSION IF NOT EXISTS vector"))

        super()._create_schema(sync_conn)

        for column in self._system_column_names():
            for index in self._system_indexes(column):
                index.create(sync_conn, checkfirst=True)

    @override
    async def prepare(
        self,
        data: Casebase[K, V],
        /,
        *,
        reuse: sa.ColumnElement[bool] | None = None,
    ) -> Prepared:
        """Encode `data` and embed it, outside any transaction, see `SQLStorage.prepare`.

        With `reuse`, a row whose text a row matching it already holds takes the embedding of that row,
        such as the one of a chunk a document still has, instead of embedding it again.
        An embedding is a function of its text alone, since `reconcile` rebuilds them all once what makes them changed.
        Only `Pgvector` reuses embeddings, since its vectors are columns of the rows that `reuse` matches,
        while `SQLiteVec` keeps them in shadow tables.
        """
        if reuse is None or not data or not has_dense(self.index):
            return await super().prepare(data)

        rows = self._encode(data)
        held = await self._held_vectors(rows, reuse)
        text = self.text_column
        fresh = iter(await self._embed([row for row in rows if row[text] not in held]))

        return Prepared(
            rows,
            [held[row[text]] if row[text] in held else next(fresh) for row in rows],
        )

    async def _held_vectors(
        self, rows: Sequence[Mapping[str, Any]], where: sa.ColumnElement[bool]
    ) -> dict[str, NumpyArray]:
        """The embedding of each text of the `rows` that a row matching `where` holds."""
        text, vector = (
            self.sa_table.c[self.text_column],
            self.sa_table.c[self.vector_column],
        )
        values = list({row[self.text_column] for row in rows})
        stmt = sa.select(text, vector).where(
            self.scoped(where),
            vector.is_not(None),
            text == sa.any_(sa.bindparam("values", values, type_=ARRAY(text.type))),
        )

        async with self.engine.connect() as conn:
            return {value: embedding for value, embedding in await conn.execute(stmt)}

    @override
    async def _do_upsert(self, conn: AsyncConnection, prepared: Prepared) -> None:
        rows = prepared.rows

        if prepared.vectors:
            rows = [
                row | {self.vector_column: vector}
                for row, vector in zip(rows, prepared.vectors, strict=True)
            ]

        await self._upsert(conn, rows)

    @override
    def retriever(
        self, *, search: Search | None = None, limit: int | None = None
    ) -> CbrFunc[K, str]:
        return PgvectorRetriever(storage=self, search=search, limit=limit)

    @override
    def _insert(self) -> postgresql.Insert:
        return postgresql.insert(self.sa_table)

    @override
    async def _lock_writers(self, conn: AsyncConnection) -> None:
        """Locks the table in a mode that admits readers but no other writer."""
        table = conn.dialect.identifier_preparer.format_table(self.sa_table)
        await conn.execute(sa.DDL(f"LOCK TABLE {table} IN SHARE ROW EXCLUSIVE MODE"))

    @override
    def in_keys(self, keys: Collection[K]) -> sa.ColumnElement[bool]:
        """Match `keys` through `= ANY(:keys)`, one array parameter for any count."""
        if not keys:
            return sa.false()

        kc = self.sa_table.c[self.key]
        return kc == sa.any_(sa.bindparam("keys", list(keys), type_=ARRAY(kc.type)))

    @override
    async def _write_index(self, conn: AsyncConnection, prepared: Prepared) -> None:
        """UPDATE the vector column of every row whose text is still unchanged.

        Matching on the text as well as the key makes this a compare-and-set: a
        row edited mid-page keeps the vector its editing writer stored,
        so a rebuild may walk more rows than it updates.
        """
        kc = self.sa_table.c[self.key]
        tc = self.sa_table.c[self.text_column]
        await conn.execute(
            sa.update(self.sa_table)
            .where(kc == sa.bindparam("k"), tc == sa.bindparam("t"))
            .values({self.vector_column: sa.bindparam("v")}),
            [
                {"k": row[self.key], "t": row[self.text_column], "v": vector}
                for row, vector in zip(prepared.rows, prepared.vectors, strict=True)
            ],
        )

    @override
    async def _fit_index(self, conn: AsyncConnection, fingerprint: JsonValue) -> bool:
        """Fit the index columns to their declaration, see `_fit_vector`.

        A generated `TSVECTOR` column of another expression, such as of other configurations,
        is created again, which PostgreSQL fills from the text.
        """
        if has_sparse(self.index):
            await conn.run_sync(self._fit_tsvector)

        if not has_dense(self.index):
            return True

        complete = await conn.run_sync(self._fit_vector, fingerprint)

        if complete:
            # Restores the indexes a cast dropped.
            for index in self._system_indexes(self.vector_column):
                await conn.run_sync(index.create, checkfirst=True)

        return complete

    @override
    def _unindexed(self) -> sa.ColumnElement[bool]:
        return self.sa_table.c[self.vector_column].is_(None)

    @override
    async def _complete_index(self, conn: AsyncConnection) -> None:
        """Restore `NOT NULL` and build the indexes once over the filled column."""
        name = conn.dialect.identifier_preparer.format_column(
            self.sa_table.c[self.vector_column]
        )
        await conn.run_sync(self._alter, f"ALTER COLUMN {name} SET NOT NULL")

        for index in self._system_indexes(self.vector_column):
            await conn.run_sync(index.create, checkfirst=True)

    def _alter(self, conn: sa.Connection, *changes: str) -> None:
        """Run each change as an `ALTER TABLE` statement of the table."""
        table = conn.dialect.identifier_preparer.format_table(self.sa_table)

        for change in changes:
            conn.execute(sa.DDL(f"ALTER TABLE {table} {change}"))

    def _replace_column(self, conn: sa.Connection, column: sa.Column[Any]) -> None:
        """Drop a column with its indexes and add it as declared, empty or generated."""
        dropped = conn.dialect.identifier_preparer.format_column(column)
        added = sa.schema.CreateColumn(column).compile(dialect=conn.dialect)
        self._alter(conn, f"DROP COLUMN {dropped}", f"ADD COLUMN {added}")

    def _fit_vector(self, conn: sa.Connection, fingerprint: JsonValue) -> bool:
        """Fit the vector column to its declared type, returning whether it holds the vectors of the fingerprint for every row.

        One of the fingerprint keeps its vectors, cast in place if only its precision differs,
        and any other is swapped for an empty nullable one with the fingerprint as its comment,
        so a nullable one of the fingerprint is a rebuild in progress.
        Unless it is complete, its indexes are dropped, so `_complete_index` builds them once over the filled column.
        """
        declared = self.sa_table.c[self.vector_column]
        live = {
            column["name"]: column
            for column in sa.inspect(conn).get_columns(
                self.sa_table.name, schema=self.sa_table.schema
            )
        }.get(declared.name)

        if live is None:
            raise Refused(
                f"Table {self.sa_table.fullname!r} has no vector column {declared.name!r}. "
                "Use the existing column name or migrate the table."
            )

        same_type = live["type"].compile(conn.dialect) == declared.type.compile(
            conn.dialect
        )

        if fingerprint_matches(live.get("comment"), fingerprint) and (
            same_type or _recastable(live["type"], declared.type)
        ):
            # Also those `create` built over a rebuild in progress, which the
            # backfill would otherwise update row by row.
            if not same_type or live["nullable"]:
                for index in self._system_indexes(self.vector_column):
                    index.drop(conn, checkfirst=True)

            if not same_type:
                name = conn.dialect.identifier_preparer.format_column(declared)
                cast = declared.type.compile(dialect=conn.dialect)
                self._alter(
                    conn, f"ALTER COLUMN {name} TYPE {cast} USING {name}::{cast}"
                )

            return not live["nullable"]

        column = self._detached_column(
            declared, nullable=True, comment=fingerprint_text(fingerprint)
        )
        self._replace_column(conn, column)
        conn.execute(sa.schema.SetColumnComment(column))

        return False

    def _fit_tsvector(self, conn: sa.Connection) -> None:
        """Create the generated `TSVECTOR` column again if its live expression differs from the declared one.

        The declared expression is created on a temporary table that the transaction drops,
        so PostgreSQL deparses both alike and they compare as equal strings.
        """
        declared = self.sa_table.c[self.tsvector_column]
        computed = declared.computed
        assert computed is not None
        probe = sa.Table(
            "_cbrkit_tsvector_probe",
            sa.MetaData(),
            sa.Column(self.text_column, self.sa_table.c[self.text_column].type),
            sa.Column(
                declared.name,
                declared.type,
                sa.Computed(computed.sqltext, persisted=True),
            ),
            schema="pg_temp",
            prefixes=["TEMPORARY"],
            postgresql_on_commit="DROP",
        )
        probe.create(conn)
        preparer = conn.dialect.identifier_preparer
        live, expected = (
            conn.execute(
                _GENERATED_EXPR,
                {"table": table, "column": declared.name},
            ).scalar_one_or_none()
            for table in (
                preparer.format_table(self.sa_table),
                preparer.format_table(probe),
            )
        )

        if live == expected:
            return

        self._replace_column(conn, self._detached_column(declared))

        for index in self._system_indexes(self.tsvector_column):
            index.create(conn, checkfirst=True)

    def _detached_column(
        self,
        column: sa.Column[Any],
        *,
        nullable: bool | None = None,
        comment: str | None = None,
    ) -> sa.Column[Any]:
        """A copy of a column of the table, on a table of the same name, with its nullability or comment changed."""
        computed = column.computed
        copy = sa.Column(
            column.name,
            column.type,
            *(
                ()
                if computed is None
                else (sa.Computed(computed.sqltext, persisted=True),)
            ),
            nullable=column.nullable if nullable is None else nullable,
            comment=column.comment if comment is None else comment,
        )
        _ = sa.Table(
            self.sa_table.name, sa.MetaData(), copy, schema=self.sa_table.schema
        )

        return copy


@dataclass(slots=True, frozen=True, kw_only=True)
class PgvectorRetriever[K: Hashable](SQLAlchemyVectorRetriever[K, Pgvector[K, Any]]):
    """Search of the `value_column` of a `Pgvector` storage.

    Several retrievers can share one storage to search it with different settings.
    The casebase of a result holds the text column, read full rows from the storage.
    The statements of one call run concurrently, see `SQLAlchemyVectorRetriever`.
    PostgreSQL 17 and newer can use HNSW for distance order and an incremental sort to break ties by key.
    Iterative scans in pgvector 0.8 let a filtered search keep looking beyond the first `hnsw.ef_search` rows.
    The `strict_order` setting keeps the results in distance order.
    """

    @override
    async def _configure(self, conn: AsyncConnection) -> None:
        await conn.execute(sa.text("SET LOCAL hnsw.iterative_scan = strict_order"))

    @override
    def _dense_stmt(self, qvec: NumpyArray, k: int | None) -> sa.Select[Any, Any, Any]:
        storage = self.storage
        table = storage.sa_table
        _, attr, _ = _PG_METRICS[type(storage.metric)]
        distance = getattr(table.c[storage.vector_column], attr)(
            np.asarray(qvec).tolist()
        )

        return sa.select(
            table.c[storage.key],
            table.c[storage.text_column],
            distance.label("distance"),
        ).order_by(distance)

    @override
    def _sparse_stmt(self, query: str) -> sa.Select[Any, Any, Any]:
        storage = self.storage
        table = storage.sa_table
        tsv = table.c[storage.tsvector_column]
        tsq = _fts_combine(
            sa.func.plainto_tsquery(cfg, query) for cfg in storage.tsvector_config
        )
        rank = sa.func.ts_rank(tsv, tsq)

        return (
            sa.select(
                table.c[storage.key],
                table.c[storage.text_column],
                rank.label("score"),
            )
            .where(tsv.op("@@")(tsq))
            .order_by(rank.desc())
        )

    @property
    @override
    def _dense_score(self) -> Callable[[float], float]:
        _, _, score = _PG_METRICS[type(self.storage.metric)]

        return score

    @property
    @override
    def _sparse_score(self) -> Callable[[float], float]:
        return identity


__all__ = [
    "HALFVEC",
    "PGVECTOR",
    "TSVECTOR",
    "Pgvector",
    "PgvectorRetriever",
    "tsvector_computed",
]
