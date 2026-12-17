"""The SQLAlchemy storage that PostgreSQL and SQLite share, the base of `Pgvector` and `SQLiteVec`."""

from abc import ABC, abstractmethod
from collections.abc import (
    AsyncGenerator,
    AsyncIterator,
    Callable,
    Collection,
    Coroutine,
    Hashable,
    Mapping,
    Sequence,
)
from contextlib import asynccontextmanager, nullcontext
from dataclasses import KW_ONLY, dataclass, field, replace
from enum import Enum
from functools import partial
from inspect import signature, unwrap
from types import MappingProxyType
from typing import Any, ClassVar, Self
from uuid import UUID

import anyio
import sqlalchemy as sa
from pydantic import JsonValue
from pydantic_core import from_json, to_json
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine
from sqlalchemy.orm import Mapper

from .._patch import NewKeys, compute_index_diff, footprint, plan_patch, put_index
from .._shared.aio import shielded, task_group
from .._shared.keys import new_keys
from .._shared.models import derive
from ..errors import Refused
from ..typing import (
    Batch,
    Casebase,
    CbrFunc,
    EmbeddingFunc,
    NumpyArray,
    Patch,
    Selection,
)
from ._common import RowCodec
from ._retriever import Dense, Search, check_embedder, dense_embedder, embed_texts


class Unscoped(Enum):
    """The `scope` of a storage over every row of its table.

    Only the indexer of a table shared by many scopes holds one,
    so the storage of a tenant is never unscoped by omission.
    """

    TABLE = "table"


def fingerprint_text(fingerprint: JsonValue) -> str:
    """The text a storage records for `fingerprint`."""
    return to_json(fingerprint).decode()


def fingerprint_matches(stored: str | None, fingerprint: JsonValue) -> bool:
    """Whether the recorded text parses to the value of `fingerprint`, so its formatting and key order do not matter.

    Missing or unparseable text is another fingerprint.
    """
    if stored is None:
        return False

    try:
        return from_json(stored) == from_json(fingerprint_text(fingerprint))
    except ValueError:
        return False


type StorageScope = sa.ColumnElement[bool] | Unscoped
"""The rows a storage reaches, an expression or `Unscoped.TABLE` for all of them."""

_KEY_COLUMNS: Mapping[type, Callable[[], sa.types.TypeEngine[Any]]] = {
    int: sa.BigInteger,
    str: sa.Text,
    UUID: sa.Uuid,
}
"""The type of the key column of a table that cbrkit builds, by the type of the keys."""


@dataclass(slots=True, frozen=True)
class Prepared:
    """Rows encoded ahead of their write, with the embedding of each if the storage has a dense index, see `SQLStorage.prepare`.

    `vectors` is empty or parallel to `rows`, and a backend stores them in its own way.
    """

    rows: list[dict[str, Any]]
    vectors: Sequence[NumpyArray] = ()


def build_table(
    name: str,
    *,
    key_column: str = "key",
    key_type: sa.types.TypeEngine[Any],
    columns: Mapping[str, sa.types.TypeEngine[Any]] = MappingProxyType({}),
) -> sa.Table:
    """Build a table on a metadata of its own, with the primary key and nullable payload `columns`."""
    return sa.Table(
        name,
        sa.MetaData(),
        sa.Column(key_column, key_type, primary_key=True),
        *(sa.Column(c, t, nullable=True) for c, t in columns.items()),
    )


def check_onupdate(table: sa.Table) -> None:
    """Raises a `TypeError` if an upsert cannot evaluate the `onupdate` of a column, which it runs without an execution context."""
    for column in table.columns:
        default = column.onupdate

        if (
            isinstance(default, sa.ColumnDefault)
            and default.is_callable
            and signature(default.arg).parameters
        ):
            raise TypeError(
                f"The onupdate of column {column.name!r} reads the execution context, "
                "which upserts lack, use a SQL expression such as sa.func.now() "
                "or a callable without arguments instead"
            )


async def iter_pages(
    engine: AsyncEngine,
    table: sa.Table,
    key: str,
    *columns: sa.ColumnElement[Any],
    where: sa.ColumnElement[bool] | None = None,
    batch_size: int = 1000,
) -> AsyncIterator[Sequence[sa.Row[*tuple[Any, ...]]]]:
    """Yield `(key, *columns)` pages of the rows matching `where` in primary-key order.

    Keyset pagination rather than OFFSET: pages stay stable when a
    concurrent writer inserts or deletes below the cursor, where OFFSET
    would skip or repeat rows, and each page seeks the primary key index
    instead of rescanning everything ahead of it.  Every page takes a
    connection of its own, so a slow consumer never holds one.
    """
    kc = table.c[key]
    page = sa.select(kc, *columns).order_by(kc).limit(batch_size)

    if where is not None:
        page = page.where(where)

    cursor: Any = None

    while True:
        stmt = page if cursor is None else page.where(kc > cursor)

        async with engine.connect() as conn:
            rows = (await conn.execute(stmt)).all()

        if not rows:
            return

        yield rows

        # A short page means the range above the cursor is exhausted, so
        # stopping here saves the round trip that would confirm it.
        if len(rows) < batch_size:
            return

        cursor = rows[-1][0]


async def backfill(
    pages: AsyncIterator[Prepared],
    commit: Callable[[Prepared], Coroutine[Any, Any, None]],
) -> int:
    """Commit the pages of rows one after another and return how many rows they hold.

    A page commits while the next one is produced, so a remote embedder never idles on the database.
    The page in flight still commits when producing the next one fails.
    """
    send, receive = anyio.create_memory_object_stream[Prepared]()

    async def write() -> None:
        async with receive:
            async for page in receive:
                await shielded(commit(page))

    total = 0

    async with task_group() as group, send:
        group.start_soon(write)

        async for page in pages:
            await send.send(page)
            total += len(page.rows)

    return total


@dataclass(slots=True, frozen=True)
class _Layout[V]:
    """What a storage derives from its fields once: its table, key column, and row codec."""

    table: sa.Table
    key: str
    codec: RowCodec[V]


@dataclass(slots=True, frozen=True)
class SQLStorage[K: Hashable, V = str](ABC):
    """Tabular storage over an async engine of the host whose `value_column` is indexed for dense and sparse search.

    It is the base of `Pgvector` and `SQLiteVec`, which differ in how they lock writers, match keys, and keep their indices.
    The value type follows the schema source: a `value_column` (`V = str`, over a host `table` or a one-column table
    that cbrkit builds) or a SQLAlchemy mapped `model` (typed rows, whose `value_column` names the text column to index).
    The host creates and disposes the `engine`, and the storage does no I/O until it is used.
    `create` creates the schema objects that cbrkit owns, once before the first use.
    When the host passes a `table` (or a `model`), the table is the host's
    and only INSERT/UPDATE/DELETE statements touch it,
    so Alembic-managed projects keep it inside their own `Base.metadata`.

    Upserts update existing rows in place,
    so the columns that a write leaves out keep their values and those with an `onupdate` get it.
    A callable `onupdate` must take no arguments and is evaluated once per statement,
    since an upsert has no execution context, so a table whose callable reads one raises `TypeError`.
    Every write takes a `conn` to join the transaction of the host in a savepoint, which the host then commits,
    so its rows land atomically with the host's own, and `replace_where` takes rows that `prepare`
    encoded and embedded ahead, so neither that transaction nor a lock of the host waits for the embedder.
    The savepoint needs a driver that begins the transaction of the host itself,
    which for SQLite is `create_async_engine(..., connect_args={"autocommit": False})`.
    Except for `put_index` in a caller transaction, writes embed rows before the write transaction, see `prepare`,
    and the backend stores the embeddings and keeps its other indices in line with the rows.
    `reconcile` fits the index to its declaration and a fingerprint and rebuilds it,
    through the hooks of the backend: `_fit_index`, `_unindexed`, `_write_index`, and `_complete_index`.

    Args:
        engine: Async engine of the database, created and disposed by the host,
            such as `create_async_engine("sqlite+aiosqlite:///cases.db")`.
        table: Pre-declared `sa.Table` of the host, whose rows hold the `value_column`.
        model: A SQLAlchemy mapped class (declarative, with `__table__`,
            optionally also a `sqlalchemy.orm.MappedAsDataclass` or Pydantic/SQLModel).
            When set, `V` is the model type, cbrkit derives the `table` (`model.__table__`, host-created),
            and reads and writes rows as model instances.
            The round trip is driven off the payload columns (key and system columns excluded):
            Pydantic models via `model_dump` and `model_validate`, every other mapped class via `getattr` and its constructor.
            Mutually exclusive with `table`.
        table_name: Name of the table that cbrkit builds, ignored when `table` or `model` is given.
        manage_schema: When `True` (default) and neither `table` nor `model`
            is given, `create` creates the table and its indices.
        key_column: Primary key column, the single primary key column of a host `table` or `model`
            and `"key"` for a table that cbrkit builds if None, see `key`.
        key_type: The type of the keys, `int`, `str`, or `uuid.UUID`, which the key column of the table has,
            as checked for a host `table` or `model`, and which cbrkit builds the key column of its own table with.
            It decides the keys of added cases, the integers after the largest key of the table or new UUIDv7 values.
        indexes: B-tree indices to create over payload columns
            (each entry is a column name or a tuple of column names).
        value_column: Text column that is embedded and searched, and that plain text values (`V = str`) are stored in.
            Writes of plain text set only the key and this column, so new rows get the defaults of the others
            and replaced rows keep their values, see `_upsert`, and reads return its contents.
            Over a host `table` the scope may test the other columns,
            and with no `model` or `table` cbrkit builds a one-column table, whose column is `"value"` if None.
            This field is as given, so read `text_column` for the column that the storage resolves.
        scope: Required SQLAlchemy expression over the table or its model that restricts the storage to the rows matching it,
            so one table backs many storages, such as one per user, or `Unscoped.TABLE` for every row.
            Reads, deletes, replacements, and the searches of its retrievers only see rows in scope,
            and a write of a row that is or would end up outside the scope raises `cbrkit.errors.Refused`
            and writes nothing.
            `narrow` restricts a storage further and never widens it.
            Integer keys are still allocated over the whole table,
            and `reconcile`, which rebuilds every row, refuses a scoped storage.
            Writers of different scopes still serialize on the table lock of PostgreSQL,
            and new rows must carry the columns that the scope tests, as values or defaults,
            while replaced rows keep theirs.
        vector_column: Column of the embeddings.
        vector_dim: Embedding dimension, required for a `Dense` or `Hybrid` index of a table that cbrkit creates.
        index: `Dense`, `Sparse`, or `Hybrid`, and the search that its retrievers run by default.
        embedder: Embedding function, required for a `Dense` and `Hybrid` index.
    """

    engine: AsyncEngine
    _: KW_ONLY
    table: sa.Table | None = None
    model: type[V] | None = None
    table_name: str = "cases"
    manage_schema: bool = True
    key_column: str | None = None
    key_type: type[K]
    indexes: Sequence[str | tuple[str, ...]] = ()
    value_column: str | None = None
    scope: StorageScope
    vector_column: str = "vector"
    vector_dim: int | None = None
    index: Search = field(default_factory=Dense)
    embedder: EmbeddingFunc[str, NumpyArray] | None = None
    text_column: str = field(init=False, repr=False, compare=False)
    _layout: _Layout[V] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.model is not None and self.table is not None:
            raise ValueError("model and table are mutually exclusive")

        if self.vector_dim is not None and self.vector_dim <= 0:
            raise ValueError(
                f"vector_dim must be a positive int (got {self.vector_dim!r})"
            )

        text_column = (
            "value"
            if self.value_column is None and self._builds_own_schema
            else self.value_column
        )

        if text_column is None:
            raise ValueError(f"value_column is required for {type(self).__name__}")

        if self.key_type not in _KEY_COLUMNS:
            raise ValueError(
                f"key_type must be int, str, or UUID, not {self.key_type!r}"
            )

        check_embedder(self.index, self.embedder)
        derive(self, text_column=text_column)
        derive(self, _layout=self._resolve())

    def _resolve(self) -> _Layout[V]:
        """The table, key, and codec that the storage derives from its fields."""
        host_table = self._host_table()
        table = host_table if host_table is not None else self._build_table()

        if self.text_column not in table.c:
            raise ValueError(
                f"value_column={self.text_column!r} must be a column of the "
                "model / table"
            )

        check_onupdate(table)
        key = self._primary_key(table)

        if table.c[key].type.python_type is not self.key_type:
            raise ValueError(
                f"key_type={self.key_type.__name__} does not match the column {key!r} of table {table.name!r}"
            )

        return _Layout(table, key, self._build_codec(table, key))

    @property
    def sa_table(self) -> sa.Table:
        """The resolved table, whether supplied by the host or built by cbrkit."""
        return self._layout.table

    @property
    def _codec(self) -> RowCodec[V]:
        return self._layout.codec

    async def create(self) -> None:
        """Create the schema objects that cbrkit owns unless they exist.

        These are the table and its indices if cbrkit builds the table
        and the backend-specific objects such as the shadow tables of `SQLiteVec`.
        """
        async with self.engine.begin() as conn:
            await conn.run_sync(self._create_schema)

    def _host_table(self) -> sa.Table | None:
        """The table of a host `table` or mapped `model`, None if cbrkit builds it."""
        if self.model is None:
            return self.table

        table = getattr(self.model, "__table__", None)

        if not isinstance(table, sa.Table):
            raise TypeError(
                f"model={self.model!r} must be a mapped ORM class with __table__"
            )

        return table

    @property
    def _builds_own_schema(self) -> bool:
        """Whether cbrkit builds the table itself, instead of the host."""
        return self.model is None and self.table is None

    @property
    def _manages_table(self) -> bool:
        """Whether `create` creates the table, which cbrkit builds unless the host declares it."""
        return self.manage_schema and self._builds_own_schema

    @property
    def key(self) -> str:
        """Name of the primary key column."""
        return self._layout.key

    def _build_codec(self, table: sa.Table, key: str) -> RowCodec[V]:
        """Value to payload converter, scoped to cbrkit-owned columns.

        A `model` yields typed rows (Pydantic via `model_dump` / `model_validate`,
        any other class via `getattr` / constructor) over the payload columns
        (key and system columns excluded), so the round-trip is symmetric.
        Otherwise rows are plain text in the text column alone.
        """
        if self.model is None:
            return RowCodec.build(columns=(self.text_column,))

        attributes = {}
        mapper = sa.inspect(self.model, raiseerr=False)

        if isinstance(mapper, Mapper):
            attributes = {
                column.name: attribute.key
                for attribute in mapper.column_attrs
                for column in attribute.columns
                if isinstance(column, sa.Column) and column.table is table
            }

        return RowCodec.build(
            model=self.model,
            columns=self._payload_column_names(table, key),
            key_column=key,
            attributes=attributes,
        )

    # -- schema ---------------------------------------------------------------

    def _build_table(self) -> sa.Table:
        """The table that cbrkit builds when the host declares none."""
        return build_table(
            self.table_name,
            key_column=self.key_column or "key",
            key_type=_KEY_COLUMNS[self.key_type](),
            columns={self.text_column: sa.Text()},
        )

    def _primary_key(self, table: sa.Table) -> str:
        """The key column, by default the single primary key column of the table."""
        if self.key_column is not None:
            if self.key_column not in table.c:
                raise ValueError(
                    f"key_column={self.key_column!r} is no column of table {table.name!r}"
                )

            return self.key_column

        pk_cols = list(table.primary_key.columns)

        if len(pk_cols) != 1:
            raise ValueError(
                f"Cannot infer key column for table {table.name!r}: "
                f"expected a single-column primary key, found {len(pk_cols)}. "
                "Pass key_column= explicitly."
            )

        return pk_cols[0].name

    def _create_schema(self, sync_conn: sa.Connection) -> None:
        """Create every schema object cbrkit owns, run by `create`.

        The data table is the host's unless cbrkit builds it with `manage_schema`,
        so it is created only then.  Subclasses extend this with the objects of their index.
        """
        if not self._manages_table:
            return

        self.sa_table.create(sync_conn, checkfirst=True)

        for spec in self.indexes:
            cols = (spec,) if isinstance(spec, str) else tuple(spec)
            sa.Index(
                f"ix_{self.sa_table.name}_{'_'.join(cols)}",
                *(self.sa_table.c[c] for c in cols),
            ).create(sync_conn, checkfirst=True)

    def _payload_column_names(self, table: sa.Table, key: str) -> tuple[str, ...]:
        """Names of columns returned by reads (all but the key), see `_codec`."""
        return tuple(c.name for c in table.columns if c.name != key)

    # -- dialect hooks --------------------------------------------------------

    @abstractmethod
    def _insert(self) -> postgresql.Insert | sqlite.Insert:
        """The INSERT statement of the table in the dialect, whose `on_conflict_do_update` upserts."""

    @abstractmethod
    async def _lock_writers(self, conn: AsyncConnection) -> None:
        """Locks the table against other writers until the transaction ends."""

    @abstractmethod
    async def _fit_index(self, conn: AsyncConnection, fingerprint: JsonValue) -> bool:
        """Fit the index to its declaration and return whether it is complete for `fingerprint`.

        If not, it empties an index of another fingerprint and records `fingerprint_text(fingerprint)` as incomplete.
        Fingerprints compare with `fingerprint_matches`.
        """

    @abstractmethod
    def _unindexed(self) -> sa.ColumnElement[bool]:
        """Match the rows still without an index."""

    @abstractmethod
    async def _write_index(self, conn: AsyncConnection, prepared: Prepared) -> None:
        """Write the index of the rows with their embeddings."""

    @abstractmethod
    async def _complete_index(self, conn: AsyncConnection) -> None:
        """Record the index as complete once every row has one."""

    # -- writing --------------------------------------------------------------

    def _encode(self, data: Mapping[K, V]) -> list[dict[str, Any]]:
        """The rows of `data`, each with its key."""
        codec = self._codec

        return [codec.encode(v) | {self.key: k} for k, v in data.items()]

    async def _embed(self, rows: Sequence[Mapping[str, Any]]) -> list[NumpyArray]:
        """The embedding of the text of each row, none without a dense index."""
        embedder = dense_embedder(self.index, self.embedder)

        if embedder is None or not rows:
            return []

        return await embed_texts(embedder, [row[self.text_column] for row in rows])

    async def prepare(
        self,
        data: Casebase[K, V],
        /,
        *,
        reuse: sa.ColumnElement[bool] | None = None,
    ) -> Prepared:
        """Encode and embed `data` before writing, optionally reusing matching vectors where supported.

        A write of the result then holds its transaction, and any lock of the caller, only for the write itself.
        Embedding the batch against a GPU or a remote API takes seconds,
        which inside the transaction would keep its pooled connection checked out,
        and on PostgreSQL the resulting `idle in transaction` session would hold the locks of the preceding statements
        and pin the xmin horizon, stalling vacuum database-wide.
        """
        rows = self._encode(data)

        return Prepared(rows, await self._embed(rows))

    _serialize_writes: ClassVar[bool] = False

    @asynccontextmanager
    async def _write_transaction(
        self, conn: AsyncConnection | None = None, *, lock: bool = False
    ) -> AsyncGenerator[AsyncConnection]:
        """Open a write transaction, reserving the write before reading when required.

        A `conn` joins the transaction of the caller in a savepoint instead of opening one,
        so a write that raises, such as one refused for its scope, leaves that transaction as it was.
        """
        async with (
            self.engine.connect() if conn is None else nullcontext(conn) as tx,
            tx.begin() if conn is None else tx.begin_nested(),
        ):
            if lock or self._serialize_writes:
                await self._lock_writers(tx)

            yield tx

    async def _upsert(
        self, conn: AsyncConnection, rows: Sequence[dict[str, Any]]
    ) -> None:
        """Upsert the rows, which all write the same columns, with one statement that the driver executes once per row.

        It updates the written columns and applies the `onupdate` of the others,
        which SQLAlchemy leaves out of such statements, evaluating a callable once per statement.
        A row that exists outside the `scope` is left as it is, see `_write`.
        """
        if not rows:
            return

        table, key = self.sa_table, self.key
        stmt = self._insert()
        values = {c: stmt.excluded[c] for c in rows[0] if c != key} | {
            column.name: unwrap(default.arg)() if default.is_callable else default.arg
            for column in table.columns
            if column.name not in rows[0]
            and isinstance(default := column.onupdate, sa.ColumnDefault)
        }
        target = [table.c[key]]

        await conn.execute(
            stmt.on_conflict_do_update(
                index_elements=target, set_=values, where=self._scope
            )
            if values
            else stmt.on_conflict_do_nothing(index_elements=target),
            rows,
        )

    async def _do_upsert(self, conn: AsyncConnection, prepared: Prepared) -> None:
        """Upsert the rows, which a backend extends with the vectors and the writes of its side structures."""
        await self._upsert(conn, prepared.rows)

    async def _write(
        self, conn: AsyncConnection, prepared: Prepared, deleted: Collection[K] = ()
    ) -> None:
        """Delete and upsert the rows, refusing rows of other scopes and rows that leave the scope.

        The upsert updates only the rows in scope, so one outside it stays as it was and the check afterwards refuses it,
        as it refuses a row that the write left outside the scope.
        Raising inside the write transaction rolls it back, so nothing is written.
        """
        if deleted:
            await conn.execute(self._delete(self.in_keys(deleted)))

        if prepared.rows:
            await self._do_upsert(conn, prepared)
            await self._check_scope(conn, [row[self.key] for row in prepared.rows])

    # -- scope ----------------------------------------------------------------

    @property
    def _scope(self) -> sa.ColumnElement[bool] | None:
        """The `scope` as an expression, None for every row."""
        return None if isinstance(self.scope, Unscoped) else self.scope

    @property
    def is_scoped(self) -> bool:
        """Whether the `scope` restricts the storage to some rows of its table."""
        return self._scope is not None

    @abstractmethod
    def retriever(
        self, *, search: Search | None = None, limit: int | None = None
    ) -> CbrFunc[K, str]:
        """Bind retrieval to this storage and its current scope."""

    def reader(self, *, scope: sa.ColumnElement[bool]) -> SQLReader[K, V]:
        """Grant search and reads only within the intersection with `scope`."""
        return SQLReader(self.narrow(scope))

    def writer(self, *, scope: sa.ColumnElement[bool]) -> SQLWriter[K, V]:
        """Grant reads and changes within the intersection with `scope`."""
        return SQLWriter(self.narrow(scope))

    def narrow(self, where: sa.ColumnElement[bool]) -> Self:
        """This storage restricted to its rows that also match `where`.

        Raises:
            ValueError: If cbrkit builds the table, which has no column that `where` could test.
        """
        if self._builds_own_schema:
            raise ValueError("Only a storage of a table or model of the host narrows")

        scope = where if self._scope is None else sa.and_(self._scope, where)

        return replace(self, scope=scope)

    def scoped(
        self, where: sa.ColumnElement[bool] | None = None
    ) -> sa.ColumnElement[bool]:
        """`where` restricted to the `scope`, each optional."""
        return sa.and_(sa.true(), *(c for c in (where, self._scope) if c is not None))

    @abstractmethod
    def in_keys(self, keys: Collection[K]) -> sa.ColumnElement[bool]:
        """Match the rows of `keys` with one bind parameter, none if empty."""

    async def _check_scope(self, conn: AsyncConnection, keys: Sequence[K]) -> None:
        """Raise `Refused` if a row of `keys` exists outside the `scope`."""
        if not keys or (scope := self._scope) is None:
            return

        outside = sa.func.sum(sa.case((scope, 0), else_=1))
        stmt = sa.select(outside).select_from(self.sa_table).where(self.in_keys(keys))

        if (await conn.execute(stmt)).scalar():
            raise Refused(
                "A write must not touch rows outside the scope of the storage"
            )

    # -- reading --------------------------------------------------------------

    async def _read(
        self, conn: AsyncConnection, keys: Collection[K] | None = None
    ) -> dict[K, V]:
        if keys is not None and not keys:
            return {}

        codec = self._codec
        payload_names = codec.columns
        kc = self.sa_table.c[self.key]
        payload_cols = [self.sa_table.c[n] for n in payload_names]
        where = self.in_keys(keys) if keys is not None else None
        stmt = sa.select(kc, *payload_cols).where(self.scoped(where))
        rows = (await conn.execute(stmt)).all()

        return {
            row[0]: codec.decode(dict(zip(payload_names, row[1:], strict=True)), row[0])
            for row in rows
        }

    async def get_index(self, *, conn: AsyncConnection | None = None) -> Casebase[K, V]:
        """Read all cases, including uncommitted changes on a supplied connection."""
        if conn is not None:
            return await self._read(conn)

        async with self.engine.connect() as tx:
            return await self._read(tx)

    async def get_keys(self) -> Collection[K]:
        async with self.engine.connect() as conn:
            keys = sa.select(self.sa_table.c[self.key]).where(self.scoped())

            return (await conn.scalars(keys)).all()

    async def get_cases(self, keys: Collection[K], /) -> Casebase[K, V]:
        async with self.engine.connect() as conn:
            return await self._read(conn, keys)

    # -- mutations ------------------------------------------------------------

    async def put_index(
        self, data: Casebase[K, V], /, *, conn: AsyncConnection | None = None
    ) -> None:
        """Replace all cases, joining the caller transaction if given.

        Reserve the write before reading the caller's snapshot, so SQLite does
        not need to upgrade a read lock and the snapshot stays current.
        This holds the lock while the changed rows are embedded.
        """
        if conn is None:
            await put_index(self, data)

            return

        async with self._write_transaction(conn, lock=True) as tx:
            patch = compute_index_diff(await self._read(tx), data)
            await self._write(tx, await self.prepare(patch.upsert), patch.delete)

    async def patch_index(
        self, patch: Patch[K, V], /, *, conn: AsyncConnection | None = None
    ) -> list[K]:
        """Insert, replace, delete, and add cases in one transaction, that of `conn` if given, see `cbrkit.typing.Storage`.

        The cases that the patch needs are read in the same transaction as the writes,
        which `_lock_writers` serializes with a table lock on PostgreSQL that still admits readers
        and the write lock on SQLite, for patches that check cases or allocate integer keys.
        Integer keys continue after the largest key of the table.
        Other keys are new UUIDv7 values, as `uuid.UUID` for UUID columns and as strings otherwise.
        """
        if patch.empty and patch.expected is None:
            return []

        # The order of `Writes.written`, which the keys are zipped with after the plan.
        rows = [
            self._codec.encode(value)
            for value in (*patch.upsert.values(), *patch.insert.values(), *patch.add)
        ]
        prepared = Prepared(rows, await self._embed(rows))
        sequential = bool(patch.add) and self.key_type is int
        lock = patch.expected is not None or bool(patch.insert) or sequential

        async with self._write_transaction(conn, lock=lock) as tx:
            stored = await self._read(tx, footprint(patch))
            writes = plan_patch(
                stored,
                patch,
                await self._sequence(tx)
                if sequential
                else partial(new_keys, self.key_type),
                self._codec.encode,
            )

            for row, key in zip(rows, writes.written, strict=True):
                row[self.key] = key

            await self._write(tx, prepared, writes.deleted)

        return list(writes.keys)

    async def _sequence(self, conn: AsyncConnection) -> NewKeys[K]:
        """The allocation of integer keys, which continue after the largest key of the table."""
        kc = self.sa_table.c[self.key]
        last = (await conn.execute(sa.select(sa.func.max(kc)))).scalar()

        return lambda taken, count: new_keys(
            self.key_type, [*taken, *([] if last is None else [last])], count
        )

    def _delete(self, where: sa.ColumnElement[bool]) -> sa.Delete:
        return sa.delete(self.sa_table).where(self.scoped(where))

    async def _delete_returning(
        self, conn: AsyncConnection, where: sa.ColumnElement[bool]
    ) -> Sequence[K]:
        stmt = self._delete(where).returning(self.sa_table.c[self.key])

        return (await conn.scalars(stmt)).all()

    async def delete_where(
        self,
        where: sa.ColumnElement[bool],
        /,
        *,
        conn: AsyncConnection | None = None,
    ) -> Collection[K]:
        """Delete the rows matched by `where`, in the transaction of `conn` if given, and return their keys."""
        async with self._write_transaction(conn) as tx:
            return await self._delete_returning(tx, where)

    async def replace_where(
        self,
        where: sa.ColumnElement[bool],
        data: Casebase[K, V] | Prepared,
        /,
        *,
        conn: AsyncConnection | None = None,
    ) -> Collection[K]:
        """Atomically replace the rows matched by `where` with `data`, which `prepare` may have encoded ahead, and return the old keys.

        A `conn` writes in a savepoint of the transaction of the caller, which then commits it,
        while a refused replacement leaves that transaction as it was.
        Callers must serialize concurrent replacements of the same predicate.
        """
        prepared = data if isinstance(data, Prepared) else await self.prepare(data)

        async with self._write_transaction(conn) as tx:
            old_keys = await self._delete_returning(tx, where)
            await self._write(tx, prepared)

        return old_keys

    # -- index ----------------------------------------------------------------

    def _require_unscoped(self) -> None:
        """Raise `Refused` unless the storage reaches every row, as a rebuild of the table does."""
        if self.is_scoped:
            raise Refused("Only an unscoped storage rebuilds every row of the table")

    async def reconcile(
        self, fingerprint: JsonValue, /, batch_size: int = 1000
    ) -> bool:
        """Fit the index to its declaration and rebuild it if what made it changed, resuming an interrupted rebuild.

        A changed fingerprint empties the index and is recorded as incomplete until every row is indexed again,
        so the next call after an interrupted rebuild indexes only the rows still without an index.
        The rebuild commits page by page, so call it before the storage serves.
        Until it returns, a search mixes the old index with the new one, such as vectors of two models whose distances are meaningless.

        Args:
            fingerprint: What determines the index as a JSON value, such as a mapping of the embedding model and its document prefix,
                with a version that the host raises when the code that computes the embeddings changes.
                It is recorded as JSON text and compared by value, so formatting and key order of the recorded text do not matter.
            batch_size: Rows read and indexed per page of the rebuild.

        Returns:
            Whether the index was rebuilt.

        Raises:
            Refused: When the storage is scoped, since a rebuild writes every row.
        """
        self._require_unscoped()

        async with self.engine.begin() as conn:
            if await self._fit_index(conn, fingerprint):
                return False

        _ = await backfill(
            self._embedded_pages(batch_size, self._unindexed()), self._commit_index
        )

        async with self.engine.begin() as conn:
            await self._complete_index(conn)

        return True

    async def _commit_index(self, prepared: Prepared) -> None:
        """Write the index of the rows in a transaction of its own."""
        async with self.engine.begin() as conn:
            await self._write_index(conn, prepared)

    async def _embedded_pages(
        self, batch_size: int, where: sa.ColumnElement[bool] | None
    ) -> AsyncIterator[Prepared]:
        """Yield the key and value of the rows matching `where` page by page, with their embeddings."""
        text = self.sa_table.c[self.text_column]

        async for page in iter_pages(
            self.engine,
            self.sa_table,
            self.key,
            text,
            where=where,
            batch_size=batch_size,
        ):
            rows = [{self.key: k, self.text_column: v} for k, v in page]

            yield Prepared(rows, await self._embed(rows))


@dataclass(slots=True, frozen=True)
class _Search[K]:
    """A storage search that keeps the underlying writer private."""

    _run: CbrFunc[K, str]
    searches_storage: ClassVar[bool] = True

    async def __call__(
        self, batches: Sequence[Batch[K, str]], /
    ) -> Sequence[Selection[K, str]]:
        return await self._run(batches)


@dataclass(slots=True, frozen=True)
class SQLReader[K: Hashable, V]:
    """A scoped SQL index with no mutation or administration methods."""

    _storage: SQLStorage[K, V]

    def __post_init__(self) -> None:
        if not self._storage.is_scoped:
            raise ValueError("A SQL reader requires a row scope")

    @property
    def key_type(self) -> type[K]:
        """Type of the keys of this index."""
        return self._storage.key_type

    def narrow(self, where: sa.ColumnElement[bool]) -> Self:
        """Further restrict the rows without changing the available operations."""
        return replace(self, _storage=self._storage.narrow(where))

    def retriever(
        self, *, search: Search | None = None, limit: int | None = None
    ) -> CbrFunc[K, str]:
        """Bind a search to the same rows as every other read."""
        return _Search(self._storage.retriever(search=search, limit=limit))

    async def get_index(self) -> Casebase[K, V]:
        """Read all visible cases."""
        return await self._storage.get_index()

    async def get_keys(self) -> Collection[K]:
        """Read the visible keys."""
        return await self._storage.get_keys()

    async def get_cases(self, keys: Collection[K], /) -> Casebase[K, V]:
        """Read visible cases among the requested keys."""
        return await self._storage.get_cases(keys)


@dataclass(slots=True, frozen=True)
class SQLWriter[K: Hashable, V](SQLReader[K, V]):
    """A scoped SQL storage which can change cases but cannot manage the table."""

    async def patch_index(self, patch: Patch[K, V], /) -> Sequence[K]:
        """Apply changes atomically within this scope."""
        return await self._storage.patch_index(patch)

    async def prepare(self, data: Casebase[K, V], /) -> Prepared:
        """Prepare a replacement, reusing embeddings within the scope where supported."""
        return await self._storage.prepare(data, reuse=sa.true())

    async def replace(
        self, data: Casebase[K, V] | Prepared, /, *, conn: AsyncConnection | None = None
    ) -> Collection[K]:
        """Replace only the granted rows and return their old keys."""
        return await self._storage.replace_where(sa.true(), data, conn=conn)


__all__ = [
    "Prepared",
    "SQLReader",
    "SQLStorage",
    "SQLWriter",
    "StorageScope",
    "Unscoped",
    "build_table",
]
