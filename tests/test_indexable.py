"""Tests for indexable storage backends."""

import dataclasses
import itertools
from collections.abc import AsyncGenerator, Callable, Sequence
from pathlib import Path
from typing import Any
from unittest.mock import create_autospec, patch
from uuid import UUID, uuid4

import numpy as np
import pytest
import sqlalchemy as sa
from sqlalchemy import event
from sqlalchemy.dialects import postgresql
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

import cbrkit
from cbrkit.errors import Conflict, Refused
from cbrkit.indexable import (
    HALFVEC,
    PGVECTOR,
    Dense,
    Hybrid,
    Pgvector,
    PgvectorRetriever,
    Prepared,
    Sparse,
    SQLiteVec,
    SQLiteVecRetriever,
    Unscoped,
    Zvec,
    ZvecHandle,
    ZvecRetriever,
    enable_sqlite_vec,
    put_index,
)
from cbrkit.indexable._common import RowCodec
from cbrkit.indexable._pgvector import _recastable
from cbrkit.indexable._sql import backfill
from cbrkit.sim.embed.metrics import Dot
from cbrkit.typing import Batch, NumpyArray, Patch, Selection, Unbounded


class _engine_probe:
    """Observes an async engine: connections currently held, commits so far."""

    def __init__(self, engine: AsyncEngine) -> None:
        self.held = 0
        self.commits = 0
        event.listen(engine.sync_engine, "checkout", self._checkout)
        event.listen(engine.sync_engine, "checkin", self._checkin)
        event.listen(engine.sync_engine, "commit", self._commit)

    def _checkout(self, *_: Any) -> None:
        self.held += 1

    def _checkin(self, *_: Any) -> None:
        self.held -= 1

    def _commit(self, *_: Any) -> None:
        self.commits += 1


async def _toy_embed(texts: Sequence[str]) -> Sequence[NumpyArray]:
    """Deterministic bag-of-keywords embedder."""
    vocab = ("red", "blue", "green", "car", "sky", "fruit")
    rows: list[NumpyArray] = []

    for text in texts:
        lowered = text.lower()
        vec = np.array([float(word in lowered) for word in vocab])

        if not vec.any():
            vec[:] = 1.0

        rows.append(vec)

    return rows


type MakeEngine = Callable[..., AsyncEngine]
type MakeStorage = Callable[..., SQLiteVec[Any, Any]]


@pytest.fixture
async def make_engine() -> AsyncGenerator[MakeEngine]:
    """Create async SQLite engines that load sqlite-vec, in memory unless given a file, and dispose them after the test."""
    engines: list[AsyncEngine] = []

    def make(path: Path | None = None, **kwargs: Any) -> AsyncEngine:
        engine = create_async_engine(
            f"sqlite+aiosqlite:///{'' if path is None else path}", **kwargs
        )
        enable_sqlite_vec(engine)
        engines.append(engine)

        return engine

    yield make

    for engine in engines:
        await engine.dispose()


@pytest.fixture
def make_storage(make_engine: MakeEngine) -> MakeStorage:
    """Create `SQLiteVec` storages of plain text with sparse search over every row, on a new in-memory engine unless given one."""

    def make(engine: AsyncEngine | None = None, **config: Any) -> SQLiteVec[Any, Any]:
        defaults: dict[str, Any] = {
            "value_column": "text",
            "index": Sparse(),
            "scope": Unscoped.TABLE,
            "key_type": str,
        }

        return SQLiteVec(engine or make_engine(), **defaults | config)

    return make


def _hybrid(embedder: Callable[..., Any] = _toy_embed) -> dict[str, Any]:
    """The configuration of a storage with dense and sparse search."""
    return {"index": Hybrid(), "vector_dim": 6, "embedder": embedder}


CASES = {"a": "red sedan car", "b": "blue sky", "c": "red apple fruit"}


async def test_sqlite_vec_dense_sparse_hybrid(
    tmp_path: Path, make_engine: MakeEngine, make_storage: MakeStorage
) -> None:
    """End-to-end dense / sparse / hybrid retrieval over a real SQLite file."""
    storage = make_storage(make_engine(tmp_path / "cases.db"), **_hybrid())
    await storage.create()
    await storage.create()
    await put_index(storage, CASES)
    assert await storage.get_index() == CASES

    dense = SQLiteVecRetriever(storage=storage, search=Dense(), limit=2)
    result = await cbrkit.cycle.run_query(None, "red car", dense)
    assert result.ranking[0] == "a"
    assert result.casebase["a"] == "red sedan car"

    sparse = SQLiteVecRetriever(storage=storage, search=Sparse())
    result = await cbrkit.cycle.run_query(None, "red", sparse)
    assert set(result.casebase) == {"a", "c"}

    hybrid = SQLiteVecRetriever(
        storage=storage,
        search=Hybrid(),
        limit=5,
        where=storage.sa_table.c.text.like("%fruit%"),
    )
    result = await cbrkit.cycle.run_query(None, "red car", hybrid)
    assert set(result.casebase) == {"c"}

    assert (await dense([Batch({}, "red car")]))[0] == Selection({}, {})
    assert (await hybrid([Batch({"a": CASES["a"]}, "red car")]))[0] == Selection({}, {})

    for limit in (None, 5000):
        unbounded = SQLiteVecRetriever(storage=storage, search=Dense(), limit=limit)
        assert set((await unbounded([Batch({"a": ""}, "red")]))[0].casebase) == {"a"}
        assert len((await unbounded([Batch(Unbounded(), "red")]))[0].casebase) == 3

    for query in ("what's up", "c++", "a-b", '"', ""):
        assert (await sparse([Batch(Unbounded(), query)]))[0] == Selection({}, {})

    # deletes propagate to the vec0 shadow via trigger
    await storage.patch_index(Patch(delete=["a"], expected=None))
    result = await cbrkit.cycle.run_query(None, "red car", dense)
    assert "a" not in result.casebase


async def test_sqlite_vec_reconcile(
    tmp_path: Path, make_engine: MakeEngine, make_storage: MakeStorage
) -> None:
    """`reconcile` rebuilds once per fingerprint and recreates shadows of another declaration."""
    engine = make_engine(tmp_path / "cases.db")
    old = make_storage(engine, vector_column="embedding", **_hybrid())
    await old.create()
    await put_index(old, CASES)
    assert await old.reconcile("a")
    assert not await old.reconcile("a")
    assert await old.reconcile("b")

    new = make_storage(engine, vector_column="vector", **_hybrid())
    assert await new.reconcile("b")
    assert not await new.reconcile("b")

    async with engine.begin() as conn:
        await conn.execute(sa.text(f'DROP TABLE "{new.vec_table_name}"'))

    await new.create()
    assert await new.reconcile("b")
    assert not await new.reconcile("b")

    dense = SQLiteVecRetriever(storage=new, search=Dense(), limit=1)
    result = await cbrkit.cycle.run_query(None, "red car", dense)
    assert result.ranking == ("a",)

    sparse = SQLiteVecRetriever(storage=new, search=Sparse())
    result = await cbrkit.cycle.run_query(None, "red", sparse)
    assert set(result.casebase) == {"a", "c"}


async def test_vector_storage_embeds_outside_transactions(
    make_engine: MakeEngine, make_storage: MakeStorage
) -> None:
    """Embedding runs outside the write transaction.

    Embedding inside a transaction keeps a pooled connection checked out
    (on PostgreSQL a session `idle in transaction`) for its whole duration.
    """
    engine = make_engine()
    probe = _engine_probe(engine)
    held_while_populating: list[int] = []

    async def embed(texts: Sequence[str]) -> Sequence[NumpyArray]:
        held_while_populating.append(probe.held)
        return await _toy_embed(texts)

    storage = make_storage(engine, index=Dense(), vector_dim=6, embedder=embed)
    await storage.create()
    await put_index(storage, {"a": "alpha"})
    await storage.patch_index(Patch(upsert={"b": "beta"}, expected=None))
    # Replaces the row matching the filter ("b"), leaving "a" untouched.
    replaced = await storage.replace_where(
        storage.sa_table.c.text == "beta", {"c": "gamma"}
    )

    assert replaced == ["b"]
    await storage.patch_index(Patch(upsert={"d": "delta"}, delete=["a"], expected=None))
    assert await storage.get_index() == {"c": "gamma", "d": "delta"}
    assert held_while_populating == [0, 0, 0, 0]


async def test_sql_writes_prepared_rows_in_the_transaction_of_the_caller(
    make_engine: MakeEngine, make_storage: MakeStorage
) -> None:
    """A write of prepared rows commits or rolls back with the transaction it joins."""
    engine = make_engine(connect_args={"autocommit": False})
    storage = make_storage(engine)
    await storage.create()
    prepared = await storage.prepare({"a": "alpha"})

    with pytest.raises(RuntimeError):
        async with engine.begin() as conn:
            await storage.replace_where(sa.true(), prepared, conn=conn)
            raise RuntimeError

    assert await storage.get_index() == {}

    async with engine.begin() as conn:
        await storage.replace_where(sa.true(), prepared, conn=conn)

    assert await storage.get_index() == {"a": "alpha"}


async def test_sqlite_vec_reconcile_compares_fingerprints_by_value(
    tmp_path: Path, make_engine: MakeEngine, make_storage: MakeStorage
) -> None:
    """A recorded fingerprint of other formatting or key order is the same, unparseable text another."""
    engine = make_engine(tmp_path / "cases.db")
    storage = make_storage(engine, **_hybrid())
    await storage.create()
    await put_index(storage, CASES)
    assert await storage.reconcile({"model": "m", "prefix": "p"})

    async def record(text: str) -> None:
        async with engine.begin() as conn:
            await conn.execute(
                sa.text(
                    f'UPDATE "{storage.fingerprint_table_name}" SET fingerprint = :f'
                ),
                {"f": text},
            )

    await record('{ "prefix" : "p",\n "model": "m" }')
    assert not await storage.reconcile({"model": "m", "prefix": "p"})

    await record("not json")
    assert await storage.reconcile({"model": "m", "prefix": "p"})


async def test_sqlite_vec_reconcile_resumes(
    tmp_path: Path, make_engine: MakeEngine, make_storage: MakeStorage
) -> None:
    """An interrupted rebuild resumes with the rows its committed pages left without vectors."""
    embedded: list[str] = []
    failing = {"c": False}

    async def embed(texts: Sequence[str]) -> Sequence[NumpyArray]:
        if failing["c"] and CASES["c"] in texts:
            raise ConnectionError

        embedded.extend(texts)

        return await _toy_embed(texts)

    engine = make_engine(tmp_path / "cases.db")
    storage = make_storage(engine, **_hybrid(embed))
    await storage.create()
    await put_index(storage, CASES)
    embedded.clear()
    failing["c"] = True

    with pytest.raises(ConnectionError):
        await storage.reconcile("a", batch_size=1)

    # Written outside cbrkit, so its trigger indexes it for FTS5 only.
    async with engine.begin() as conn:
        await conn.execute(
            sa.text("INSERT INTO cases (key, text) VALUES ('d', 'green tree')")
        )

    failing["c"] = False
    assert await storage.reconcile("a", batch_size=1)
    assert not await storage.reconcile("a")
    assert embedded == [CASES["a"], CASES["b"], CASES["c"], "green tree"]

    async with engine.connect() as conn:
        for shadow in (storage.vec_table_name, storage.fts_table_name):
            keys = await conn.scalars(sa.text(f'SELECT key FROM "{shadow}"'))
            assert sorted(keys) == ["a", "b", "c", "d"]


async def test_sqlite_vec_host_table_reindex(
    tmp_path: Path, make_engine: MakeEngine, make_storage: MakeStorage
) -> None:
    """Shadows are cbrkit-owned even when the data table is the host's.

    `create` creates the `vec0` / FTS5 shadows of a host table, and `reconcile`
    backfills them from rows written outside cbrkit.  The host table carries a
    column named like the default `vector_column`: the shadow's columns are a
    separate namespace, so the two must coexist untouched.  Embedding stays
    outside the write transaction, since SQLite allows only a single writer.
    """
    table = sa.Table(
        "cases",
        sa.MetaData(),
        sa.Column("id", sa.Text, primary_key=True),
        sa.Column("text", sa.Text, nullable=False),
        sa.Column("vector", sa.Text, server_default="host"),
    )
    engine = make_engine(tmp_path / "host.db")
    probe = _engine_probe(engine)
    held_while_embedding: list[int] = []

    async def embed(texts: Sequence[str]) -> Sequence[NumpyArray]:
        held_while_embedding.append(probe.held)
        return await _toy_embed(texts)

    async with engine.begin() as conn:
        await conn.run_sync(table.metadata.create_all)
        await conn.execute(
            table.insert(),
            [{"id": "a", "text": "red sedan car"}, {"id": "b", "text": "blue sky"}],
        )

    storage = make_storage(engine, table=table, **_hybrid(embed))
    await storage.create()
    assert await storage.reconcile("a", batch_size=1)
    # Writes through cbrkit keep the shadows in sync from then on.
    await storage.patch_index(Patch(upsert={"c": "green apple"}, expected=None))
    await storage.patch_index(Patch(upsert={"c": "red apple fruit"}, expected=None))
    assert await storage.get_index() == {
        "a": "red sedan car",
        "b": "blue sky",
        "c": "red apple fruit",
    }

    async with engine.connect() as conn:
        assert set((await conn.scalars(sa.select(table.c.vector))).all()) == {"host"}
        vecs = await conn.scalar(sa.text('SELECT count(*) FROM "cases_vec"'))
        fts = await conn.scalar(sa.text('SELECT count(*) FROM "cases_fts"'))

    assert (vecs, fts) == (3, 3)
    # Two rebuild pages plus the upserts, while embedding at most the write of the previous page held.
    assert len(held_while_embedding) == 4
    assert max(held_while_embedding) <= 1


async def test_pgvector_rebuild_pages_outside_transactions(
    tmp_path: Path, make_engine: MakeEngine
) -> None:
    """Re-embedding walks every page without a transaction waiting on the embedder.

    The paging is dialect-agnostic, so a host table (a JSON column standing
    in for the vector) exercises it on SQLite.
    """

    class vec_json(sa.TypeDecorator[Any]):
        """JSON stand-in for `VECTOR`, which SQLite does not have."""

        impl = sa.JSON
        cache_ok = True

        def process_bind_param(self, value: Any, dialect: Any) -> Any:
            return None if value is None else [float(v) for v in value]

    table = sa.Table(
        "cases",
        sa.MetaData(),
        sa.Column("id", sa.Text, primary_key=True),
        sa.Column("text", sa.Text, nullable=False),
        sa.Column("vec", vec_json, nullable=True),
    )
    engine = make_engine(tmp_path / "cases.db")
    probe = _engine_probe(engine)
    held_while_embedding: list[int] = []
    batches: list[int] = []

    async def embed(texts: Sequence[str]) -> Sequence[NumpyArray]:
        held_while_embedding.append(probe.held)
        batches.append(len(texts))
        return [np.asarray([float(len(t))]) for t in texts]

    async with engine.begin() as conn:
        await conn.run_sync(table.metadata.create_all)
        await conn.execute(
            table.insert(),
            [{"id": f"k{i}", "text": "x" * i, "vec": None} for i in range(5)],
        )

    storage = Pgvector[str, str](
        engine,
        table=table,
        value_column="text",
        vector_column="vec",
        embedder=embed,
        scope=Unscoped.TABLE,
        key_type=str,
    )
    pages = storage._embedded_pages(2, None)

    assert await backfill(pages, storage._commit_index) == 5

    async with engine.connect() as conn:
        stored = dict((await conn.execute(sa.select(table.c.id, table.c.vec))).all())

    assert stored == {f"k{i}": [float(i)] for i in range(5)}
    # Every row reached, in pages of two, and while embedding at most the
    # write of the previous page held, which never waits on the embedder.
    assert batches == [2, 2, 1]
    assert max(held_while_embedding) <= 1


async def test_pgvector_prepare_reuses_embeddings(make_engine: MakeEngine) -> None:
    """Reuse a stored embedding and embed only the new text."""
    engine = make_engine()
    storage = Pgvector[str, str](
        engine,
        value_column="text",
        vector_dim=6,
        embedder=_toy_embed,
        scope=Unscoped.TABLE,
        key_type=str,
    )

    async with engine.connect() as conn:
        result = await conn.execute(
            sa.select(sa.literal("red"), sa.literal([2.0] * 6, type_=sa.JSON()))
        )

    with patch.object(AsyncConnection, "execute", return_value=result) as execute:
        prepared = await storage.prepare({"a": "red", "b": "blue"}, reuse=sa.true())

    assert list(prepared.vectors[0]) == [2.0] * 6
    assert prepared.vectors[1].tolist() == [0, 1, 0, 0, 0, 0]
    assert "vector IS NOT NULL" in str(execute.call_args.args[0])


async def test_vector_storages_refuse_a_wrong_count_of_embeddings(
    tmp_path: Path, make_engine: MakeEngine
) -> None:
    async def none(texts: Sequence[str]) -> Sequence[NumpyArray]:
        return []

    engine = make_engine()

    for sql in (Pgvector[str, str], SQLiteVec[str, str]):
        storage = sql(
            engine,
            key_type=str,
            value_column="text",
            vector_dim=6,
            embedder=none,
            scope=Unscoped.TABLE,
        )

        with pytest.raises(ValueError, match="0 results for 1 inputs"):
            await storage.prepare({"a": "red"})

    zvec = Zvec[str, str](ZvecHandle(tmp_path / "cases"), embedder=none, key_type=str)

    with pytest.raises(ValueError, match="0 results for 1 inputs"):
        await zvec.patch_index(Patch(upsert={"a": "red"}, expected=None))

    assert not (tmp_path / "cases").exists()


async def test_pgvector_orders_filtered_rows_by_distance_then_key(
    make_engine: MakeEngine,
) -> None:
    table = sa.Table(
        "cases",
        sa.MetaData(),
        sa.Column("key", sa.Text, primary_key=True),
        sa.Column("text", sa.Text),
        sa.Column("vector", PGVECTOR(3)),
    )
    storage = Pgvector[str, str](
        make_engine(),
        table=table,
        key_type=str,
        value_column="text",
        embedder=_toy_embed,
        scope=table.c.text != "hidden",
    )
    retriever = PgvectorRetriever(
        storage=storage,
        where=table.c.text != "ignored",
        limit=2,
    )
    conn = create_autospec(AsyncConnection, instance=True)
    conn.execute.return_value = create_autospec(sa.Result, instance=True)
    conn.execute.return_value.all.return_value = []
    keys = ["a", "b", "c"]
    search = retriever._dense(np.ones(3), keys, 2, 2)
    await retriever._collect_rows(conn, *search)
    stmt = conn.execute.call_args.args[0]
    distance = table.c.vector.cosine_distance([1.0, 1.0, 1.0])
    expected = (
        sa.select(table.c.key, table.c.text, distance.label("distance"))
        .where(storage.in_keys(keys), storage.scoped(retriever.where))
        .order_by(distance, table.c.key)
        .limit(2)
    )

    assert stmt.compare(expected)


async def test_pgvector_deletes_keys_through_one_array_parameter(
    make_engine: MakeEngine,
) -> None:
    """On PostgreSQL a key delete binds one array, whatever the key count."""
    storage = Pgvector[UUID, str](
        make_engine(),
        key_type=UUID,
        value_column="text",
        index=Sparse(),
        scope=Unscoped.TABLE,
    )
    keys = [uuid4() for _ in range(70_000)]
    stmt = sa.delete(storage.sa_table).where(storage.in_keys(keys))
    compiled = stmt.compile(dialect=postgresql.dialect())

    assert "= ANY" in str(compiled)
    assert len(compiled.params) == 1


async def test_pgvector_upserts_in_place_and_locks_the_table(
    make_engine: MakeEngine,
) -> None:
    """On PostgreSQL the rows go through one `ON CONFLICT` statement that the driver runs per row, after a table lock that admits readers."""
    storage = Pgvector[str, str](
        make_engine(),
        value_column="text",
        vector_dim=3,
        embedder=_toy_embed,
        scope=Unscoped.TABLE,
        key_type=str,
    )
    conn = create_autospec(AsyncConnection, instance=True)
    conn.dialect = postgresql.dialect()
    rows = [{"key": "a", "text": "red"}, {"key": "b", "text": "blue"}]
    vectors = [np.zeros(3), np.ones(3)]

    await storage._lock_writers(conn)
    await storage._do_upsert(conn, Prepared(rows, vectors))

    lock, upsert = (call.args for call in conn.execute.call_args_list)
    sql = str(upsert[0].compile(dialect=conn.dialect))

    assert str(lock[0]) == "LOCK TABLE cases IN SHARE ROW EXCLUSIVE MODE"
    assert (
        "ON CONFLICT (key) DO UPDATE SET text = excluded.text, vector = excluded.vector"
        in sql
    )
    assert [sorted(row) for row in upsert[1]] == [["key", "text", "vector"]] * 2


async def test_pgvector_reconcile_replaces_columns_as_declared(
    make_engine: MakeEngine,
) -> None:
    """The columns that `reconcile` swaps are added as declared, an empty vector column nullable until filled."""
    storage = Pgvector[str, str](
        make_engine(),
        value_column="text",
        vector_dim=3,
        index=Hybrid(),
        tsvector_config=("german", "english"),
        embedder=_toy_embed,
        scope=Unscoped.TABLE,
        key_type=str,
    )
    dialect = postgresql.dialect()
    columns = storage.sa_table.c
    conn = create_autospec(sa.Connection, instance=True)
    conn.dialect = dialect
    storage._replace_column(
        conn, storage._detached_column(columns.vector, nullable=True)
    )
    storage._replace_column(conn, storage._detached_column(columns._tsvec))
    comment = sa.schema.SetColumnComment(
        storage._detached_column(columns.vector, comment="m")
    )

    assert [
        *(str(call.args[0]) for call in conn.execute.call_args_list),
        str(comment.compile(dialect=dialect)),
    ] == [
        "ALTER TABLE cases DROP COLUMN vector",
        "ALTER TABLE cases ADD COLUMN vector VECTOR(3)",
        "ALTER TABLE cases DROP COLUMN _tsvec",
        (
            "ALTER TABLE cases ADD COLUMN _tsvec TSVECTOR GENERATED ALWAYS AS "
            "(to_tsvector('german', text) || to_tsvector('english', text)) STORED NOT NULL"
        ),
        "COMMENT ON COLUMN cases.vector IS 'm'",
    ]
    assert _recastable(HALFVEC(3), PGVECTOR(3))
    assert not _recastable(HALFVEC(3), PGVECTOR(4))


async def test_sqlite_vec_uuid_keys_and_native_where(
    make_storage: MakeStorage,
) -> None:
    """Keys come back as the key column's Python type, here `UUID`.

    Covers the main table, both shadow tables (bound through the key type, so
    the joins match), and native SQLAlchemy `where` expressions.
    """
    a, b, c = uuid4(), uuid4(), uuid4()
    cases = {a: "red sedan car", b: "blue sky", c: "red apple fruit"}
    storage = make_storage(key_type=UUID, **_hybrid())
    await storage.create()
    text = storage.sa_table.c.text
    await put_index(storage, cases)
    assert await storage.get_index() == cases

    dense = SQLiteVecRetriever(storage=storage, search=Dense(), limit=1)
    _, sm = (await dense([Batch(Unbounded(), "red car")]))[0]
    assert list(sm) == [a]

    hybrid = SQLiteVecRetriever(storage=storage, limit=5, where=text.like("%red%"))
    _, sm = (await hybrid([Batch(Unbounded(), "red car")]))[0]
    assert set(sm) == {a, c}

    assert await storage.delete_where(text.like("%fruit%")) == [c]
    await storage.patch_index(Patch(delete=[b], expected=None))
    _, sm = (await hybrid([Batch(Unbounded(), "red")]))[0]
    assert set(sm) == {a}


@pytest.mark.parametrize("key_type", ["integer", "text"])
async def test_sql_allocates_keys_in_the_write_transaction(
    key_type: str, make_storage: MakeStorage
) -> None:
    integer = key_type == "integer"
    storage = make_storage(value_column="value", key_type=int if integer else str)
    await storage.create()
    await storage.patch_index(
        Patch(upsert={4: "a"} if integer else {"a": "a"}, expected=None)
    )
    keys = await storage.patch_index(
        Patch(delete=[4] if integer else ["a"], add=["b", "c"], expected=None)
    )

    assert dict(await storage.get_index()) == dict(zip(keys, ["b", "c"], strict=True))
    assert keys == [5, 6] if integer else all(len(k) == 36 for k in keys)

    inserted = 9 if integer else "z"
    added = await storage.patch_index(
        Patch(add=["e"], insert={inserted: "d"}, expected=None)
    )

    assert added == [10] if integer else len(added[0]) == 36

    with pytest.raises(Conflict):
        await storage.patch_index(Patch(insert={inserted: "f"}, expected=None))


async def test_sql_scope_restricts_reads_and_writes(
    make_engine: MakeEngine, make_storage: MakeStorage
) -> None:
    """Storages scoped to one owner share a host table of plain text without seeing or touching the rows of another."""

    def owner_of(ctx: Any) -> str:
        return ctx.get_current_parameters()["key"].split(":")[0]

    table = sa.Table(
        "cases",
        sa.MetaData(),
        sa.Column("key", sa.Text, primary_key=True),
        sa.Column("owner", sa.Text, default=owner_of),
        sa.Column("text", sa.Text),
    )
    engine = make_engine()

    def scoped(owner: str) -> SQLiteVec[Any, Any]:
        return make_storage(engine, table=table, scope=table.c.owner == owner)

    def rows(owner: str, *texts: str) -> dict[str, str]:
        return {f"{owner}:{i}": t for i, t in enumerate(texts)}

    async with engine.begin() as conn:
        await conn.run_sync(table.create)

    alice, bob = scoped("alice"), scoped("bob")
    await alice.create()
    await put_index(alice, rows("alice", "red car", "blue sky"))
    await put_index(bob, rows("bob", "red car"))
    await put_index(alice, rows("alice", "red car"))
    assert await alice.get_index() == rows("alice", "red car")
    assert await bob.get_index() == rows("bob", "red car")
    assert await alice.get_keys() == ["alice:0"]
    assert await alice.get_cases(["alice:0", "bob:0", "alice:9"]) == rows(
        "alice", "red car"
    )
    assert await alice.get_cases([]) == {}

    await alice.patch_index(
        Patch(upsert=rows("alice", "green car"), expected=rows("alice", "red car"))
    )

    for write in (
        put_index(alice, rows("bob", "stolen")),
        alice.patch_index(Patch(upsert={"bob:1": "added"}, expected=None)),
        alice.replace_where(sa.true(), rows("bob", "stolen")),
    ):
        with pytest.raises(Refused):
            await write

    assert await alice.get_index() == rows("alice", "green car")
    assert await bob.get_index() == rows("bob", "red car")

    reader = alice.reader(scope=sa.true())
    writer = alice.writer(scope=sa.true())
    assert not hasattr(reader, "patch_index") and not hasattr(reader, "engine")
    assert not hasattr(writer, "reconcile")
    assert await reader.get_cases(["bob:0"]) == {}
    assert await writer.narrow(table.c.owner == "bob").get_keys() == []
    with pytest.raises(Refused):
        await writer.replace(rows("bob", "stolen"))

    retriever = reader.retriever()
    assert not hasattr(retriever, "storage")
    _, sm = (await retriever([Batch(Unbounded(), "car")]))[0]
    assert set(sm) == {"alice:0"}

    assert await alice.narrow(table.c.owner == "bob").get_index() == {}
    assert await alice.narrow(sa.true()).get_index() == rows("alice", "green car")

    with pytest.raises(Refused):
        await alice.reconcile("fingerprint")


async def test_sqlite_open_rolls_back_first_savepoint(tmp_path: Path) -> None:
    async with SQLiteVec[str, str].open(
        tmp_path / "cases.db",
        key_type=str,
        value_column="text",
        index=Sparse(),
        scope=Unscoped.TABLE,
    ) as storage:
        async with storage.engine.begin() as conn:
            await storage.put_index(CASES, conn=conn)
            await storage.put_index({"d": "green"}, conn=conn)

            assert await storage.get_index(conn=conn) == {"d": "green"}

            await conn.rollback()

        assert await storage.get_index() == {}


async def test_sql_refused_write_leaves_the_transaction_of_the_caller(
    make_engine: MakeEngine, make_storage: MakeStorage
) -> None:
    """A refused replacement in the transaction of the caller deletes and inserts nothing, even if the caller commits."""
    table = sa.Table(
        "cases",
        sa.MetaData(),
        sa.Column("key", sa.Text, primary_key=True),
        sa.Column(
            "owner",
            sa.Text,
            default=lambda ctx: ctx.get_current_parameters()["key"].split(":")[0],
        ),
        sa.Column("text", sa.Text),
    )
    engine = make_engine(connect_args={"autocommit": False})
    alice = make_storage(engine, table=table, scope=table.c.owner == "alice")

    async with engine.begin() as conn:
        await conn.run_sync(table.create)

    await alice.create()
    await put_index(alice, {"alice:0": "red car"})

    async with engine.begin() as conn:
        with pytest.raises(Refused):
            await alice.replace_where(sa.true(), {"bob:0": "stolen"}, conn=conn)

    assert await alice.get_index() == {"alice:0": "red car"}

    async with engine.connect() as conn:
        assert await conn.scalar(sa.select(sa.func.count()).select_from(table)) == 1


async def test_sql_upsert_keeps_unwritten_columns_and_applies_onupdate(
    make_engine: MakeEngine, make_storage: MakeStorage
) -> None:
    """A replaced row keeps its server default and gets the `onupdate`, evaluated once per statement."""
    counter = itertools.count(1)
    table = sa.Table(
        "cases",
        sa.MetaData(),
        sa.Column("key", sa.Text, primary_key=True),
        sa.Column("text", sa.Text),
        sa.Column("created_at", sa.Integer, server_default=sa.text("(random())")),
        sa.Column("updated_at", sa.Integer, default=0, onupdate=lambda: next(counter)),
    )
    engine = make_engine()
    storage = make_storage(engine, table=table)

    async def stamps() -> list[tuple[int, int]]:
        async with engine.connect() as conn:
            stmt = sa.select(table.c.created_at, table.c.updated_at).order_by(
                table.c.key
            )
            return [(c, u) for c, u in (await conn.execute(stmt)).all()]

    async with engine.begin() as conn:
        await conn.run_sync(table.create)

    await storage.create()
    await put_index(storage, {"a": "alpha", "b": "beta"})
    before = await stamps()
    await put_index(storage, {"a": "gamma", "b": "delta"})

    assert [u for _, u in before] == [0, 0]
    # each upsert statement evaluates the onupdate once, even when nothing conflicts
    assert await stamps() == [(c, 2) for c, _ in before]
    assert await storage.get_index() == {"a": "gamma", "b": "delta"}


async def test_sql_rejects_an_onupdate_reading_the_context(
    make_storage: MakeStorage,
) -> None:
    def text_length(ctx: Any) -> int:
        return len(ctx.get_current_parameters()["text"])

    table = sa.Table(
        "cases",
        sa.MetaData(),
        sa.Column("key", sa.Text, primary_key=True),
        sa.Column("text", sa.Text),
        sa.Column("updated_at", sa.Integer, onupdate=text_length),
    )

    with pytest.raises(TypeError, match="updated_at"):
        make_storage(table=table)


async def test_sql_round_trips_declarative_models(make_storage: MakeStorage) -> None:
    """Resolve SQL column names to the attributes of a plain declarative model."""

    class Base(DeclarativeBase):
        pass

    class Doc(Base):
        __tablename__ = "docs"
        key: Mapped[str] = mapped_column("id", primary_key=True)
        body: Mapped[str] = mapped_column("text")

    storage = make_storage(model=Doc)

    async with storage.engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    await storage.create()
    await storage.patch_index(Patch(upsert={"a": Doc(body="alpha")}, expected=None))
    doc = (await storage.get_index())["a"]

    assert (doc.key, doc.body) == ("a", "alpha")


async def test_zvec_dense_fts_hybrid(tmp_path: Path) -> None:
    """End-to-end dense / FTS-sparse / hybrid retrieval over a real zvec collection."""

    def _build() -> Zvec[str, str]:
        return Zvec[str, str](
            ZvecHandle(tmp_path / "cases"),
            index=Hybrid(),
            embedder=_toy_embed,
            key_type=str,
        )

    storage = _build()
    assert not await storage.get_index()
    assert await ZvecRetriever(storage=storage)([Batch(Unbounded(), "red")]) == [
        Selection({}, {})
    ]
    await put_index(storage, CASES)
    assert await storage.get_index() == CASES

    dense = ZvecRetriever(storage=storage, search=Dense(), limit=2)
    cb, sm = (await dense([Batch(Unbounded(), "red car")]))[0]
    assert next(iter(sm)) == "a"
    assert cb["a"] == "red sedan car"

    sparse = ZvecRetriever(storage=storage, search=Sparse())
    _, sm = (await sparse([Batch(Unbounded(), "red")]))[0]
    assert set(sm) == {"a", "c"}

    hybrid = ZvecRetriever(storage=storage, search=Hybrid(), limit=5)
    _, sm = (await hybrid([Batch(Unbounded(), "red car")]))[0]
    assert {"a", "c"} <= set(sm)

    # the fusion honours the weights, so a dense-only weighting keeps the dense ranking
    _, dense_sm = (
        await ZvecRetriever(storage=storage, search=Dense())(
            [Batch(Unbounded(), "red car")]
        )
    )[0]
    weighted = ZvecRetriever(storage=storage, search=Hybrid(weights=(1.0, 0.0)))
    _, sm = (await weighted([Batch(Unbounded(), "red car")]))[0]
    assert list(sm) == list(dense_sm)

    # deletes propagate to the FTS index and persist for a new storage
    await storage.patch_index(Patch(delete=["a"], expected=None))
    await storage.handle.aclose()
    reopened = _build()
    retriever = ZvecRetriever(storage=reopened, search=Sparse())
    _, sm = (await retriever([Batch(Unbounded(), "red")]))[0]
    assert set(sm) == {"c"}
    await reopened.handle.aclose()

    # a keyed insert conflicts with a stored case
    await storage.patch_index(Patch(insert={"a": "red apple"}, expected=None))
    with pytest.raises(Conflict):
        await storage.patch_index(Patch(insert={"c": "green"}, expected=None))

    await storage.handle.aclose()


def test_codec_restores_the_key_into_a_field_the_model_generates() -> None:
    @dataclasses.dataclass
    class Row:
        text: str
        id: str = dataclasses.field(init=False, default="generated")

    codec = RowCodec.build(model=Row, columns=("text",), key_column="id")

    assert codec.decode({"text": "a"}, "k").id == "k"


def test_codec_restores_a_non_init_field_of_a_frozen_model() -> None:
    @dataclasses.dataclass(frozen=True)
    class Row:
        text: str
        tag: str = dataclasses.field(init=False, default="generated")

    codec = RowCodec.build(model=Row, columns=("text", "tag"))

    assert codec.decode({"text": "a", "tag": "t"}).tag == "t"


async def test_dot_metric_ranks_the_largest_product_first(tmp_path: Path) -> None:
    """The dense scores of zvec grow with the dot product."""
    zvec = Zvec[str, str](
        ZvecHandle(tmp_path / "zvec"),
        embedder=_toy_embed,
        metric=Dot(),
        key_type=str,
    )
    await put_index(zvec, CASES)
    _, sm = (await ZvecRetriever(storage=zvec)([Batch(Unbounded(), "red car")]))[0]

    assert list(sm)[:2] == ["a", "c"]

    await zvec.handle.aclose()


async def test_zvec_writes_more_documents_than_one_batch(tmp_path: Path) -> None:
    storage = Zvec[str, str](
        ZvecHandle(tmp_path / "cases"), index=Sparse(), key_type=str
    )
    cases = {str(i): f"case {i}" for i in range(1100)}
    await put_index(storage, cases)
    assert await storage.get_index() == cases
    assert set(await storage.get_keys()) == set(cases)
    assert await storage.get_cases([*cases, "missing"]) == cases
    assert await storage.get_cases([]) == {}
    await put_index(storage, {})
    assert not await storage.get_index()
    await storage.handle.aclose()


async def test_zvec_conflict_creates_no_collection_and_fields_may_vary(
    tmp_path: Path,
) -> None:
    @dataclasses.dataclass(frozen=True)
    class Doc:
        text: str
        n: int | None = None
        x: float | None = None

    path = tmp_path / "cases"
    storage = Zvec[str, Doc](
        ZvecHandle(path),
        index=Sparse(),
        model=Doc,
        value_column="text",
        key_type=str,
    )

    with pytest.raises(Conflict):
        await storage.patch_index(
            Patch(upsert={"a": Doc("a")}, expected={"b": Doc("b")})
        )

    assert not path.exists()

    cases = {"a": Doc("a"), "b": Doc("b", 1, 1), "c": Doc("c", 2, 0.5)}
    await put_index(storage, cases)
    assert await storage.get_index() == cases
    await storage.handle.aclose()


async def test_in_memory_put_index_compares_arrays() -> None:
    storage = cbrkit.indexable.InMemory({0: np.zeros(2)}, key_type=int)
    await put_index(storage, {0: np.ones(2), 1: np.zeros(2)})
    assert sorted(await storage.get_index()) == [0, 1]


async def test_put_index_twice_with_a_mapped_class_without_equality(
    make_storage: MakeStorage,
) -> None:
    class Base(DeclarativeBase):
        pass

    class Note(Base):
        __tablename__ = "notes"
        id: Mapped[str] = mapped_column(primary_key=True)
        body: Mapped[str] = mapped_column()

    storage = make_storage(model=Note, value_column="body")

    async with storage.engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    await storage.create()

    data = {"a": Note(id="a", body="x"), "b": Note(id="b", body="y")}
    await storage.patch_index(Patch(upsert=data, expected=None))
    await storage.patch_index(Patch(upsert=data, expected=await storage.get_index()))
    await put_index(storage, data)
    await put_index(storage, data)


async def test_sqlite_binds_large_key_sets_once(make_storage: MakeStorage) -> None:
    storage = make_storage(key_type=UUID, value_column="value")
    a, b = uuid4(), uuid4()
    await storage.create()
    await put_index(storage, {a: "alpha", b: "alpha beta"})

    keys = [*(uuid4() for _ in range(40_000)), a]
    where = storage.in_keys(keys)
    stmt = sa.delete(storage.sa_table).where(where)
    compiled = stmt.compile(
        dialect=storage.engine.dialect, compile_kwargs={"render_postcompile": True}
    )
    assert len(compiled.params) == 1
    assert await storage.get_cases(keys) == {a: "alpha"}
    sparse = SQLiteVecRetriever(storage=storage, search=Sparse())
    result = await sparse([Batch(dict.fromkeys(keys, ""), "alpha")])
    assert set(result[0].casebase) == {a}
    assert await storage.delete_where(where) == [a]
    assert await storage.get_index() == {b: "alpha beta"}


async def test_narrow_shares_the_table_of_a_host_and_refuses_a_built_one(
    make_engine: MakeEngine, make_storage: MakeStorage
) -> None:
    table = sa.Table(
        "cases",
        sa.MetaData(),
        sa.Column("key", sa.Text, primary_key=True),
        sa.Column("value", sa.Text),
    )
    engine = make_engine()
    storage = make_storage(engine, table=table, value_column="value")
    narrowed = storage.narrow(table.c.value == "alpha")

    assert narrowed.sa_table is table

    async with engine.begin() as conn:
        await conn.run_sync(table.create)

    await storage.create()
    await put_index(storage, {"a": "alpha", "b": "beta"})
    assert await narrowed.get_index() == {"a": "alpha"}
    assert await narrowed.narrow(table.c.key == "b").get_index() == {}

    with pytest.raises(ValueError, match="host"):
        make_storage(engine, value_column="value").narrow(sa.true())


async def test_sqlite_vec_retriever_searches_only_the_given_cases(
    make_storage: MakeStorage,
) -> None:
    storage = make_storage(value_column="value", **_hybrid())
    await storage.create()
    await put_index(storage, CASES)

    for search in (Dense(), Sparse(), Hybrid()):
        retriever = SQLiteVecRetriever(storage=storage, search=search, limit=1)
        batch = Batch({"b": "blue sky", "c": "red apple fruit"}, "red")
        _, sm = (await retriever([batch]))[0]
        assert list(sm) == ["c"]
