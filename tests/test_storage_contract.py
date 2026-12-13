"""The contract of every storage, run against each backend that needs no server and each type of keys it supports."""

import asyncio
from collections.abc import AsyncGenerator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest
from pydantic import TypeAdapter

from cbrkit.errors import Conflict
from cbrkit.indexable import (
    InMemory,
    Pgvector,
    Sparse,
    SQLiteVec,
    SQLiteVecRetriever,
    Unscoped,
    Zvec,
    ZvecHandle,
    ZvecRetriever,
    put_index,
)
from cbrkit.io import FileStorage, Source, TypedStorage
from cbrkit.typing import Batch, Patch, Storage, Unbounded


@dataclass(frozen=True, slots=True)
class Keys[K]:
    """The type of keys and four of its values, of which `missing` is never stored."""

    kind: type[K]
    a: K
    b: K
    c: K
    missing: K


KEYS: dict[str, Keys[Any]] = {
    "int": Keys(int, 0, 1, 2, 99),
    "str": Keys(str, "a", "b", "c", "missing"),
    "uuid": Keys(UUID, UUID(int=1), UUID(int=2), UUID(int=3), UUID(int=99)),
}


@dataclass(frozen=True, slots=True)
class Stored:
    """A storage holding the cases `alpha` under `a` and `beta` under `b`, with the keys it takes."""

    storage: Storage[Any, str]
    keys: Keys[Any]


type Backend = Callable[
    [Path, Keys[Any]], AbstractAsyncContextManager[Storage[Any, str]]
]


@asynccontextmanager
async def _memory(path: Path, keys: Keys[Any]) -> AsyncGenerator[Storage[Any, str]]:
    yield InMemory[Any, str](key_type=keys.kind)


@asynccontextmanager
async def _typed(path: Path, keys: Keys[Any]) -> AsyncGenerator[Storage[Any, str]]:
    yield TypedStorage(
        storage=InMemory[Any, str](key_type=keys.kind), adapter=TypeAdapter(str)
    )


@asynccontextmanager
async def _sqlite_vec(path: Path, keys: Keys[Any]) -> AsyncGenerator[Storage[Any, str]]:
    pytest.importorskip("sqlite_vec")
    pytest.importorskip("aiosqlite")

    async with SQLiteVec[Any, str].open(
        path / "cases.db",
        key_type=keys.kind,
        value_column="text",
        index=Sparse(),
        scope=Unscoped.TABLE,
    ) as storage:
        yield storage


@asynccontextmanager
async def _zvec(path: Path, keys: Keys[Any]) -> AsyncGenerator[Storage[Any, str]]:
    pytest.importorskip("zvec")

    async with ZvecHandle(path / "cases") as handle:
        yield Zvec[Any, str](handle, key_type=keys.kind, index=Sparse())


def _pgvector(storage: Pgvector[Any, str]) -> Storage[Any, str]:
    """Pgvector needs a live PostgreSQL, so the type checker alone verifies that it is a storage."""
    return storage


BACKENDS: dict[str, tuple[Backend, tuple[str, ...]]] = {
    "memory": (_memory, ("int", "str", "uuid")),
    "typed-memory": (_typed, ("int", "str", "uuid")),
    "sqlite-vec": (_sqlite_vec, ("int", "str", "uuid")),
    # a zvec id is text, so it cannot continue integers
    "zvec": (_zvec, ("str", "uuid")),
}
SEARCHABLE = ("sqlite-vec", "zvec")


def _params(backends: tuple[str, ...]) -> list[Any]:
    return [
        pytest.param((name, kind), id=f"{name}-{kind}")
        for name in backends
        for kind in BACKENDS[name][1]
    ]


@pytest.fixture(params=_params(tuple(BACKENDS)))
async def stored(
    request: pytest.FixtureRequest, tmp_path: Path
) -> AsyncGenerator[Stored]:
    name, kind = request.param
    keys = KEYS[kind]

    async with BACKENDS[name][0](tmp_path, keys) as opened:
        await opened.patch_index(
            Patch(upsert={keys.a: "alpha", keys.b: "beta"}, expected=None)
        )

        yield Stored(opened, keys)


async def _cases(storage: Storage[Any, str]) -> dict[Any, str]:
    return dict(await storage.get_index())


async def test_declares_and_returns_keys_of_its_type(stored: Stored) -> None:
    storage, keys = stored.storage, stored.keys
    added = await storage.patch_index(Patch(add=["gamma"], expected=None))

    assert storage.key_type is keys.kind
    assert {type(key) for key in await storage.get_keys()} == {keys.kind}
    assert {type(key) for key in await _cases(storage)} == {keys.kind}
    assert {type(key) for key in added} == {keys.kind}


async def test_reads_keys_and_cases(stored: Stored) -> None:
    storage, k = stored.storage, stored.keys

    assert set(await storage.get_keys()) == {k.a, k.b}
    assert await storage.get_cases([k.b, k.missing]) == {k.b: "beta"}
    assert await storage.get_cases([]) == {}


async def test_adds_cases_under_distinct_new_keys(stored: Stored) -> None:
    storage, k = stored.storage, stored.keys
    keys = await storage.patch_index(Patch(add=["gamma", "delta"], expected=None))

    assert len(set(keys)) == 2
    assert not {k.a, k.b} & set(keys)
    assert await storage.get_cases(keys) == dict(zip(keys, ["gamma", "delta"]))

    if k.kind is int:
        assert keys == [k.b + 1, k.b + 2]


async def test_writes_and_deletes_as_one_patch(stored: Stored) -> None:
    storage, k = stored.storage, stored.keys
    keys = await storage.patch_index(
        Patch(
            upsert={k.a: "ALPHA"}, delete=[k.b, k.missing], add=["gamma"], expected=None
        )
    )

    assert await _cases(storage) == {k.a: "ALPHA", keys[0]: "gamma"}
    assert await storage.patch_index(Patch(expected=None)) == []


async def test_refuses_a_case_changed_twice(stored: Stored) -> None:
    storage, k = stored.storage, stored.keys

    with pytest.raises(ValueError, match="once"):
        await storage.patch_index(Patch(upsert={k.a: "x"}, delete=[k.a], expected=None))

    assert await _cases(storage) == {k.a: "alpha", k.b: "beta"}


async def test_an_insert_conflict_writes_nothing(stored: Stored) -> None:
    storage, k = stored.storage, stored.keys

    with pytest.raises(Conflict):
        await storage.patch_index(
            Patch(upsert={k.c: "gamma"}, insert={k.a: "x"}, delete=[k.b], expected=None)
        )

    assert await _cases(storage) == {k.a: "alpha", k.b: "beta"}

    await storage.patch_index(Patch(insert={k.c: "gamma"}, expected=None))

    assert (await storage.get_cases([k.c])) == {k.c: "gamma"}


async def test_expected_cases_must_be_all_of_them(stored: Stored) -> None:
    storage, k = stored.storage, stored.keys

    await storage.patch_index(
        Patch(upsert={k.a: "ALPHA"}, expected={k.a: "alpha", k.b: "beta"})
    )

    for stale in (
        {k.a: "alpha", k.b: "beta"},
        {k.a: "ALPHA"},
        {k.a: "ALPHA", k.b: "beta", k.c: "gamma"},
    ):
        with pytest.raises(Conflict):
            await storage.patch_index(Patch(upsert={k.a: "x"}, expected=stale))

    assert await _cases(storage) == {k.a: "ALPHA", k.b: "beta"}


async def test_empty_patch_checks_expected_cases(stored: Stored) -> None:
    """A plan that keeps all cases still depends on the cases it read."""
    storage, k = stored.storage, stored.keys
    snapshot = Patch(expected=await storage.get_index())
    partial = Patch(expected={k.a: "alpha"}, partial=True)

    assert await storage.patch_index(snapshot) == []
    assert await storage.patch_index(partial) == []

    await storage.patch_index(Patch(delete=[k.a], expected=None))

    for stale in (snapshot, partial):
        with pytest.raises(Conflict):
            await storage.patch_index(stale)

    with pytest.raises(Conflict):
        await storage.patch_index(Patch(expected={}))

    assert await _cases(storage) == {k.b: "beta"}


async def test_empty_patch_preserves_missing_file(tmp_path: Path) -> None:
    """Checking a missing file leaves it absent."""
    path = tmp_path / "cases.jsonl"
    storage = FileStorage(path=path, source=Source(format="jsonl"))

    assert await storage.patch_index(Patch(expected={})) == []

    with pytest.raises(Conflict):
        await storage.patch_index(Patch(expected={0: {"a": 1}}))

    assert not path.exists()


async def test_partial_expected_cases_check_only_what_was_read(stored: Stored) -> None:
    storage, k = stored.storage, stored.keys

    def update(key: Any, expected: dict[Any, str]) -> Patch[Any, str]:
        return Patch(upsert={key: "x"}, expected=expected, partial=True)

    await storage.patch_index(update(k.a, {k.a: "alpha"}))

    for stale in (
        update(k.a, {k.a: "alpha"}),
        update(k.b, {}),
        update(k.a, {k.c: "y"}),
    ):
        with pytest.raises(Conflict):
            await storage.patch_index(stale)

    await storage.patch_index(update(k.c, {}))

    assert await _cases(storage) == {k.a: "x", k.b: "beta", k.c: "x"}


async def test_concurrent_adds_lose_no_case(stored: Stored) -> None:
    storage = stored.storage
    results = await asyncio.gather(
        *(storage.patch_index(Patch(add=[str(i)], expected=None)) for i in range(20))
    )
    keys = [key for (key,) in results]

    assert len(set(keys)) == 20
    assert sorted((await _cases(storage)).values()) == sorted(
        ["alpha", "beta", *map(str, range(20))]
    )


async def test_concurrent_writers_of_one_case_conflict(stored: Stored) -> None:
    storage, k = stored.storage, stored.keys
    results = await asyncio.gather(
        *(
            storage.patch_index(
                Patch(upsert={k.a: name}, expected={k.a: "alpha"}, partial=True)
            )
            for name in ("x", "y")
        ),
        return_exceptions=True,
    )

    assert sum(isinstance(result, Conflict) for result in results) == 1
    assert (await _cases(storage))[k.a] in {"x", "y"}


async def test_put_index_writes_the_difference(stored: Stored) -> None:
    storage, k = stored.storage, stored.keys

    await put_index(storage, {k.b: "beta", k.c: "gamma"})

    assert await _cases(storage) == {k.b: "beta", k.c: "gamma"}


@pytest.fixture(params=_params(SEARCHABLE))
async def searchable(
    request: pytest.FixtureRequest, tmp_path: Path
) -> AsyncGenerator[Stored]:
    name, kind = request.param
    keys = KEYS[kind]

    async with BACKENDS[name][0](tmp_path, keys) as opened:
        await opened.patch_index(
            Patch(
                upsert={
                    keys.a: "red sedan car",
                    keys.b: "blue sky",
                    keys.c: "red fruit",
                },
                expected=None,
            )
        )

        yield Stored(opened, keys)


async def test_retrievers_search_the_text_of_their_storage(
    searchable: Stored,
) -> None:
    storage, k = searchable.storage, searchable.keys

    if isinstance(storage, SQLiteVec):
        retriever = SQLiteVecRetriever(storage=storage)
    else:
        assert isinstance(storage, Zvec)
        retriever = ZvecRetriever(storage=storage)

    hits = await retriever([Batch(Unbounded(), "red")])
    inside = await retriever([Batch({k.c: "red fruit", k.b: "blue sky"}, "red")])

    assert set(hits[0].casebase) == {k.a, k.c}
    assert set(inside[0].casebase) == {k.c}

    await storage.patch_index(Patch(delete=[k.a], expected=None))

    assert set((await retriever([Batch(Unbounded(), "red")]))[0].casebase) == {k.c}


async def test_typed_patch_compares_defaulted_cases() -> None:
    @dataclass(frozen=True, slots=True, eq=False)
    class Record:
        count: int = 0

    storage = TypedStorage(
        storage=InMemory[int, dict[str, int]]({0: {}}, key_type=int),
        adapter=TypeAdapter(Record),
    )
    patch = Patch(upsert={0: Record(1)}, expected=await storage.get_index())
    await storage.patch_index(patch)

    with pytest.raises(Conflict):
        await storage.patch_index(patch)
