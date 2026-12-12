"""Planning and checking of the patches that a storage applies, shared by every storage.

`cbrkit.indexable` exports the minimum that a storage of your own needs: `plan_patch` with its `Writes`, `new_keys`, `retry_conflicts`, `put_index`, and the `SnapshotIndex` base.
The other helpers serve the storages of cbrkit that plan parts of a patch inside their own transaction.
"""

import random
from abc import ABC, abstractmethod
from collections.abc import (
    Awaitable,
    Callable,
    Collection,
    Iterable,
    Mapping,
    Sequence,
)
from collections.abc import Set as AbstractSet
from typing import Any, NamedTuple, Protocol

import anyio

from ._shared.frozendict import frozendict
from .errors import Conflict, Refused
from .typing import Casebase, Patch

__all__ = [
    "BACKOFF",
    "RETRIES",
    "NewKeys",
    "SnapshotIndex",
    "Writes",
    "changed_keys",
    "check_absent",
    "check_expected",
    "compute_index_diff",
    "differs",
    "footprint",
    "merge_patch",
    "plan_patch",
    "put_index",
    "retry_conflicts",
]

RETRIES = 2
"""How often a run is planned again when the storage changed before its changes were applied."""

BACKOFF = 0.05
"""Seconds that the wait before the first new plan is at most, which doubles with every one."""

type NewKeys[K] = Callable[[Collection[K], int], list[K]]
"""Allocates the keys of a number of new cases outside the keys taken so far."""


class Writes[K, V](NamedTuple):
    """What a patch does to the stored cases, see `plan_patch`.

    Args:
        written: The cases that it writes under their keys, the added ones under their new keys included.
        deleted: The keys that it deletes.
        keys: The new keys of the added cases, in their order.
    """

    written: Mapping[K, V]
    deleted: AbstractSet[K]
    keys: Sequence[K]

    def apply(self, cases: Casebase[K, V], /) -> frozendict[K, V]:
        """The cases after the patch that writes and deletes them.

        Examples:
            >>> from functools import partial
            >>> from cbrkit.indexable import new_keys
            >>> patch = Patch(upsert={1: "c"}, delete=[0], add=["d"], expected=None)
            >>> plan_patch({0: "a", 1: "b"}, patch, partial(new_keys, int)).apply({0: "a", 1: "b"})
            frozendict({1: 'c', 2: 'd'})
        """
        result = {key: case for key, case in cases.items() if key not in self.deleted}
        result.update(self.written)

        return frozendict.adopt(result)


class SnapshotIndex[K, V](ABC):
    """The base of a `cbrkit.typing.Index` that reads all its cases from a snapshot, which supplies `get_keys` and `get_cases` from `get_index`.

    Examples:
        >>> import asyncio
        >>> class Fixed(SnapshotIndex[int, str]):
        ...     async def get_index(self) -> Casebase[int, str]:
        ...         return {0: "a", 1: "b"}
        >>> asyncio.run(Fixed().get_cases([1, 5]))
        {1: 'b'}
    """

    @abstractmethod
    async def get_index(self) -> Casebase[K, V]:
        """The current cases."""

    async def get_keys(self) -> Collection[K]:
        """The keys of the current cases."""
        return (await self.get_index()).keys()

    async def get_cases(self, keys: Collection[K], /) -> Casebase[K, V]:
        """The current cases of the keys, leaving out the keys that hold no case."""
        cases = await self.get_index()

        return {key: cases[key] for key in keys if key in cases}


def differs(old: object, new: object) -> bool:
    """Whether two cases differ, where cases that cannot be compared, such as arrays, differ unless they are one object.

    Examples:
        >>> differs("a", "a"), differs("a", "b")
        (False, True)
    """
    if old is new:
        return False

    try:
        return bool(old != new)
    except ValueError:
        return True


def compute_index_diff[K, V](
    existing: Casebase[K, V], data: Casebase[K, V]
) -> Patch[K, V]:
    """The patch that turns the existing cases into the data, which replaces a casebase by writing only what differs.

    Examples:
        >>> compute_index_diff({0: "a", 1: "b"}, {1: "b", 2: "c"})
        Patch(upsert={2: 'c'}, delete={0}, add=(), insert=mappingproxy({}), expected={0: 'a', 1: 'b'}, partial=False)
    """
    return Patch(
        upsert={
            key: value
            for key, value in data.items()
            if key not in existing or differs(existing[key], value)
        },
        delete=existing.keys() - data.keys(),
        expected=existing,
    )


def changed_keys[K](patch: Patch[K, Any]) -> set[K] | None:
    """The keys that a patch planned on part of the cases writes or deletes, which `check_expected` takes, None unless it is `partial`.

    Examples:
        >>> changed_keys(Patch(upsert={0: "a"}, delete=[1], add=["b"], expected={}, partial=True))
        {0, 1}
    """
    if not patch.partial:
        return None

    return {*patch.upsert, *patch.insert, *patch.delete}


def _same(case: object) -> object:
    return case


def footprint[K](patch: Patch[K, Any]) -> set[K] | None:
    """The keys of the stored cases that planning a patch reads, None for all of them.

    A storage that reads only these cases plans the same writes as one that reads every case.

    Examples:
        >>> footprint(Patch(upsert={0: "a"}, insert={1: "b"}, expected=None))
        {1}
        >>> footprint(Patch(upsert={0: "a"}, expected={2: "c"}, partial=True))
        {0, 2}
        >>> footprint(Patch(upsert={0: "a"}, expected={2: "c"})) is None
        True
    """
    if patch.expected is None:
        return set(patch.insert)

    changed = changed_keys(patch)

    return None if changed is None else {*patch.expected, *changed}


def check_expected[K, V](
    current: Casebase[K, V],
    expected: Casebase[K, V] | None,
    changed: Collection[K] | None = None,
    project: Callable[[V], object] = _same,
) -> None:
    """Raises `Conflict` unless a storage holds the cases a mutation was planned on.

    Args:
        current: The stored cases.
        expected: The cases that the mutation was planned on, None to skip the check.
        changed: The keys that the mutation writes or deletes if `expected` holds only the cases it read, see `changed_keys`,
            which then hold no case unless they are expected, and None if `expected` holds all cases.
        project: Maps a case to what is compared, such as the columns of a row for values that compare by identity.

    Examples:
        >>> check_expected({0: "a"}, {0: "a"})
        >>> check_expected({0: "a", 1: "b"}, {0: "a"}, changed=[0])
        >>> check_expected({0: "a"}, {0: "b"})
        Traceback (most recent call last):
        ...
        cbrkit.errors.Conflict: The cases changed since the mutation was planned
        >>> check_expected({0: "a", 1: "b"}, {0: "a"}, changed=[1])
        Traceback (most recent call last):
        ...
        cbrkit.errors.Conflict: The cases changed since the mutation was planned
    """
    if expected is None or current is expected:
        return

    keys = (
        current.keys() == expected.keys()
        if changed is None
        else expected.keys() <= current.keys()
        and not any(key in current for key in changed if key not in expected)
    )

    if not keys or any(
        differs(project(current[key]), project(case)) for key, case in expected.items()
    ):
        raise Conflict("The cases changed since the mutation was planned")


def check_absent[K](stored: Collection[K], keys: Iterable[K]) -> None:
    """Raises `Conflict` if a storage holds a case under a key that a mutation inserts.

    Examples:
        >>> check_absent({0: "a"}, [1])
        >>> check_absent({0: "a"}, [0])
        Traceback (most recent call last):
        ...
        cbrkit.errors.Conflict: 0 exists already
    """
    if existing := [key for key in keys if key in stored]:
        raise Conflict(f"{existing[0]!r} exists already")


def merge_patch[K, V](patch: Patch[K, V]) -> tuple[dict[K, V], set[K]]:
    """The cases that a patch writes under their keys and the keys that it deletes.

    Raises:
        cbrkit.errors.Refused: If a key is both upserted and inserted, or written and deleted.

    Examples:
        >>> merge_patch(Patch(upsert={0: "a"}, insert={1: "b"}, delete=[2], expected=None))
        ({0: 'a', 1: 'b'}, {2})
        >>> merge_patch(Patch(upsert={0: "a"}, delete=[0], expected=None))
        Traceback (most recent call last):
        ...
        cbrkit.errors.Refused: A patch must change a case once, but changes {0}
    """
    upserted = dict(patch.upsert)
    inserted = dict(patch.insert)
    deleted = set(patch.delete)

    if overlap := (upserted.keys() & inserted.keys()) | (
        (upserted.keys() | inserted.keys()) & deleted
    ):
        raise Refused(f"A patch must change a case once, but changes {overlap!r}")

    return upserted | inserted, deleted


def plan_patch[K, V](
    stored: Casebase[K, V],
    patch: Patch[K, V],
    new_keys: NewKeys[K],
    project: Callable[[V], object] = _same,
) -> Writes[K, V]:
    """What a patch does to the stored cases, the added ones under new keys.

    The stored cases may be only those of the `footprint` of the patch, whose `new_keys` then know the other keys.

    Raises:
        cbrkit.errors.Refused: If a key is both upserted and inserted, or written and deleted.
        cbrkit.errors.Conflict: If the stored cases are not the expected ones or hold a key to insert.

    Examples:
        >>> from functools import partial
        >>> from cbrkit.indexable import new_keys
        >>> plan_patch(
        ...     {0: "a"},
        ...     Patch(upsert={0: "b"}, add=["c"], expected={0: "a"}),
        ...     partial(new_keys, int),
        ... )
        Writes(written={0: 'b', 1: 'c'}, deleted=set(), keys=[1])
    """
    written, deleted = merge_patch(patch)
    check_expected(stored, patch.expected, changed_keys(patch), project)
    check_absent(stored, patch.insert)
    keys = new_keys(stored.keys() | written.keys(), len(patch.add)) if patch.add else []
    written.update(zip(keys, patch.add, strict=True))

    return Writes(written, deleted, keys)


async def retry_conflicts[T](attempt: Callable[[], Awaitable[T]]) -> T:
    """Runs an attempt again up to `RETRIES` times while it raises `Conflict`, such as a run planned on changed cases.

    Examples:
        >>> import asyncio
        >>> attempts = iter([Conflict("changed"), Conflict("changed"), "applied"])
        >>> async def attempt() -> str:
        ...     result = next(attempts)
        ...     if isinstance(result, Conflict):
        ...         raise result
        ...     return result
        >>> asyncio.run(retry_conflicts(attempt))
        'applied'
    """
    for retry in range(RETRIES):
        try:
            return await attempt()
        except Conflict:
            # jitter keeps runs that conflicted with each other from conflicting again together
            await anyio.sleep(random.uniform(0, BACKOFF * 2**retry))

    return await attempt()


class _Replaceable[K, V, **P](Protocol):
    """A storage whose `patch_index` takes the keyword arguments `P` of the storage besides the patch, such as the `conn` of a SQL storage."""

    async def get_index(self) -> Casebase[K, V]: ...

    async def patch_index(
        self, patch: Patch[K, V], /, *args: P.args, **kwargs: P.kwargs
    ) -> Sequence[K]: ...


async def put_index[K, V, **P](
    storage: _Replaceable[K, V, P],
    data: Casebase[K, V],
    /,
    *args: P.args,
    **kwargs: P.kwargs,
) -> None:
    """Replaces all cases of a storage with the data, writing only what differs and planning again if the storage changed in between.

    The other arguments go to `patch_index` of the storage, such as the `conn` of a SQL storage that joins the transaction of the host.

    Examples:
        >>> import asyncio
        >>> from cbrkit.indexable import InMemory
        >>> storage = InMemory({0: "a", 1: "b"}, key_type=int)
        >>> asyncio.run(put_index(storage, {1: "b", 2: "c"}))
        >>> dict(asyncio.run(storage.get_index()))
        {1: 'b', 2: 'c'}
    """

    async def attempt() -> None:
        await storage.patch_index(
            compute_index_diff(await storage.get_index(), data), *args, **kwargs
        )

    await retry_conflicts(attempt)
