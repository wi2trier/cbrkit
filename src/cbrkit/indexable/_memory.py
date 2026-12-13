"""Cases kept in memory."""

from collections.abc import Sequence
from dataclasses import InitVar, dataclass, field
from functools import partial
from threading import Lock

from .._patch import SnapshotIndex, plan_patch
from .._shared.keys import new_keys
from ..helpers import frozendict
from ..typing import Casebase, Patch

__all__ = ["InMemory"]


@dataclass(slots=True, eq=False)
class InMemory[K, V](SnapshotIndex[K, V]):
    """Cases kept in memory, the simplest storage.

    It is its own state, so it is no frozen value to `dataclasses.replace`.
    Every mutation replaces the immutable snapshot that `get_index` returns,
    so readers never see a partial mutation and need no lock.
    The cases themselves are held by reference and never copied, so they must not be mutated in place.
    A mutation never awaits, so it is atomic on the event loop,
    and its lock guards it against writers on other threads.

    Args:
        casebase: The initial cases, a `cbrkit.helpers.frozendict` is held as it is without a copy.
        key_type: The type of the keys, `int`, `str`, or `UUID`, which decides the keys of added cases.

    Examples:
        >>> import asyncio
        >>> from cbrkit.typing import Patch
        >>> storage = InMemory({0: "a"}, key_type=int)
        >>> snapshot = asyncio.run(storage.get_index())
        >>> asyncio.run(storage.patch_index(Patch(upsert={1: "b"}, delete=[0], expected=None)))
        []
        >>> dict(snapshot), dict(asyncio.run(storage.get_index()))
        ({0: 'a'}, {1: 'b'})
        >>> asyncio.run(storage.patch_index(Patch(add=["c", "d"], insert={5: "e"}, expected=None)))
        [6, 7]
        >>> asyncio.run(storage.patch_index(Patch(insert={5: "f"}, expected=None)))
        Traceback (most recent call last):
        ...
        cbrkit.errors.Conflict: 5 exists already
    """

    casebase: InitVar[Casebase[K, V] | None] = None
    key_type: type[K] = field(kw_only=True)
    _cases: frozendict[K, V] = field(init=False, repr=False)
    _lock: Lock = field(default_factory=Lock, init=False, repr=False)

    def __post_init__(self, casebase: Casebase[K, V] | None) -> None:
        self._cases = (
            casebase if isinstance(casebase, frozendict) else frozendict(casebase or {})
        )

    async def get_index(self) -> Casebase[K, V]:
        """The current cases."""
        return self._cases

    async def patch_index(self, patch: Patch[K, V], /) -> Sequence[K]:
        """Insert, replace, delete, and add cases as one mutation."""
        if patch.empty and patch.expected is None:
            return []

        with self._lock:
            current = self._cases
            writes = plan_patch(current, patch, partial(new_keys, self.key_type))

            if not patch.empty:
                self._cases = writes.apply(current)

        return writes.keys
