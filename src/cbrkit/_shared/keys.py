"""The types that identify cases and the allocation of the keys of new cases, depending on the standard library only."""

from collections.abc import Collection
from typing import cast
from uuid import UUID, uuid7

__all__ = ["new_keys"]


def new_keys[K](key_type: type[K], taken: Collection[K], count: int, /) -> list[K]:
    """The keys of new cases, distinct from the keys taken so far.

    Integers continue after the largest key taken, an empty storage starts at 0,
    and strings and UUIDs are new UUIDv7 values.

    Raises:
        TypeError: If the key type is none of `int`, `str`, and `UUID`.

    Examples:
        >>> new_keys(int, [0, 4, 2], 2), new_keys(int, [], 1)
        ([5, 6], [0])
        >>> [len(key) for key in new_keys(str, ["a"], 1)]
        [36]
        >>> [type(key).__name__ for key in new_keys(UUID, [], 2)]
        ['UUID', 'UUID']
    """
    keys: list[int] | list[str] | list[UUID]

    if key_type is int:
        start = max((key for key in taken if isinstance(key, int)), default=-1) + 1
        keys = list(range(start, start + count))
    elif key_type is UUID:
        keys = [uuid7() for _ in range(count)]
    elif key_type is str:
        keys = [str(uuid7()) for _ in range(count)]
    else:
        raise TypeError(
            f"Keys of type {key_type!r} cannot be allocated, use int, str, or UUID"
        )

    # the key type selects the branch, which type checkers cannot relate to `K`
    return cast(list[K], keys)
