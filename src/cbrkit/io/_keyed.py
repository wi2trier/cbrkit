"""Records keyed by a field or by position."""

from collections.abc import Iterable, Sequence
from typing import Any

from .._util import sorted_keys
from ..errors import Refused
from ..typing import Casebase
from ._plain import mapping

__all__ = ["check_positions", "keyed", "record", "records", "unique_keys"]


def unique_keys[K](values: Iterable[K]) -> dict[K, int]:
    """The position of each key value, which must be neither null nor repeated nor unhashable.

    Examples:
        >>> unique_keys(["a", "b"])
        {'a': 0, 'b': 1}
    """
    positions: dict[K, int] = {}

    for position, value in enumerate(values):
        if value is None:
            raise Refused("A record has no usable key")

        try:
            first = positions.setdefault(value, position)
        except TypeError as exc:
            raise Refused(f"A record has no usable key: {value!r}") from exc

        if first != position:
            raise Refused(f"Duplicate key: {value!r}")

    return positions


def keyed[T](rows: Iterable[T], key_column: str | None) -> dict[Any, T]:
    """Records keyed by the value of their `key_column` field, or by position if it is None.

    Examples:
        >>> keyed([{"id": "a"}, {"id": "b"}], "id")
        {'a': {'id': 'a'}, 'b': {'id': 'b'}}
    """
    if key_column is None:
        return dict(enumerate(rows))

    items: list[Any] = list(rows)

    try:
        values = [row[key_column] for row in items]
    except (LookupError, TypeError) as exc:
        raise Refused(f"A record has no usable key {key_column!r}") from exc

    return dict(zip(unique_keys(values), items, strict=True))


def record[K, V](
    casebase: Casebase[K, V], key: K, key_column: str | None
) -> V | dict[str, Any]:
    """The case of a key, with the key in the key field."""
    return (
        casebase[key]
        if key_column is None
        else {**mapping(casebase[key]), key_column: key}
    )


def check_positions[K](keys: Sequence[K]) -> None:
    """Refuses cases keyed by position whose keys in file order are not 0 to n-1, since reading the file renumbers them."""
    if keys != list(range(len(keys))):
        raise Refused(
            "Cases keyed by position need the keys 0 to n-1,"
            " so removing or merging them needs a key column"
        )


def records[K, V](
    casebase: Casebase[K, V], key_column: str | None
) -> list[V | dict[str, Any]]:
    """The cases in key order, with their keys in the key field."""
    keys = sorted_keys(casebase)

    if key_column is None:
        check_positions(keys)

    return [record(casebase, k, key_column) for k in keys]
