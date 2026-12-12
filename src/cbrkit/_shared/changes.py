"""JSON values and the changes of a store with their reasons, depending on the standard library only."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

__all__ = ["Add", "Change", "Edit", "JsonEntry", "Remove", "Rule", "Update"]

type JsonEntry = (
    Mapping[str, JsonEntry] | Sequence[JsonEntry] | str | int | float | bool | None
)
"""A JSON value: an object, an array, a string, a number, a boolean, or null."""

type Rule = Literal["solution", "duplicate", "redundancy", "competence", "consistency"]
"""The policy of case-based reasoning behind a change: storing a solution, merging duplicates, removing redundant duplicates,
removing cases the competence does not need, or removing cases inconsistent with the cases that solve them."""


@dataclass(slots=True, frozen=True, kw_only=True)
class Change[K]:
    """A change of a store with its reason, see `Add`, `Update`, and `Remove`.

    Args:
        reason: Why the change is made, for people.
        rule: The policy of case-based reasoning behind the change, None for a write of an application, whose reason says why.
        score: The similarity that triggered the change, such as that of a duplicate.
        related: Keys of the entries that the change refers to, such as the duplicate of a solution.
    """

    reason: str
    rule: Rule | None = None
    score: float | None = None
    related: tuple[K, ...] = ()


@dataclass(slots=True, frozen=True, kw_only=True)
class Add[K, V](Change[K]):
    """Adds an entry, under its key if it has one and otherwise under a key that the store allocates.

    Args:
        key: Key of the new entry, allocated by the store if None.
        value: The new entry.
    """

    value: V
    key: K | None = None
    op: Literal["add"] = "add"


@dataclass(slots=True, frozen=True, kw_only=True)
class Update[K, V](Change[K]):
    """Replaces an entry.

    Args:
        key: Key of the replaced entry.
        value: The new value of the entry.
    """

    key: K
    value: V
    op: Literal["update"] = "update"


@dataclass(slots=True, frozen=True, kw_only=True)
class Remove[K](Change[K]):
    """Removes an entry.

    Args:
        key: Key of the removed entry.
    """

    key: K
    op: Literal["remove"] = "remove"


type Edit[K, V] = Add[K, V] | Update[K, V] | Remove[K]
"""One change of a store, an addition, an update, or a removal."""
