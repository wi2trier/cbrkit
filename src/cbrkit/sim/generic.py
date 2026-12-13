import operator
from collections.abc import Hashable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Annotated, Any, override

import numpy as np
from pydantic import WithJsonSchema

from .._util import fold
from ..schema import Derived, Unit, derive, serializable
from ..typing import ColumnSimFunc, JsonEntry, NumpyArray

__all__ = [
    "MAX_OBSERVED",
    "Equality",
    "Static",
    "Table",
    "TableKey",
    "TypeEquality",
]

type Lookup = dict[tuple[Hashable, Hashable], float]
type TableKey = Annotated[
    Hashable, WithJsonSchema({"type": ["string", "number", "boolean", "null"]})
]

MAX_OBSERVED = 50
"""Most distinct texts of an attribute compared for equality that `Equality.observe` lists."""


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class Table(ColumnSimFunc[Hashable]):
    """Lookup table of value pairs, equal values have a similarity of 1.0 unless listed.

    Args:
        entries: Pairs of values with their similarity.
        default: Similarity of pairs that are not listed, such pairs raise a `KeyError` if None.
        symmetric: Whether an entry also applies to the reversed pair.
        case_sensitive: Whether strings are compared case-sensitively.

    Examples:
        >>> sim = Table(entries=[("a", "b", 0.5), ("b", "c", 0.7)], default=0.0)
        >>> sim("b", "a"), sim("a", "c"), sim("c", "c")
        (0.5, 0.0, 1.0)
        >>> Table(entries=[("Red", "Orange", 0.5)], case_sensitive=False)("red", "orange")
        0.5
    """

    entries: Sequence[tuple[TableKey, TableKey, Unit]]
    default: Unit | None = None
    symmetric: bool = True
    case_sensitive: bool = True
    _lookup: Derived[Lookup] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        derive(self, _lookup=self._table())

    def _table(self) -> Lookup:
        lookup: Lookup = {}

        for case, query, value in self.entries:
            pair = (fold(case, self.case_sensitive), fold(query, self.case_sensitive))
            lookup[pair] = value

            if self.symmetric:
                lookup[pair[1], pair[0]] = value

        return lookup

    @override
    def __call__(self, case: Hashable, query: Hashable) -> float:
        pair = (fold(case, self.case_sensitive), fold(query, self.case_sensitive))

        if pair in self._lookup:
            return self._lookup[pair]

        if pair[0] == pair[1]:
            return 1.0

        if self.default is None:
            raise KeyError(f"Pair {pair} not in the table")

        return self.default

    @override
    def columns(
        self, cases: Sequence[Hashable], queries: Sequence[Hashable]
    ) -> NumpyArray:
        return np.fromiter(map(self, cases, queries), np.float64, len(cases))


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class Equality(ColumnSimFunc[Any]):
    """Equality similarity function. Returns 1.0 if the two values are equal, 0.0 otherwise.

    Args:
        case_sensitive: If False, strings are compared case-insensitively.
        normalize_whitespace: If True, leading, trailing and repeated whitespace of strings is ignored.

    Examples:
        >>> sim = Equality()
        >>> sim("b", "a")
        0.0
        >>> sim("a", "a")
        1.0
        >>> Equality(case_sensitive=False, normalize_whitespace=True)(" New  York", "new york")
        1.0
    """

    case_sensitive: bool = True
    normalize_whitespace: bool = False

    def _normalize(self, value: Any) -> Any:
        if isinstance(value, str) and self.normalize_whitespace:
            value = " ".join(value.split())

        return fold(value, self.case_sensitive)

    @override
    def __call__(self, case: Any, query: Any) -> float:
        return 1.0 if self._normalize(case) == self._normalize(query) else 0.0

    def observe(self, values: Iterable[Any], /) -> dict[str, JsonEntry] | None:
        """The distinct observed texts as an enum, none if there are other values or more than `MAX_OBSERVED` of them."""
        distinct: set[str] = set()

        for value in values:
            if value is None:
                continue

            if not isinstance(value, str):
                return None

            if value not in distinct and len(distinct) == MAX_OBSERVED:
                return None

            distinct.add(value)

        return {"type": "string", "enum": sorted(distinct)} if distinct else None

    @override
    def columns(self, cases: Sequence[Any], queries: Sequence[Any]) -> NumpyArray:
        if not self.case_sensitive or self.normalize_whitespace:
            cases = [self._normalize(value) for value in cases]
            queries = [self._normalize(value) for value in queries]

        equal = map(operator.eq, cases, queries)

        return np.fromiter(equal, np.bool_, len(cases)).astype(np.float64)


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class TypeEquality(ColumnSimFunc[Any]):
    """Type equality similarity function. Returns 1.0 if the two values have the same type, 0.0 otherwise.

    Examples:
        >>> sim = TypeEquality()
        >>> sim("b", "a")
        1.0
        >>> sim("a", 1)
        0.0
    """

    @override
    def __call__(self, case: Any, query: Any) -> float:
        return 1.0 if type(case) is type(query) else 0.0

    @override
    def columns(self, cases: Sequence[Any], queries: Sequence[Any]) -> NumpyArray:
        same = (
            type(case) is type(query)
            for case, query in zip(cases, queries, strict=True)
        )

        return np.fromiter(same, np.bool_, len(cases)).astype(np.float64)


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class Static(ColumnSimFunc[Any]):
    """Static similarity function. Returns a constant value for all pairs.

    Args:
        value: The constant similarity.

    Examples:
        >>> sim = Static(value=0.5)
        >>> sim("b", "a")
        0.5
        >>> sim("a", "a")
        0.5
    """

    value: Unit

    @override
    def __call__(self, case: Any, query: Any) -> float:
        return self.value

    @override
    def columns(self, cases: Sequence[Any], queries: Sequence[Any]) -> NumpyArray:
        return np.full(len(cases), self.value, np.float64)
