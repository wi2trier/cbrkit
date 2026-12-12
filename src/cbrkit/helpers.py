"""Helpers to build functions for cbrkit, such as batch functions and immutable mappings.

Similarity and adaptation functions take the case first and the query second, `f(case, query)`,
and may also compute many pairs at once with `f.batch([(case1, query1), (case2, query2), ...])`,
see `cbrkit.typing.BatchPairFunc`.
Classes that are natively batched derive from `BatchFunc` and implement `batch`,
and `batchify` calls the fastest bulk variant that a function has, its `batch`, its `columns`, or a loop.
`frozendict` is an immutable and hashable mapping that guards a casebase against accidental changes.
The async plumbing for functions with effects lives in `cbrkit.aio`.
"""

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from contextlib import suppress
from copy import copy
from dataclasses import is_dataclass, replace
from functools import partial
from typing import Any, cast, overload, override

from pydantic import BaseModel

from ._shared.frozendict import frozendict
from .typing import AttributeGetter, BatchPairFunc, ColumnSimFunc, PairFunc

__all__ = [
    "BatchFunc",
    "batchify",
    "dist2sim",
    "format_number",
    "frozendict",
    "get_attribute",
    "replace_attributes",
]


def format_number(value: float) -> str:
    """A number for text, rounded to two decimals, without exponent or trailing zeros.

    Examples:
        >>> format_number(1167561.3), format_number(18.0), format_number(0.125)
        ('1167561.3', '18', '0.12')
    """
    return f"{value:.2f}".rstrip("0").rstrip(".")


def dist2sim(distance: float) -> float:
    """Convert a distance to a similarity.

    Args:
        distance: The distance to convert

    Examples:
        >>> dist2sim(1.0)
        0.5
    """
    return 1 / (1 + distance)


class BatchFunc[V, R](BatchPairFunc[V, R], ABC):
    """Base of natively batched pair functions, such as an embedding or a language model measure.

    Implement `batch` and get the call of a single pair from it.
    """

    __slots__ = ()

    @override
    @abstractmethod
    def batch(self, pairs: Sequence[tuple[V, V]], /) -> Sequence[R]:
        """Computes the result of every (case, query) pair, in their order."""

    @override
    def __call__(self, case: V, query: V, /) -> R:
        return self.batch([(case, query)])[0]


def _pairwise[V, R](func: PairFunc[V, R], pairs: Sequence[tuple[V, V]], /) -> list[R]:
    return [func(case, query) for case, query in pairs]


def _columns[V](func: ColumnSimFunc[V], pairs: Sequence[tuple[V, V]], /) -> list[float]:
    cases = [case for case, _ in pairs]
    queries = [query for _, query in pairs]

    return func.columns(cases, queries).tolist()


@overload
def batchify[V](
    func: ColumnSimFunc[V],
) -> Callable[[Sequence[tuple[V, V]]], Sequence[float]]: ...
@overload
def batchify[V, R](
    func: PairFunc[V, R],
) -> Callable[[Sequence[tuple[V, V]]], Sequence[R]]: ...
def batchify[V, R](
    func: PairFunc[V, R] | ColumnSimFunc[V],
) -> Callable[[Sequence[tuple[V, V]]], Sequence[R | float]]:
    """The function of many pairs that computes the fastest for a pair function.

    A function with a `batch` method, see `cbrkit.typing.BatchPairFunc`, uses it,
    a `cbrkit.typing.ColumnSimFunc` scores the pairs as two columns, and any other function is called per pair.

    Examples:
        >>> batchify(lambda case, query: case == query)([(1, 1), (1, 2)])
        [True, False]
        >>> from cbrkit.sim.numbers import Linear
        >>> batchify(Linear(max_distance=10))([(1, 6), (2, 2)])
        [0.5, 1.0]
    """
    if isinstance(func, BatchPairFunc):
        return func.batch

    if isinstance(func, ColumnSimFunc):
        return partial(_columns, func)

    return partial(_pairwise, func)


def get_attribute(
    obj: Any, name: str, getter: AttributeGetter | None = None
) -> Any | None:
    """The value of an attribute, None if it is missing.

    Args:
        obj: The value whose attribute is read, such as a case.
        name: The name of the attribute.
        getter: Reads the attribute, a `LookupError` means it is missing,
            item access, then attribute access unless the object is a mapping, if None.

    Examples:
        >>> get_attribute({"price": 10}, "price"), get_attribute({"price": 10}, "keys"), get_attribute(None, "price")
        (10, None, None)
        >>> import sqlite3
        >>> db = sqlite3.connect(":memory:")
        >>> db.row_factory = sqlite3.Row
        >>> row = db.execute("SELECT 10 AS price").fetchone()
        >>> db.close()
        >>> get_attribute(row, "price"), get_attribute(row, "year")
        (10, None)
        >>> from types import SimpleNamespace
        >>> get_attribute(SimpleNamespace(price=10), "price")
        10
    """
    if getter is not None:
        try:
            return getter(obj, name)
        except LookupError:
            return None

    with suppress(LookupError, TypeError):
        return obj[name]

    return None if isinstance(obj, Mapping) else getattr(obj, name, None)


def replace_attributes[V](obj: V, updates: Mapping[str, Any]) -> V:
    """Return a copy of an object with the given attributes replaced.

    Dispatches on the case representation so that immutable cases are supported
    as well: pydantic models, dataclasses (including frozen ones), and mappings
    (including `frozendict`).

    Raises:
        TypeError: If the object is none of these.

    Examples:
        >>> replace_attributes({"price": 10, "year": 2000}, {"price": 20})
        {'price': 20, 'year': 2000}
        >>> from dataclasses import dataclass
        >>> @dataclass(slots=True, frozen=True)
        ... class Car:
        ...     price: int
        >>> replace_attributes(Car(10), {"price": 20})
        Car(price=20)
    """
    if isinstance(obj, BaseModel):
        return obj.model_copy(update=dict(updates))

    if is_dataclass(obj) and not isinstance(obj, type):
        return replace(obj, **updates)

    if isinstance(obj, MutableMapping):
        adapted = copy(obj)
        adapted.update(updates)

        return adapted

    if isinstance(obj, Mapping):
        mapping_type = cast(Callable[[Mapping[str, Any]], V], type(obj))

        return mapping_type({**obj, **updates})

    raise TypeError(f"Cannot replace the attributes of {type(obj).__name__}")
