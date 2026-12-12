"""Similarity functions that wrap others.

`Combine` and `AttributeTable` are measures that serialize by their kind.
`Transpose` and `Cache` need code, a conversion function or a runtime store,
so they are built in Python only.
"""

from collections import defaultdict
from collections.abc import Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field
from typing import Any, override

from .._util import identity
from ..helpers import BatchFunc, batchify, frozendict, get_attribute
from ..model import AttributeValueSim
from ..schema import PythonOnly, serializable
from ..typing import (
    AttributeGetter,
    ConversionFunc,
    Explainable,
    Explanation,
    Float,
    SimFunc,
    SimSeq,
)
from ._explain import explain, explain_attributes
from ._nested import NestedMeasure
from .aggregator import Aggregation, Aggregator

__all__ = [
    "AttributeTable",
    "Cache",
    "Combine",
    "Transpose",
]


@dataclass(slots=True, frozen=True, kw_only=True)
class Transpose[V1, V2, S: Float](BatchFunc[V1, S], Explainable[V1]):
    """Transforms a similarity function from one type to another.

    Args:
        measure: The similarity function to be used on the converted values.
        conversion: A function that converts the input values from one type to another.

    Examples:
        >>> from cbrkit.sim.generic import Equality
        >>> sim = Transpose(
        ...     measure=Equality(),
        ...     conversion=lambda x: x.lower(),
        ... )
        >>> sim.batch([("A", "a"), ("b", "B")])
        [1.0, 1.0]
    """

    measure: NestedMeasure[V2, S]
    conversion: ConversionFunc[V1, V2]

    @override
    def batch(self, pairs: Sequence[tuple[V1, V1]], /) -> Sequence[S]:
        return batchify(self.measure)(
            [(self.conversion(x), self.conversion(y)) for x, y in pairs]
        )

    @override
    def explain(self, case: V1, query: V1, similarity: Float) -> Explanation:
        return explain(
            self.conversion(case), self.conversion(query), similarity, self.measure
        )


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class Combine[V, S: Float](BatchFunc[V, AttributeValueSim[S]], Explainable[V]):
    """Combines several measures of the same values into one, keeping their similarities by name.

    Args:
        measures: The measures by name.
        aggregator: Aggregates the similarities of the measures by their names,
            any `cbrkit.typing.AggregatorFunc` in Python and an `Aggregator` when serialized.

    Examples:
        >>> from cbrkit.sim.generic import Equality, Static
        >>> sim = Combine(measures={"equal": Equality(), "half": Static(value=0.5)})
        >>> [float(value) for value in sim.batch([("a", "a"), ("a", "b")])]
        [0.75, 0.25]
    """

    measures: Mapping[str, NestedMeasure[V, S]]
    aggregator: Aggregation = field(default_factory=Aggregator)

    @override
    def batch(self, pairs: Sequence[tuple[V, V]], /) -> SimSeq[AttributeValueSim[S]]:
        named = {name: batchify(func)(pairs) for name, func in self.measures.items()}
        rows = (
            {name: sims[idx] for name, sims in named.items()}
            for idx in range(len(pairs))
        )

        return [
            AttributeValueSim(
                value=float(self.aggregator(row)), similarities=frozendict(row)
            )
            for row in rows
        ]

    @override
    def explain(self, case: V, query: V, similarity: Float) -> Explanation:
        # the measures compare the whole values
        return explain_attributes(
            similarity, self.aggregator, self.measures, lambda _: (case, query)
        )


@dataclass(slots=True, frozen=True, kw_only=True)
class Cache[V, U, S: Float](BatchFunc[V, S], Explainable[V]):
    """Keeps the similarities of pairs in an explicit store to avoid computing them again.

    Args:
        measure: The similarity function to cache.
        store: The similarities by pair of cache keys, which the caller owns and may share or persist.
        conversion: Optional function to convert values to cache keys.

    Examples:
        >>> from cbrkit.sim.generic import Equality
        >>> store = {}
        >>> sim = Cache(measure=Equality(), store=store)
        >>> sim.batch([("a", "a"), ("b", "b")])
        [1.0, 1.0]
        >>> sim("a", "a")
        1.0
        >>> len(store)
        2
    """

    measure: NestedMeasure[V, S]
    store: MutableMapping[tuple[U, U], S] = field(repr=False)
    conversion: ConversionFunc[V, U] | None = None

    @override
    def batch(self, pairs: Sequence[tuple[V, V]], /) -> SimSeq[S]:
        convert = self.conversion or identity
        keys = [(convert(x), convert(y)) for x, y in pairs]
        # the first index of every distinct pair that is not stored yet
        uncached: dict[tuple[U, U], int] = {}
        results: dict[tuple[U, U], S] = {}

        for idx, key in enumerate(keys):
            if key in results or key in uncached:
                continue

            if key in self.store:
                results[key] = self.store[key]
            else:
                uncached[key] = idx

        computed = batchify(self.measure)([pairs[idx] for idx in uncached.values()])
        fresh = dict(zip(uncached, computed, strict=True))
        results |= fresh
        self.store.update(fresh)

        return [results[key] for key in keys]

    @override
    def explain(self, case: V, query: V, similarity: Float) -> Explanation:
        return explain(case, query, similarity, self.measure)


_OTHER = object()


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class AttributeTable[S: Float](BatchFunc[Any, S], Explainable[Any]):
    """Similarity measure chosen by a shared value of an attribute, such as the type of a node, or by a shared type.

    Pairs whose keys differ or are not listed get the `fallback` measure.
    Differing keys of a pair never select a measure, so `fallback` also compares values of different types.

    Args:
        attribute: Name of the attribute whose value is the key, the name of the type of the value if None.
        entries: Measures by key.
        fallback: Measure of the other pairs, which raise a `KeyError` if None.
        value_getter: Reads the attribute of a value, a missing attribute counts as None.

    Examples:
        >>> from cbrkit.sim.generic import Equality, Static
        >>> sim = AttributeTable(attribute="type", entries={"a": Equality()}, fallback=Static(value=0.0))
        >>> sim.batch([({"type": "a", "v": 1}, {"type": "a", "v": 1}), ({"type": "b"}, {"type": "b"})])
        [1.0, 0.0]

        Without an attribute, the measure is chosen by the name of the type of the values:

        >>> from cbrkit.sim.numbers import Linear
        >>> by_type = AttributeTable(entries={"str": Equality(), "int": Linear(max_distance=10)})
        >>> by_type.batch([("a", "a"), (1, 6)])
        [1.0, 0.5]
    """

    entries: Mapping[str, NestedMeasure[Any, S]]
    attribute: str | None = None
    fallback: NestedMeasure[Any, S] | None = None
    value_getter: PythonOnly[AttributeGetter | None] = None

    def _key(self, value: Any) -> Any:
        if self.attribute is None:
            return type(value).__name__

        return get_attribute(value, self.attribute, self.value_getter)

    def _group(self, case: Any, query: Any) -> Any:
        """The key of the measure of a pair, `_OTHER` for the fallback."""
        key = self._key(query)

        return key if key in self.entries and self._key(case) == key else _OTHER

    def _measure(self, group: Any) -> SimFunc[Any, S] | None:
        return self.fallback if group is _OTHER else self.entries[group]

    @override
    def batch(self, pairs: Sequence[tuple[Any, Any]], /) -> SimSeq[S]:
        groups: defaultdict[Any, list[int]] = defaultdict(list)

        for idx, (case, query) in enumerate(pairs):
            groups[self._group(case, query)].append(idx)

        results: dict[int, S] = {}

        for group, idxs in groups.items():
            measure = self._measure(group)

            if measure is None:
                raise KeyError(f"No measure for the pairs at {idxs}")

            sims = batchify(measure)([pairs[idx] for idx in idxs])
            results.update(zip(idxs, sims, strict=True))

        return [results[idx] for idx in range(len(pairs))]

    @override
    def explain(self, case: Any, query: Any, similarity: Float) -> Explanation:
        return explain(case, query, similarity, self._measure(self._group(case, query)))
