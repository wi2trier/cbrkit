from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache
from typing import Any, Protocol

import numpy as np

from ...helpers import batchify, get_attribute
from ...schema import Family, PythonOnly, serializable
from ...typing import AttributeGetter, Float
from .._nested import NestedMeasure
from ..aggregator import Aggregation, Aggregator, aggregate_columns

__all__ = [
    "EDGE_MEASURES",
    "GRAPH_MATCHERS",
    "AnyElement",
    "EdgeSimFunc",
    "ElementMatcher",
    "SameAttribute",
    "SameBpmnFamily",
    "SemanticEdge",
]


class ElementMatcher[T](Protocol):
    """Determines whether two graph elements can be legally mapped."""

    def __call__(self, case: T, query: T, /) -> bool: ...


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class AnyElement(ElementMatcher[Any]):
    """Allows to map any pair of elements."""

    def __call__(self, case: Any, query: Any, /) -> bool:
        return True


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class SameAttribute(ElementMatcher[Any]):
    """Allows to map two elements only if their values of an attribute are equal, such as their types.

    Args:
        attribute: Name of the attribute.
        value_getter: Reads the attribute of a value, a missing attribute counts as None.
    """

    attribute: str
    value_getter: PythonOnly[AttributeGetter | None] = None

    def __call__(self, case: Any, query: Any, /) -> bool:
        return get_attribute(case, self.attribute, self.value_getter) == get_attribute(
            query, self.attribute, self.value_getter
        )


@cache
def _bpmn_family(tag: str | None) -> str:
    """The family of a BPMN element type, `TEvent`, `TActivity`, `TGateway`, or its own class."""
    from ...model.graph import bpmn, bpmn_class

    cls = bpmn_class(tag)

    return next(
        (
            family.__name__
            for family in (bpmn.TEvent, bpmn.TActivity, bpmn.TGateway)
            if issubclass(cls, family)
        ),
        cls.__name__,
    )


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class SameBpmnFamily(ElementMatcher[Mapping[str, Any]]):
    """Allows to map two BPMN elements only if both are events, both activities, or both gateways.

    Other elements, such as data references and participants, map to those of their type.
    This keeps the search for a mapping small and rules out mapping a task onto a gateway.
    The values are those of `cbrkit.model.graph.from_bpmn` and need the `bpmn` extra.

    Args:
        attribute: Name of the attribute that holds the BPMN type.

    Examples:
        >>> matcher = SameBpmnFamily()
        >>> matcher({"type": "userTask"}, {"type": "serviceTask"}), matcher({"type": "task"}, {"type": "endEvent"})
        (True, False)
    """

    attribute: str = "type"

    def __call__(self, case: Mapping[str, Any], query: Mapping[str, Any], /) -> bool:
        return _bpmn_family(case.get(self.attribute)) == _bpmn_family(
            query.get(self.attribute)
        )


class EdgeSimFunc[E](Protocol):
    """Similarities of edge pairs given the similarities of their endpoints.

    Every item of the batch is a case edge value, a query edge value,
    and the similarities of their `source` and `target` nodes.
    """

    def __call__(
        self, batches: Sequence[tuple[E, E, float, float]], /
    ) -> Sequence[float]: ...


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class SemanticEdge[E](EdgeSimFunc[E]):
    """Similarity of two edges, the aggregated similarity of their endpoints scaled by that of the edge values.

    Args:
        value_measure: Similarity of the edge values, 1 for every edge if None.
        aggregator: Aggregates the similarities of the `source` and `target` nodes by these keys.

    Examples:
        >>> from cbrkit.sim import Aggregator
        >>> SemanticEdge()([(None, None, 1.0, 0.5)])
        [0.75]
        >>> SemanticEdge(aggregator=Aggregator(weights={"source": 3}))([(None, None, 1.0, 0.5)])
        [0.875]
    """

    value_measure: NestedMeasure[E, Float] | None = None
    aggregator: Aggregation = field(default_factory=Aggregator)

    def __call__(self, batches: Sequence[tuple[E, E, float, float]], /) -> list[float]:
        endpoints = np.array(
            [(source, target) for _, _, source, target in batches], dtype=np.float64
        ).reshape(-1, 2)
        sims = aggregate_columns(
            self.aggregator,
            ("source", "target"),
            endpoints,
            np.ones(endpoints.shape, dtype=np.bool_),
        )

        if self.value_measure is not None:
            sims *= np.array(
                [
                    float(sim)
                    for sim in batchify(self.value_measure)(
                        [(x, y) for x, y, _, _ in batches]
                    )
                ],
                dtype=np.float64,
            )

        return sims.tolist()


GRAPH_MATCHERS = Family(
    "element matcher",
    (AnyElement, SameAttribute, SameBpmnFamily),
)

EDGE_MEASURES = Family(
    "edge measure",
    (SemanticEdge,),
)
