"""Similarity of BPMN graphs, which compares processes by their structure and their meaning.

The graphs are those of `cbrkit.model.graph.from_bpmn` and need the `bpmn` extra.
Nodes are compared by the element type in the BPMN hierarchy (so gateway kinds and event classes
are close to their siblings), the name, the kinds of event definitions (`event`),
the `agent` of a task, and the direction of a gateway.
Flows are compared by their name and condition.
`SameBpmnFamily` maps events only to events, activities to activities, and gateways to gateways,
and `QAP` maps the processes exactly, so a flow only matches a flow of the same direction between mapped nodes,
while a query that forms larger pairs with a case is mapped with `LAP` against every case, which bounds the cost, see `MAX_PAIRS`.
`measure` combines them, and `cbrkit.spec.infer` uses the same pieces for BPMN case bases.
"""

from collections.abc import Mapping
from functools import cache
from typing import Any, NamedTuple

from ...model.graph import BpmnHierarchy, BpmnValue, bpmn, bpmn_hierarchy
from ...typing import Float, PairFunc
from ..aggregator import Aggregator
from ..attribute_value import AttributeValue
from ..collections.jaccard import Jaccard
from ..generic import Equality
from ..strings import Levenshtein
from ..taxonomy import SerializedTaxonomyNode, Taxonomy
from ._matchers import SameAttribute, SameBpmnFamily, SemanticEdge
from .qap import QAP

__all__ = [
    "EDGE_ATTRIBUTES",
    "MAX_EXPANSIONS",
    "MAX_PAIRS",
    "NODE_ATTRIBUTES",
    "BpmnAttribute",
    "bpmn_taxonomy",
    "graph",
    "measure",
]

MAX_EXPANSIONS = 1000
"""Branch and bound nodes after which `graph` stops, then it returns the better of the best mapping so far and that of `LAP`."""
MAX_PAIRS = 250
"""Node and edge pairs beyond which `graph` maps a query with `LAP`, about two processes of a dozen activities each.

Measured on random processes, the solver takes a median of 20 ms up to it and of 60 to 150 ms beyond it,
and single pairs take seconds, since the cost lies in the relaxation at the root that `MAX_EXPANSIONS` does not bound.
"""


class BpmnAttribute(NamedTuple):
    """The measure of a BPMN attribute with its weight and the reason for them."""

    measure: PairFunc[Any, Float]
    weight: float
    reason: str


NODE_ATTRIBUTES: Mapping[str, BpmnAttribute] = {
    "event": BpmnAttribute(Jaccard(), 2.0, "overlap of the event definition kinds"),
    "agent": BpmnAttribute(
        Equality(case_sensitive=False, normalize_whitespace=True),
        2.0,
        "same agent of a task",
    ),
    "gatewayDirection": BpmnAttribute(Equality(), 1.0, "same split or join"),
}
"""The node attributes that carry the process semantics, by name."""
EDGE_ATTRIBUTES: Mapping[str, BpmnAttribute] = {
    "condition": BpmnAttribute(
        Levenshtein(case_sensitive=False), 2.0, "similar condition of a flow"
    ),
}
"""The flow attributes that carry the process semantics, by name."""


@cache
def bpmn_taxonomy() -> SerializedTaxonomyNode:
    """The hierarchy of the BPMN element types of the nodes of `cbrkit.model.graph.from_bpmn`, derived from the BPMN schemas."""

    def taxonomy(hierarchy: BpmnHierarchy) -> SerializedTaxonomyNode:
        name, children = hierarchy

        return SerializedTaxonomyNode(
            name=name,
            children=[taxonomy(child) if child[1] else child[0] for child in children],
        )

    return taxonomy(bpmn_hierarchy())


def _attributes(
    measures: Mapping[str, PairFunc[Any, Float]],
    attributes: Mapping[str, BpmnAttribute],
) -> AttributeValue[BpmnValue, Float]:
    chosen = {**measures, **{key: value.measure for key, value in attributes.items()}}
    weights = dict.fromkeys(measures, 1.0) | {
        key: value.weight for key, value in attributes.items()
    }

    return AttributeValue(
        attributes=chosen,
        aggregator=Aggregator(weights=weights),
        default=0.0,
        skip_missing_query=True,
    )


def graph(
    node_measure: PairFunc[BpmnValue, Float],
    edge_measure: PairFunc[BpmnValue, Float] | None = None,
    *,
    max_pairs: int | None = MAX_PAIRS,
    max_expansions: int | None = MAX_EXPANSIONS,
) -> QAP[str, BpmnValue, BpmnValue, bpmn.Definitions]:
    """The mapping of two BPMN graphs, given the similarity of their nodes and flows.

    Args:
        node_measure: Similarity of the values of two nodes.
        edge_measure: Similarity of the values of two flows, 1 for every flow if None.
        max_pairs: See `QAP`, unbounded if None.
        max_expansions: See `QAP`, unbounded if None.
    """
    return QAP(
        node_measure=node_measure,
        edge_measure=SemanticEdge(value_measure=edge_measure),
        node_matcher=SameBpmnFamily(),
        edge_matcher=SameAttribute(attribute="type"),
        max_pairs=max_pairs,
        max_expansions=max_expansions,
    )


def measure(
    *,
    name: PairFunc[str, Float] | None = None,
    max_pairs: int | None = MAX_PAIRS,
    max_expansions: int | None = MAX_EXPANSIONS,
) -> QAP[str, BpmnValue, BpmnValue, bpmn.Definitions]:
    """Similarity of two BPMN graphs by their element types, names, event kinds, agents, gateway directions, and conditions.

    Args:
        name: Similarity of the names of nodes and flows, case-insensitive Levenshtein if None.
        max_pairs: See `graph`.
        max_expansions: See `graph`.

    Examples:
        >>> from cbrkit.model.graph import from_bpmn, parse_bpmn
        >>> process = lambda event: from_bpmn(parse_bpmn(f'''
        ...     <definitions xmlns="http://www.omg.org/spec/BPMN/20100524/MODEL">
        ...       <process id="p">
        ...         <startEvent id="s">{event}</startEvent>
        ...         <task id="t" name="Check" agent="checker"/>
        ...         <sequenceFlow id="f" sourceRef="s" targetRef="t"/>
        ...       </process>
        ...     </definitions>'''))
        >>> timer = process("<timerEventDefinition/>")
        >>> sim = measure()
        >>> float(sim(timer, timer)), float(sim(process("<messageEventDefinition/>"), timer)) < 1.0
        (1.0, True)
    """
    names = name or Levenshtein(case_sensitive=False)

    return graph(
        _attributes(
            {"type": Taxonomy(taxonomy=bpmn_taxonomy(), default=0.0), "name": names},
            NODE_ATTRIBUTES,
        ),
        _attributes({"type": Equality(), "name": names}, EDGE_ATTRIBUTES),
        max_pairs=max_pairs,
        max_expansions=max_expansions,
    )
