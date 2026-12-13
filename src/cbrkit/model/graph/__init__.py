from typing import TYPE_CHECKING

from ..._lazy import EXTRAS
from ._graph import (
    Edge,
    Graph,
    GraphElementType,
    NetworkxEdge,
    NetworkxNode,
    Node,
    SerializedEdge,
    SerializedGraph,
    from_dict,
    from_json,
    to_dict,
)
from ._sequence import is_sequential, to_sequence

# the BPMN names load the generated BPMN schema classes, so they are imported on first access
if TYPE_CHECKING:
    from ._bpmn import (
        bpmn_document,
        bpmn_event_classes,
        bpmn_events,
        bpmn_text,
        from_bpmn,
        parse_bpmn,
        render_bpmn,
    )
    from ._bpmn_types import (
        BPMN_NODES,
        BpmnEdge,
        BpmnGraph,
        BpmnHierarchy,
        BpmnNode,
        BpmnValue,
        bpmn,
        bpmn_class,
        bpmn_hierarchy,
    )
    from ._graphviz import to_graphviz
    from ._networkx import from_networkx, to_networkx
    from ._rustworkx import from_rustworkx, to_rustworkx, to_rustworkx_with_lookup

__all__ = [
    "BPMN_NODES",
    "BpmnEdge",
    "BpmnGraph",
    "BpmnHierarchy",
    "BpmnNode",
    "BpmnValue",
    "Edge",
    "Graph",
    "GraphElementType",
    "NetworkxEdge",
    "NetworkxNode",
    "Node",
    "SerializedEdge",
    "SerializedGraph",
    "bpmn",
    "bpmn_class",
    "bpmn_document",
    "bpmn_event_classes",
    "bpmn_events",
    "bpmn_hierarchy",
    "bpmn_text",
    "from_bpmn",
    "from_dict",
    "from_json",
    "from_networkx",
    "from_rustworkx",
    "is_sequential",
    "parse_bpmn",
    "render_bpmn",
    "to_dict",
    "to_graphviz",
    "to_networkx",
    "to_rustworkx",
    "to_rustworkx_with_lookup",
    "to_sequence",
]

if not TYPE_CHECKING:
    __getattr__ = EXTRAS.lazy(
        __name__,
        {
            "bpmn_document": "._bpmn",
            "bpmn_event_classes": "._bpmn",
            "bpmn_events": "._bpmn",
            "bpmn_text": "._bpmn",
            "from_bpmn": "._bpmn",
            "parse_bpmn": "._bpmn",
            "render_bpmn": "._bpmn",
            "BPMN_NODES": "._bpmn_types",
            "BpmnEdge": "._bpmn_types",
            "BpmnGraph": "._bpmn_types",
            "BpmnHierarchy": "._bpmn_types",
            "BpmnNode": "._bpmn_types",
            "BpmnValue": "._bpmn_types",
            "bpmn": "._bpmn_types",
            "bpmn_class": "._bpmn_types",
            "bpmn_hierarchy": "._bpmn_types",
            "to_graphviz": "._graphviz",
            "from_networkx": "._networkx",
            "to_networkx": "._networkx",
            "from_rustworkx": "._rustworkx",
            "to_rustworkx": "._rustworkx",
            "to_rustworkx_with_lookup": "._rustworkx",
        },
    )
