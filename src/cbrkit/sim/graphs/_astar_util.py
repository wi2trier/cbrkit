from collections.abc import Hashable

from ..._util import sorted_keys
from ...model.graph import Edge, Graph, Node
from ._base import PairSimilarities
from ._search import SearchState
from .lap import GraphPart

__all__ = ["edge_pair_feasible", "mapped_edges", "node_mapping_feasible", "open_parts"]


def node_mapping_feasible[K: Hashable, N](
    x_node: Node[K, N], y_node: Node[K, N], s: SearchState[K]
) -> bool:
    """Return whether mapping `y_node` to `x_node` is feasible in state `s`.

    A mapping is feasible if it is already fixed in `s.node_mapping` or if both
    nodes are still open candidates (i.e., present in `s.open_x_nodes`/`s.open_y_nodes`).
    """
    return (y_node.key, x_node.key) in s.node_mapping.items() or (
        y_node.key in s.open_y_nodes and x_node.key in s.open_x_nodes
    )


def edge_pair_feasible[K: Hashable, N, E](
    x_edge: Edge[K, N, E], y_edge: Edge[K, N, E], s: SearchState[K]
) -> bool:
    """Return whether mapping `y_edge` to `x_edge` is feasible in state `s`, i.e., for both endpoints."""
    return node_mapping_feasible(
        x_edge.source, y_edge.source, s
    ) and node_mapping_feasible(x_edge.target, y_edge.target, s)


def mapped_edges[K: Hashable, N, E, G](
    query: Graph[K, N, E, G], s: SearchState[K]
) -> list[K]:
    """Return the open query edges whose endpoints are both mapped or without a counterpart."""
    return [
        key
        for key in s.open_y_edges
        if query.edges[key].source.key not in s.open_y_nodes
        and query.edges[key].target.key not in s.open_y_nodes
    ]


def open_parts[K: Hashable, N, E, G](
    case: Graph[K, N, E, G],
    query: Graph[K, N, E, G],
    s: SearchState[K],
    sims: PairSimilarities[K],
) -> tuple[GraphPart[K], GraphPart[K], PairSimilarities[K]]:
    """Restrict both graphs and their pair similarities to the still open elements.

    The parts are built in a deterministic order, since the callers map the rows
    and columns of the resulting cost matrix back to keys by position.
    An open edge may have a mapped endpoint, which is no node of the part.

    The LAP routines do not know about the current A* state.
    To respect already fixed node mappings while solving on the remaining parts, we:
    - keep only node pairs within `sub_x`/`sub_y`; and
    - keep only edge pairs whose endpoints are consistent with the current mapping,
      i.e., an edge `(y_u,y_v)` may only be paired with `(x_u,x_v)` if for each
      endpoint `y_*` either it is open and `x_*` is open, or it is already mapped
      exactly to `x_*`.
    """
    sub_x = GraphPart.of(case, sorted_keys(s.open_x_nodes), sorted_keys(s.open_x_edges))
    sub_y = GraphPart.of(
        query, sorted_keys(s.open_y_nodes), sorted_keys(s.open_y_edges)
    )

    # Restrict to nodes contained in the parts (open elements)
    sub_nodes = {
        (y_key, x_key): sim
        for (y_key, x_key), sim in sims.nodes.items()
        if y_key in s.open_y_nodes and x_key in s.open_x_nodes
    }

    # Restrict to edge pairs that are both in the parts and consistent
    # with the current node mapping for both endpoints.
    sub_edges = {
        (y_key, x_key): sim
        for (y_key, x_key), sim in sims.edges.items()
        if y_key in s.open_y_edges
        and x_key in s.open_x_edges
        and edge_pair_feasible(case.edges[x_key], query.edges[y_key], s)
    }

    return (
        sub_x,
        sub_y,
        PairSimilarities(
            nodes=sub_nodes,
            edges=sub_edges,
            node_values={pair: sims.node_values[pair] for pair in sub_nodes},
        ),
    )
