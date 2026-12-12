import itertools
import logging
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, override

import numpy as np
import scipy

from ...helpers import frozendict
from ...model.graph import Graph
from ...model.similarity import GraphSim
from ...schema import serializable
from ...typing import NumpyArray
from ._base import BaseGraphEditFunc, BaseGraphSimFunc, PairSim, PairSimilarities

__all__ = ["LAP", "BaseLAP", "GraphPart", "LAPEdgeHandling", "build_part_cost_matrix"]

logger = logging.getLogger(__name__)

type LAPEdgeHandling = Literal["ignore", "worstcase", "greedy", "optimal"]


@dataclass(slots=True, frozen=True, kw_only=True)
class GraphPart[K: Hashable]:
    """The nodes and edges of a graph that a cost matrix covers, such as the open remainder of a search state.

    An edge is incident to those of its endpoints that are part of it, so it may leave out the other endpoint.

    Args:
        nodes: The keys of the nodes, which are the rows or columns of the cost matrix.
        edges: The keys of the edges.
        incident: The keys of the incident edges of every node, in the order of the edges.
            A self loop is listed once, so that the greedy tie-breaking downstream does
            not depend on set iteration order.
    """

    nodes: tuple[K, ...]
    edges: tuple[K, ...]
    incident: Mapping[K, Sequence[K]]

    @classmethod
    def of[N, E, G](
        cls,
        g: Graph[K, N, E, G],
        nodes: Iterable[K] | None = None,
        edges: Iterable[K] | None = None,
    ) -> GraphPart[K]:
        """The given nodes and edges of a graph, all of them by default.

        Examples:
            >>> from cbrkit.model.graph import from_dict
            >>> g = from_dict({"nodes": {"a": 1, "b": 2}, "edges": {"e": {"source": "a", "target": "b"}}})
            >>> GraphPart.of(g, nodes=["b"]).incident
            {'b': ['e']}
        """
        node_keys = tuple(g.nodes if nodes is None else nodes)
        edge_keys = tuple(g.edges if edges is None else edges)
        incident: dict[K, list[K]] = {key: [] for key in node_keys}

        for key in edge_keys:
            edge = g.edges[key]

            for endpoint in dict.fromkeys((edge.source.key, edge.target.key)):
                if endpoint in incident:
                    incident[endpoint].append(key)

        return cls(nodes=node_keys, edges=edge_keys, incident=incident)


def edge_sub_cost_greedy[K: Hashable](
    costs: BaseGraphEditFunc[K, Any, Any, Any],
    x_edges: Sequence[K],
    y_edges: Sequence[K],
    edge_pair_sims: PairSim[K],
) -> float:
    """BranchFast algorithm without solving an inner LAP problem.

    - Substitutions are taken greedily in descending similarity order
    - Unmatched y‑edges are deletions, unmatched x‑edges are insertions.
    """

    # trivial fast‑path
    if not y_edges and not x_edges:
        return 0.0

    # candidate substitutions: (cost, y_key, x_key)
    candidates: list[tuple[float, K, K]] = [
        (costs.edge_weight * (1.0 - edge_pair_sims[(y_key, x_key)]), y_key, x_key)
        for y_key, x_key in itertools.product(y_edges, x_edges)
        if (y_key, x_key) in edge_pair_sims
    ]
    # sort by cheapest cost  ==> highest similarity first
    candidates.sort(key=lambda t: t[0])

    matched_y: set[K] = set()
    matched_x: set[K] = set()
    cost = 0.0

    for c, y_key, x_key in candidates:
        if y_key not in matched_y and x_key not in matched_x:
            matched_y.add(y_key)
            matched_x.add(x_key)
            cost += c  # substitution cost

    # remaining deletions / insertions
    cost += (len(y_edges) - len(matched_y)) * costs.edge_deletion_cost
    cost += (len(x_edges) - len(matched_x)) * costs.edge_insertion_cost

    return cost


def edge_sub_cost_optimal[K: Hashable](
    costs: BaseGraphEditFunc[K, Any, Any, Any],
    x_edges: Sequence[K],
    y_edges: Sequence[K],
    edge_pair_sims: PairSim[K],
) -> float:
    """Branch algorithm solving an inner LAP problem."""

    if not y_edges and not x_edges:
        return 0.0

    rows = len(y_edges)
    cols = len(x_edges)
    dim = rows + cols

    row2y = dict(enumerate(y_edges))
    col2x = dict(enumerate(x_edges))

    cost_matrix = np.full((dim, dim), np.inf, dtype=float)
    # empty quadrant
    cost_matrix[rows:, cols:] = 0.0
    # deletion diagonal
    np.fill_diagonal(cost_matrix[:rows, cols:], costs.edge_deletion_cost)
    # insertion diagonal
    np.fill_diagonal(cost_matrix[rows:, :cols], costs.edge_insertion_cost)

    for r, c in itertools.product(range(rows), range(cols)):
        # Access by index to avoid falsy-key short-circuiting (e.g., 0 or "").
        y_key = row2y[r]
        x_key = col2x[c]
        sim = edge_pair_sims.get((y_key, x_key))
        if sim is not None:
            cost_matrix[r, c] = costs.edge_weight * (1.0 - sim)

    row_idx, col_idx = scipy.optimize.linear_sum_assignment(cost_matrix)

    return cost_matrix[row_idx, col_idx].sum()


# https://jack.valmadre.net/notes/2020/12/08/non-perfect-linear-assignment/
def build_part_cost_matrix[K: Hashable](
    costs: BaseGraphEditFunc[K, Any, Any, Any],
    case: GraphPart[K],
    query: GraphPart[K],
    node_pair_sims: PairSim[K],
    edge_pair_sims: PairSim[K],
    *,
    edge_handling: LAPEdgeHandling = "greedy",
    edge_edit_factor: float = 0.5,
) -> NumpyArray:
    """Builds a normalized cost matrix for the linear assignment problem of parts of two graphs.

    Args:
        costs: The edit costs the matrix is expressed in, which are those of the
            measure that uses the matrix, not of a helper that merely builds it.
        case: The part of the case graph, the columns of the matrix.
        query: The part of the query graph, the rows of the matrix.
        node_pair_sims: Similarities of the legal node pairs.
        edge_pair_sims: Similarities of the legal edge pairs.
        edge_handling: How the edges of a node pair add to its cost.
        edge_edit_factor: Factor of the edge costs of a node pair.
    """
    rows = len(query.nodes)
    cols = len(case.nodes)
    dim = rows + cols

    upper_bound = costs.cost_upper_bound(case, query)

    if upper_bound == 0.0:
        return np.zeros((dim, dim), dtype=float)

    normalization_factor = 1.0 / upper_bound

    row2y = dict(enumerate(query.nodes))
    col2x = dict(enumerate(case.nodes))
    y_adjacency = query.incident
    x_adjacency = case.incident

    # the cost matrix looks like this:
    # upper left: substitution
    # upper right: deletion
    # lower left: insertion
    # lower right: empty

    # first initialize the matrix with negative scores
    cost_matrix = np.full((dim, dim), np.inf, dtype=float)

    # empty quadrant
    cost_matrix[rows:, cols:] = 0.0

    # deletion diagonal
    for i in range(rows):
        if edge_handling == "ignore":
            edge_deletion_cost = 0.0
        else:
            edge_deletion_cost = costs.edge_deletion_cost * len(y_adjacency[row2y[i]])

        cost_matrix[i, cols + i] = (
            costs.node_deletion_cost + (edge_edit_factor * edge_deletion_cost)
        ) * normalization_factor

    # insertion diagonal
    for i in range(cols):
        if edge_handling == "ignore":
            edge_insertion_cost = 0.0
        else:
            edge_insertion_cost = costs.edge_insertion_cost * len(x_adjacency[col2x[i]])

        cost_matrix[rows + i, i] = (
            costs.node_insertion_cost + (edge_edit_factor * edge_insertion_cost)
        ) * normalization_factor

    # substitution quadrant
    for r, c in itertools.product(range(rows), range(cols)):
        y_key = row2y[r]
        x_key = col2x[c]
        sim = node_pair_sims.get((y_key, x_key))

        if sim is None:
            continue

        node_sub_cost = costs.node_weight * (1.0 - sim)
        x_edges = x_adjacency[x_key]
        y_edges = y_adjacency[y_key]

        if edge_handling == "greedy":
            edge_sub_cost = edge_sub_cost_greedy(
                costs, x_edges, y_edges, edge_pair_sims
            )
        elif edge_handling == "optimal":
            edge_sub_cost = edge_sub_cost_optimal(
                costs, x_edges, y_edges, edge_pair_sims
            )
        elif edge_handling == "worstcase":
            edge_sub_cost = costs.edge_deletion_cost * len(
                y_edges
            ) + costs.edge_insertion_cost * len(x_edges)
        else:
            edge_sub_cost = 0.0

        cost_matrix[r, c] = (
            node_sub_cost + (edge_edit_factor * edge_sub_cost)
        ) * normalization_factor

    if logger.isEnabledFor(logging.DEBUG):
        with np.printoptions(linewidth=10000):
            logger.debug("Cost matrix:\n%s", cost_matrix)

    return cost_matrix


# not slotted, so it can be mixed into other slotted dataclasses
@dataclass(frozen=True, kw_only=True)
class BaseLAP[K: Hashable, N, E, G](BaseGraphEditFunc[K, N, E, G]):
    """Base class for building LAP cost matrices with configurable edge handling.

    Args:
        edge_handling: How the edges of a node pair add to its cost,
            greedily, by solving an inner assignment, as the worst case, or not at all.
        edge_edit_factor: Factor of the edge costs of a node pair,
            1.0 gives an upper bound and 0.5 a lower bound, which approximates better.
    """

    edge_handling: LAPEdgeHandling = "greedy"
    edge_edit_factor: float = 0.5

    def build_cost_matrix(
        self,
        case: Graph[K, N, E, G],
        query: Graph[K, N, E, G],
        node_pair_sims: PairSim[K],
        edge_pair_sims: PairSim[K],
    ) -> NumpyArray:
        """Builds a normalized cost matrix for the linear assignment problem."""
        return build_part_cost_matrix(
            self,
            GraphPart.of(case),
            GraphPart.of(query),
            node_pair_sims,
            edge_pair_sims,
            edge_handling=self.edge_handling,
            edge_edit_factor=self.edge_edit_factor,
        )

    def lap_node_mapping(
        self,
        case: Graph[K, N, E, G],
        query: Graph[K, N, E, G],
        node_pair_sims: PairSim[K],
        edge_pair_sims: PairSim[K],
    ) -> frozendict[K, K]:
        """Solves the assignment problem and keeps its substitutions."""
        cost_matrix = self.build_cost_matrix(
            case, query, node_pair_sims, edge_pair_sims
        )
        row2y = dict(enumerate(query.nodes.keys()))
        col2x = dict(enumerate(case.nodes.keys()))
        row_idx, col_idx = scipy.optimize.linear_sum_assignment(cost_matrix)

        return frozendict(
            (row2y[int(r)], col2x[int(c)])
            for r, c in zip(row_idx, col_idx, strict=True)
            if cost_matrix[r, c] < np.inf and r in row2y and c in col2x
        )


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class LAP[K: Hashable, N, E, G](BaseLAP[K, N, E, G], BaseGraphSimFunc[K, N, E, G]):
    """Graph similarity using the Linear Assignment Problem (LAP).

    Examples:
        >>> from ...model.graph import from_dict
        >>> graph = from_dict({
        ...     "nodes": {"1": "A", "2": "B"},
        ...     "edges": {"e1": {"source": "1", "target": "2"}},
        ... })
        >>> sim = LAP(node_measure=lambda x, y: 1.0 if x == y else 0.0)
        >>> [sim(graph, graph).value]
        [1.0]
    """

    @override
    def solve(
        self,
        case: Graph[K, N, E, G],
        query: Graph[K, N, E, G],
        sims: PairSimilarities[K],
    ) -> GraphSim[K]:
        node_mapping = self.lap_node_mapping(case, query, sims.nodes, sims.edges)

        return self.similarity(case, query, node_mapping, sims)
