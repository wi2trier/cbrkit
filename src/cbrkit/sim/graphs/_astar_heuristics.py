import math
from collections.abc import Hashable
from dataclasses import dataclass
from typing import Protocol

import scipy

from ...model.graph import Graph
from ...schema import Family, serializable
from ._astar_util import edge_pair_feasible, open_parts
from ._base import BaseGraphEditFunc, PairSimilarities
from ._search import SearchState
from .lap import LAPEdgeHandling, build_part_cost_matrix

__all__ = [
    "ASTAR_HEURISTICS",
    "BestOpenPair",
    "BestPair",
    "HeuristicFunc",
    "OpenAssignment",
    "Unmapped",
]


class HeuristicFunc[K: Hashable, N, E, G](Protocol):
    """Estimates the future similarity of unmapped graph elements.

    The returned value is an `unnormalized` upper bound on the similarity that the
    still open query elements can contribute, i.e. it is expressed in the same units
    as the numerator of `BaseGraphSimFunc.similarity`.
    Each pair is weighted by the `node_weight` or `edge_weight` of the given `costs`,
    and the search normalizes the result by its own `cost_upper_bound`, which keeps
    the heuristic admissible for any configuration of the edit costs.
    """

    def __call__(
        self,
        case: Graph[K, N, E, G],
        query: Graph[K, N, E, G],
        s: SearchState[K],
        sims: PairSimilarities[K],
        costs: BaseGraphEditFunc[K, N, E, G],
        /,
    ) -> float: ...


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class Unmapped[K: Hashable, N, E, G](HeuristicFunc[K, N, E, G]):
    """Heuristic based on the number of unmapped elements.

    This is the `h_I` heuristic of the paper, where every open query element is
    optimistically assumed to reach the maximum similarity of one.
    """

    def __call__(
        self,
        case: Graph[K, N, E, G],
        query: Graph[K, N, E, G],
        s: SearchState[K],
        sims: PairSimilarities[K],
        costs: BaseGraphEditFunc[K, N, E, G],
    ) -> float:
        """Heuristic to compute future similarity"""

        return costs.node_weight * len(s.open_y_nodes) + costs.edge_weight * len(
            s.open_y_edges
        )


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class BestPair[K: Hashable, N, E, G](HeuristicFunc[K, N, E, G]):
    """Heuristic based on the best pairwise similarity of unmapped elements."""

    def __call__(
        self,
        case: Graph[K, N, E, G],
        query: Graph[K, N, E, G],
        s: SearchState[K],
        sims: PairSimilarities[K],
        costs: BaseGraphEditFunc[K, N, E, G],
    ) -> float:
        return costs.node_weight * math.fsum(
            max(
                (sims.nodes.get((y_key, x_key), 0.0) for x_key in case.nodes),
                default=0.0,
            )
            for y_key in s.open_y_nodes
        ) + costs.edge_weight * math.fsum(
            max(
                (sims.edges.get((y_key, x_key), 0.0) for x_key in case.edges),
                default=0.0,
            )
            for y_key in s.open_y_edges
        )


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class BestOpenPair[K: Hashable, N, E, G](HeuristicFunc[K, N, E, G]):
    """Heuristic based on feasible pairwise similarities of open elements."""

    def __call__(
        self,
        case: Graph[K, N, E, G],
        query: Graph[K, N, E, G],
        s: SearchState[K],
        sims: PairSimilarities[K],
        costs: BaseGraphEditFunc[K, N, E, G],
    ) -> float:
        return costs.node_weight * math.fsum(
            max(
                (sims.nodes.get((y_key, x_key), 0.0) for x_key in s.open_x_nodes),
                default=0.0,
            )
            for y_key in s.open_y_nodes
        ) + costs.edge_weight * math.fsum(
            max(
                (
                    sims.edges.get((y_key, x_key), 0.0)
                    for x_key in s.open_x_edges
                    if edge_pair_feasible(case.edges[x_key], query.edges[y_key], s)
                ),
                default=0.0,
            )
            for y_key in s.open_y_edges
        )


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class OpenAssignment[K: Hashable, N, E, G](HeuristicFunc[K, N, E, G]):
    """Heuristic based on LAP-solved subgraph similarity of open elements.

    Args:
        edge_handling: How the edges of a node pair add to its cost, see `BaseLAP`.
        edge_edit_factor: Factor of the edge costs of a node pair, see `BaseLAP`.
    """

    edge_handling: LAPEdgeHandling = "greedy"
    edge_edit_factor: float = 0.5

    def __call__(
        self,
        case: Graph[K, N, E, G],
        query: Graph[K, N, E, G],
        s: SearchState[K],
        sims: PairSimilarities[K],
        costs: BaseGraphEditFunc[K, N, E, G],
    ) -> float:
        # Nothing is left of the query, so there is no remaining similarity.
        if not s.open_y_nodes and not s.open_y_edges:
            return 0.0

        sub_x, sub_y, sub_sims = open_parts(case, query, s, sims)

        cost_matrix = build_part_cost_matrix(
            costs,
            sub_x,
            sub_y,
            sub_sims.nodes,
            sub_sims.edges,
            edge_handling=self.edge_handling,
            edge_edit_factor=self.edge_edit_factor,
        )
        row_idx, col_idx = scipy.optimize.linear_sum_assignment(cost_matrix)
        cost: float = cost_matrix[row_idx, col_idx].sum()

        # `build_part_cost_matrix` normalizes by the upper bound of the subgraphs,
        # so scaling by it recovers the unnormalized similarity of the remainder.
        sub_upper_bound = costs.cost_upper_bound(sub_x, sub_y)

        if sub_upper_bound <= 0:
            return 0.0

        return max(0.0, 1.0 - cost) * sub_upper_bound


ASTAR_HEURISTICS = Family(
    "astar heuristic",
    (Unmapped, BestPair, BestOpenPair, OpenAssignment),
)
