from collections.abc import Hashable
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from ..._util import sort_key
from ...model.graph import Graph, GraphElementType
from ...schema import Family, serializable
from ._astar_util import edge_pair_feasible, mapped_edges, open_parts
from ._base import BaseGraphEditFunc, PairSimilarities
from ._search import SearchState
from .lap import LAPEdgeHandling, build_part_cost_matrix

__all__ = [
    "ASTAR_SELECTIONS",
    "AssignmentCost",
    "EdgesFirst",
    "InOrder",
    "MostConstrained",
    "SelectionFunc",
]


class SelectionFunc[K: Hashable, N, E, G](Protocol):
    """Selects the next graph element to map during search."""

    def __call__(
        self,
        case: Graph[K, N, E, G],
        query: Graph[K, N, E, G],
        s: SearchState[K],
        sims: PairSimilarities[K],
        costs: BaseGraphEditFunc[K, N, E, G],
        /,
    ) -> None | tuple[K, GraphElementType]: ...


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class InOrder[K: Hashable, N, E, G](SelectionFunc[K, N, E, G]):
    """Selects the next element in natural order, nodes before edges."""

    def __call__(
        self,
        case: Graph[K, N, E, G],
        query: Graph[K, N, E, G],
        s: SearchState[K],
        sims: PairSimilarities[K],
        costs: BaseGraphEditFunc[K, N, E, G],
    ) -> None | tuple[K, GraphElementType]:

        if s.open_y_nodes:
            return min(s.open_y_nodes, key=sort_key), "node"

        if s.open_y_edges:
            return min(s.open_y_edges, key=sort_key), "edge"

        return None


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class EdgesFirst[K: Hashable, N, E, G](SelectionFunc[K, N, E, G]):
    """Selects edges with both endpoints mapped first, then nodes."""

    def __call__(
        self,
        case: Graph[K, N, E, G],
        query: Graph[K, N, E, G],
        s: SearchState[K],
        sims: PairSimilarities[K],
        costs: BaseGraphEditFunc[K, N, E, G],
    ) -> None | tuple[K, GraphElementType]:

        if edge_candidates := mapped_edges(query, s):
            return min(edge_candidates, key=sort_key), "edge"

        if s.open_y_nodes:
            return min(s.open_y_nodes, key=sort_key), "node"

        return None


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class MostConstrained[K: Hashable, N, E, G](SelectionFunc[K, N, E, G]):
    """Selects the element with the highest heuristic score and fewest options."""

    def __call__(
        self,
        case: Graph[K, N, E, G],
        query: Graph[K, N, E, G],
        s: SearchState[K],
        sims: PairSimilarities[K],
        costs: BaseGraphEditFunc[K, N, E, G],
    ) -> None | tuple[K, GraphElementType]:

        mapping_options: dict[tuple[K, GraphElementType], int] = {}
        heuristic_scores: dict[tuple[K, GraphElementType], float] = {}

        for y_key in s.open_y_nodes:
            h_vals = [
                sims.nodes[(y_key, x_key)]
                for x_key in s.open_x_nodes
                if (y_key, x_key) in sims.nodes
            ]

            if h_vals:
                mapping_options[(y_key, "node")] = len(h_vals)
                heuristic_scores[(y_key, "node")] = max(h_vals)

        for y_key in s.open_y_edges:
            h_vals = [
                sims.edges[(y_key, x_key)]
                for x_key in s.open_x_edges
                if (y_key, x_key) in sims.edges
                and edge_pair_feasible(case.edges[x_key], query.edges[y_key], s)
            ]

            if h_vals:
                mapping_options[(y_key, "edge")] = len(h_vals)
                heuristic_scores[(y_key, "edge")] = max(h_vals)

        if not heuristic_scores:
            # Fallback: select any remaining node or edge for null mapping
            # Use sorted to ensure deterministic selection
            if s.open_y_nodes:
                return min(s.open_y_nodes, key=sort_key), "node"

            if s.open_y_edges:
                return min(s.open_y_edges, key=sort_key), "edge"

            return None

        # Find the maximum heuristic score
        max_score = max(heuristic_scores.values())
        best_selections = {
            key for key, value in heuristic_scores.items() if value == max_score
        }

        # if multiple selections have the same score, select the one with the lowest number of possible mappings
        if len(best_selections) > 1:
            min_mapping_options = min(mapping_options[key] for key in best_selections)
            best_selections = {
                key
                for key in best_selections
                if mapping_options[key] == min_mapping_options
            }

        # select the one with the lowest key, nodes and edges may share keys
        selection_key, selection_type = min(best_selections, key=sort_key)

        if selection_type == "edge":
            edge = query.edges[selection_key]

            if edge.source.key in s.open_y_nodes:
                return edge.source.key, "node"

            if edge.target.key in s.open_y_nodes:
                return edge.target.key, "node"

        return selection_key, selection_type


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class AssignmentCost[K: Hashable, N, E, G](SelectionFunc[K, N, E, G]):
    """Selects elements using LAP-based cost analysis of the remaining subgraph.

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
    ) -> None | tuple[K, GraphElementType]:

        if edge_candidates := mapped_edges(query, s):
            return min(edge_candidates, key=sort_key), "edge"

        if s.open_y_nodes:
            if len(s.open_x_nodes) == 0:
                return min(s.open_y_nodes, key=sort_key), "node"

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
            # Map row indices back to the actual y keys using exactly the
            # insertion order of the subgraph's nodes to stay aligned with the
            # matrix construction.
            row2y = dict(enumerate(sub_y.nodes))

            # get upper-left quadrant (substitution block only)
            rows = len(sub_y.nodes)
            cols = len(sub_x.nodes)

            if rows == 0 or cols == 0:
                return min(s.open_y_nodes, key=sort_key), "node"

            subst_cost_matrix = cost_matrix[:rows, :cols]

            # Select the y-node whose best substitution is cheapest.
            # Break ties by choosing the row with the fewest finite options (most constrained),
            # then deterministically by key.
            row_best_cost = np.min(subst_cost_matrix, axis=1)
            best_cost = np.min(row_best_cost)

            if not np.isfinite(best_cost):
                # No feasible substitutions remain; fall back deterministically.
                return min(s.open_y_nodes, key=sort_key), "node"

            candidate_rows = [r for r, c in enumerate(row_best_cost) if c == best_cost]

            if len(candidate_rows) > 1:
                finite_counts = (
                    np.isfinite(subst_cost_matrix[r]).sum() for r in candidate_rows
                )
                min_options = min(finite_counts)
                candidate_rows = [
                    r
                    for r in candidate_rows
                    if np.isfinite(subst_cost_matrix[r]).sum() == min_options
                ]

            # Final deterministic tie-breaker by y-key
            y_candidates = [row2y[r] for r in candidate_rows]
            y_key = min(y_candidates, key=sort_key)

            return y_key, "node"

        return None


ASTAR_SELECTIONS = Family(
    "astar selection",
    (InOrder, EdgesFirst, MostConstrained, AssignmentCost),
)
