import heapq
from collections.abc import Hashable
from dataclasses import dataclass, field
from typing import Annotated, override

from pydantic import Field

from ...model.graph import Graph
from ...model.similarity import GraphSim
from ...schema import serializable
from ._astar_heuristics import (
    ASTAR_HEURISTICS,
    BestOpenPair,
    BestPair,
    HeuristicFunc,
    OpenAssignment,
    Unmapped,
)
from ._astar_selections import (
    ASTAR_SELECTIONS,
    AssignmentCost,
    EdgesFirst,
    InOrder,
    MostConstrained,
    SelectionFunc,
)
from ._base import PairSimilarities
from ._search import EmptyMapping, SearchGraphSimFunc, SearchState, UniqueMatches

__all__ = [
    "ASTAR_HEURISTICS",
    "ASTAR_SELECTIONS",
    "AssignmentCost",
    "Astar",
    "BestOpenPair",
    "BestPair",
    "EdgesFirst",
    "HeuristicFunc",
    "InOrder",
    "MostConstrained",
    "OpenAssignment",
    "SelectionFunc",
    "Unmapped",
]


@dataclass(slots=True, frozen=True, order=True)
class PriorityState[K: Hashable]:
    """A search state with a priority value for the A* priority queue.

    Args:
        priority: Priority of the state, smaller is expanded first.
        state: The search state.
    """

    priority: float
    state: SearchState[K] = field(compare=False)


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class Astar[K: Hashable, N, E, G](SearchGraphSimFunc[K, N, E, G]):
    """Performs an A* search as described by [Bergmann and Gil (2014)](https://doi.org/10.1016/j.is.2012.07.005)

    By default, an element with a legal counterpart must be mapped, which keeps the
    search space smaller.
    Enable `partial_mapping` to also consider leaving it unmapped.
    Together with an admissible `heuristic`, this makes the result optimal unless
    `beam_width` or `pathlength_weight` is used to trade exactness for speed.
    The guarantee requires node and edge scores between zero and one and an
    initialization with `EmptyMapping` or `UniqueMatches`.

    Args:
        heuristic: A heuristic function to compute the future similarity.
        selection: A function to select the next node or edge to be mapped.
        beam_width: Limits the queue size which prunes the search space.
            This leads to a faster search and less memory usage but also introduces a similarity error.
            Unbounded by default. Based on [Neuhaus et al. (2006)](https://doi.org/10.1007/11815921_17).
        pathlength_weight: Favor long partial edit paths over shorter ones.
            Disabled by default. Based on [Neuhaus et al. (2006)](https://doi.org/10.1007/11815921_17).
        max_expansions: Number of expanded states after which the search stops and
            returns the most similar mapping among the states it reached, which is
            then not flagged as `exact`.
            Unbounded by default.

    """

    heuristic: Annotated[HeuristicFunc[K, N, E, G], ASTAR_HEURISTICS] = field(
        default_factory=BestOpenPair
    )
    selection: Annotated[SelectionFunc[K, N, E, G], ASTAR_SELECTIONS] = field(
        default_factory=MostConstrained
    )
    beam_width: Annotated[int, Field(ge=1)] | None = None
    pathlength_weight: float = 0.0
    max_expansions: Annotated[int, Field(ge=1)] | None = None

    def expand(
        self,
        case: Graph[K, N, E, G],
        query: Graph[K, N, E, G],
        state: SearchState[K],
        sims: PairSimilarities[K],
    ) -> list[SearchState[K]]:
        """Expand a given node and its queue"""

        next_states: list[SearchState[K]] = []
        selection = self.selection(
            case,
            query,
            state,
            sims,
            self,
        )

        if selection is None:
            return next_states

        y_key, y_type = selection

        if y_type == "node":
            next_states = self.expand_node(case, query, state, y_key)

        elif y_type == "edge":
            next_states = self.expand_edge(case, query, state, y_key)

        return next_states

    def compute_priority(
        self,
        case: Graph[K, N, E, G],
        query: Graph[K, N, E, G],
        state: SearchState[K],
        sims: PairSimilarities[K],
    ) -> float:
        """Computes the A* priority combining past similarity and heuristic estimate."""
        past_sim = self.similarity_value(
            case,
            query,
            state.node_mapping,
            state.edge_mapping,
            sims,
        )
        upper_bound = self.cost_upper_bound(case, query)
        future_bound = self.heuristic(case, query, state, sims, self)
        future_sim = future_bound / upper_bound if upper_bound > 0 else 0.0
        prio = 1 - (past_sim + future_sim)

        if self.pathlength_weight > 0:
            # Calculate the number of mapping decisions made so far (partial edit path length)
            # This includes actual mappings plus null mappings (elements processed but not mapped)
            total_y_elements = len(query.nodes) + len(query.edges)
            open_y_elements = len(state.open_y_nodes) + len(state.open_y_edges)
            num_paths = total_y_elements - open_y_elements

            return prio / float(self.pathlength_weight) ** num_paths

        return prio

    @override
    def search(
        self,
        case: Graph[K, N, E, G],
        query: Graph[K, N, E, G],
        sims: PairSimilarities[K],
        state: SearchState[K],
    ) -> GraphSim[K]:
        open_set: list[PriorityState[K]] = []
        best_state = state
        best_value = self.similarity_value(
            case,
            query,
            best_state.node_mapping,
            best_state.edge_mapping,
            sims,
        )
        heapq.heappush(open_set, PriorityState(0, best_state))
        goal_reached = False
        pruned = False
        expansions = 0

        while open_set:
            first_elem = heapq.heappop(open_set)
            current_state = first_elem.state

            # Goal testing on pop rather than on push, so the first finished state is
            # the optimal one as long as the heuristic is admissible.
            if self.finished(current_state):
                best_state = current_state
                goal_reached = True
                break

            if self.max_expansions is not None and expansions >= self.max_expansions:
                # Every reached state holds a legal partial mapping.
                for reached in (current_state, *(item.state for item in open_set)):
                    value = self.similarity_value(
                        case,
                        query,
                        reached.node_mapping,
                        reached.edge_mapping,
                        sims,
                    )

                    if value > best_value:
                        best_state, best_value = reached, value

                break

            expansions += 1

            next_states = self.expand(case, query, current_state, sims)

            if not next_states:
                # A custom selection function declined to select an element, so this
                # branch dies here and its state is the only result it can offer.
                pruned = True
                current_value = self.similarity_value(
                    case,
                    query,
                    current_state.node_mapping,
                    current_state.edge_mapping,
                    sims,
                )

                if current_value > best_value:
                    best_state = current_state
                    best_value = current_value

                continue

            for next_state in next_states:
                next_prio = self.compute_priority(case, query, next_state, sims)
                heapq.heappush(open_set, PriorityState(next_prio, next_state))

            if self.beam_width is not None and len(open_set) > self.beam_width:
                open_set = heapq.nsmallest(self.beam_width, open_set)
                heapq.heapify(open_set)

        return self.similarity(
            case,
            query,
            best_state.node_mapping,
            sims,
            edge_mapping=best_state.edge_mapping,
            exact=goal_reached
            and not pruned
            and self.exact_search
            and all(
                0 <= score <= 1
                for pairs in (sims.nodes, sims.edges)
                for score in pairs.values()
            ),
        )

    @property
    def exact_search(self) -> bool:
        """Whether a completed search is optimal, given an admissible heuristic."""
        return (
            self.partial_mapping
            and isinstance(self.init, EmptyMapping | UniqueMatches)
            and self.beam_width is None
            and self.pathlength_weight == 0
        )
