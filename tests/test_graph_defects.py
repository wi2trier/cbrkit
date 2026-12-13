"""Regression tests for the repaired graph similarity measures.

Every test pins down a defect that was only observable at runtime, so the docstring
of each test names the behaviour that used to be wrong.
The `G` identifiers refer to the audit these fixes came from.
"""

import os
import random
import subprocess
import sys
from collections.abc import Callable
from typing import Any

import pytest
from pydantic import TypeAdapter
from pydantic_core import PydanticSerializationError

import cbrkit
from cbrkit.helpers import BatchFunc
from cbrkit.model.graph import Graph, from_dict, from_json, to_dict
from cbrkit.sim.graphs import EmptyMapping, FromMeasure, SemanticEdge, astar
from cbrkit.sim.graphs.lap import GraphPart, build_part_cost_matrix

type AnyGraph = Graph[Any, Any, Any, Any]


def graph(nodes: dict[str, Any], edges: dict[str, tuple[str, str, Any]]) -> AnyGraph:
    return from_dict(
        {
            "nodes": nodes,
            "edges": {
                key: {"source": source, "target": target, "value": value}
                for key, (source, target, value) in edges.items()
            },
            "value": None,
        }
    )


def equality(x: Any, y: Any) -> float:
    return 1.0 if x == y else 0.0


def measures(*, partial_mapping: bool = False, **kwargs: Any) -> dict[str, Any]:
    return {
        "astar1": astar.Astar(
            heuristic=astar.Unmapped(),
            selection=astar.InOrder(),
            partial_mapping=partial_mapping,
            **kwargs,
        ),
        "astar2": astar.Astar(
            heuristic=astar.BestPair(),
            selection=astar.EdgesFirst(),
            partial_mapping=partial_mapping,
            **kwargs,
        ),
        "astar3": astar.Astar(partial_mapping=partial_mapping, **kwargs),
        "astar4": astar.Astar(
            heuristic=astar.OpenAssignment(),
            selection=astar.AssignmentCost(),
            partial_mapping=partial_mapping,
            **kwargs,
        ),
        "brute_force": cbrkit.sim.graphs.BruteForce(**kwargs),
        "dfs": cbrkit.sim.graphs.DFS(**kwargs),
        "greedy": cbrkit.sim.graphs.Greedy(**kwargs),
        "lap": cbrkit.sim.graphs.LAP(**kwargs),
        "qap": cbrkit.sim.graphs.QAP(**kwargs),
        "vf2_networkx": cbrkit.sim.graphs.VF2Networkx(**kwargs),
        "vf2_rustworkx": cbrkit.sim.graphs.VF2Rustworkx(**kwargs),
    }


MEASURES = measures(node_measure=equality)
EXACT = {"brute_force", "qap"}


def random_graph(rng: random.Random) -> AnyGraph:
    nodes = {f"n{i}": rng.choice("ABC") for i in range(rng.randint(1, 4))}
    keys = list(nodes)
    edges = {
        f"e{i}": (rng.choice(keys), rng.choice(keys), rng.choice("ABC"))
        for i in range(rng.randint(0, 4))
    }

    return graph(nodes, edges)


def is_legal(x: AnyGraph, y: AnyGraph, sim: Any) -> bool:
    """Checks legality as defined by Bergmann and Gil (2014)."""
    node_mapping, edge_mapping = sim.mapping, sim.edge_mapping

    if len(set(node_mapping.values())) != len(node_mapping):
        return False

    if len(set(edge_mapping.values())) != len(edge_mapping):
        return False

    return all(
        node_mapping.get(y.edges[y_key].source.key) == x.edges[x_key].source.key
        and node_mapping.get(y.edges[y_key].target.key) == x.edges[x_key].target.key
        for y_key, x_key in edge_mapping.items()
    )


PARALLEL_CASE = graph({"n0": "A", "n1": "B"}, {"e0": ("n0", "n1", "E")})
PARALLEL_QUERY = graph(
    {"n0": "A", "n1": "B"}, {"e0": ("n0", "n1", "E"), "e1": ("n0", "n1", "E")}
)


@pytest.mark.parametrize("name", MEASURES)
def test_parallel_edges_map_injectively(name: str) -> None:
    """G1: a single case edge used to be claimed by every parallel query edge."""
    sim = MEASURES[name](PARALLEL_CASE, PARALLEL_QUERY)

    assert is_legal(PARALLEL_CASE, PARALLEL_QUERY, sim)
    assert sim.value == pytest.approx(0.75)


@pytest.mark.parametrize("name", MEASURES)
def test_mappings_are_legal(name: str) -> None:
    """`dfs` took the edges from the networkx edit path, which mixes up parallel edges."""
    rng = random.Random(1)

    for _ in range(25):
        x, y = random_graph(rng), random_graph(rng)

        assert is_legal(x, y, MEASURES[name](x, y))


def test_competing_edges_are_matched_optimally() -> None:
    """G1: competing candidates were claimed greedily, which is not the best pairing."""
    nodes = {"n0": "A", "n1": "B"}
    x = graph(nodes, {"e0": ("n0", "n1", "P"), "e1": ("n0", "n1", "Q")})
    y = graph(nodes, {"e0": ("n0", "n1", "P"), "e1": ("n0", "n1", "R")})
    sims = {("P", "P"): 0.9, ("P", "Q"): 0.8, ("R", "P"): 0.85, ("R", "Q"): 0.1}

    def edge_measure(case: Any, query: Any) -> float:
        return sims[query, case]

    func = cbrkit.sim.graphs.BruteForce(
        node_measure=equality,
        edge_measure=SemanticEdge(value_measure=edge_measure),
    )
    edge_pair_sims = func.batch_pair_similarities([(x, y)])[0].edges
    mapping = func.induced_edge_mapping(x, y, {"n0": "n0", "n1": "n1"}, edge_pair_sims)

    assert dict(mapping) == {"e0": "e1", "e1": "e0"}


def test_astar_searches_competing_edges_from_default_initialization() -> None:
    """G1: the default initializer fixed competing edges before scoring them.

    The node matcher has to be discriminating, since only a mutually unique node
    mapping lets the initializer reach the edges at all.
    """
    nodes = {"n0": "A", "n1": "B"}
    x = graph(nodes, {"e0": ("n0", "n1", "P"), "e1": ("n0", "n1", "Q")})
    y = graph(nodes, {"e0": ("n0", "n1", "Q"), "e1": ("n0", "n1", "P")})
    kwargs: dict[str, Any] = {
        "node_measure": equality,
        "edge_measure": SemanticEdge(value_measure=equality),
        "node_matcher": lambda a, b: a == b,
    }

    sim = astar.Astar(**kwargs)(x, y)

    assert sim.value == pytest.approx(1.0)
    assert dict(sim.edge_mapping) == {"e0": "e1", "e1": "e0"}
    assert sim.value == cbrkit.sim.graphs.BruteForce(**kwargs)(x, y).value


def test_edge_matching_does_not_trade_similarity_for_count() -> None:
    """G1: penalizing forbidden pairs made the solver prefer two cheap pairs to one good one."""
    nodes = {"n0": "A", "n1": "B"}
    x = graph(nodes, {"c0": ("n0", "n1", "C0"), "c1": ("n0", "n1", "C1")})
    y = graph(nodes, {"q0": ("n0", "n1", "Q0"), "q1": ("n0", "n1", "Q1")})
    sims = {("Q0", "C0"): 0.9, ("Q0", "C1"): 0.05, ("Q1", "C0"): 0.05}

    def edge_measure(case: Any, query: Any) -> float:
        return sims[query, case]

    func = cbrkit.sim.graphs.BruteForce(
        node_measure=equality,
        edge_measure=SemanticEdge(value_measure=edge_measure),
        edge_matcher=lambda case, query: (query, case) in sims,
    )
    edge_pair_sims = func.batch_pair_similarities([(x, y)])[0].edges
    mapping = func.induced_edge_mapping(x, y, {"n0": "n0", "n1": "n1"}, edge_pair_sims)

    assert dict(mapping) == {"q0": "c0"}


@pytest.mark.parametrize(
    "costs",
    [
        {},
        {"node_deletion_cost": 0.5},
        {"node_deletion_cost": 2.0},
        {"edge_deletion_cost": 0.25},
    ],
)
def test_exact_measures_agree(costs: dict[str, float]) -> None:
    """G2/G3: A* had to map every mappable element and mis-normalized its heuristics.

    `qap` states the same problem as a binary linear program, so it has to agree with
    the search based measures on every input.
    """
    rng = random.Random(0)
    funcs = measures(node_measure=equality, partial_mapping=True, **costs)
    reference = funcs["brute_force"]

    for _ in range(25):
        x, y = random_graph(rng), random_graph(rng)
        optimum = reference(x, y).value

        for name, func in funcs.items():
            sim = func(x, y)

            if name.startswith("astar") or name == "qap":
                assert sim.value == pytest.approx(optimum), name

            assert sim.exact == (name.startswith("astar") or name in EXACT), name


# The only case node fits both query nodes, but only the second one carries an edge
# that can be mapped along with it, so the first one has to be declined.
PARTIAL_CASE = graph({"n0": "A"}, {"e0": ("n0", "n0", "B"), "e1": ("n0", "n0", "B")})
PARTIAL_QUERY = graph({"n0": "A", "n1": "A"}, {"e0": ("n1", "n1", "B")})


def test_partial_mapping_must_be_enabled_for_the_optimum() -> None:
    """G2: the smaller default search omits the branch required for the optimum."""
    default_func = astar.Astar(node_measure=equality)
    exact_func = astar.Astar(node_measure=equality, partial_mapping=True)
    default_sim = default_func(PARTIAL_CASE, PARTIAL_QUERY)
    exact_sim = exact_func(PARTIAL_CASE, PARTIAL_QUERY)

    assert default_sim.value == pytest.approx(1 / 3)
    assert exact_sim.value == pytest.approx(2 / 3)
    assert dict(exact_sim.mapping) == {"n1": "n0"}


def expanded_states(enabled: bool) -> tuple[float, int]:
    """Runs A* on the partial mapping example and counts the states it expands."""
    visited: list[int] = []

    class counting(astar.Astar[Any, Any, Any, Any]):
        def compute_priority(
            self,
            case: AnyGraph,
            query: AnyGraph,
            state: Any,
            sims: Any,
        ) -> float:
            visited.append(1)

            return super().compute_priority(case, query, state, sims)

    sim = counting(node_measure=equality, partial_mapping=enabled)(
        PARTIAL_CASE, PARTIAL_QUERY
    )

    return sim.value, len(visited)


def test_partial_mapping_can_be_disabled() -> None:
    """G2: the extra successor is optional, since it enlarges the search space."""
    optimal, optimal_states = expanded_states(True)
    pruned, pruned_states = expanded_states(False)

    assert optimal == pytest.approx(2 / 3)
    assert pruned == pytest.approx(1 / 3)
    assert pruned_states < optimal_states


def test_zero_similarity_node_is_mapped() -> None:
    """G4: `dfs` tested the similarity for truthiness, so zero meant infeasible."""
    x = graph({"a": "A", "b": "B"}, {"e": ("a", "b", None)})
    y = graph({"a": "A", "b": "Z"}, {"e": ("a", "b", None)})
    sim = cbrkit.sim.graphs.DFS(node_measure=equality)(x, y)

    assert dict(sim.mapping) == {"a": "a", "b": "b"}


def test_vf2_visits_every_subgraph_once() -> None:
    """G5: the fallback enumerated removal sequences, which grows factorially."""
    visited: list[frozenset[str]] = []

    class counting(cbrkit.sim.graphs.VF2Networkx[Any, Any, Any, Any]):
        def node_mappings(self, case: AnyGraph, query: AnyGraph) -> Any:
            visited.append(frozenset(query.nodes.keys()))

            return super().node_mappings(case, query)

    x = graph({"c0": "Z"}, {})
    y = graph({f"n{i}": "A" for i in range(6)}, {})
    counting(node_measure=equality, node_matcher=lambda a, b: a == b).batch([(x, y)])

    assert len(visited) == len(set(visited)) == 2**6


@pytest.mark.parametrize("name", MEASURES)
def test_node_pairs_are_scored_once(name: str) -> None:
    """G6: `brute_force` and `vf2` rescored every pair for every candidate mapping."""
    calls: list[tuple[Any, Any]] = []

    def node_measure(case: Any, query: Any) -> float:
        calls.append((case, query))

        return equality(case, query)

    x = graph(
        {f"c{i}": chr(65 + i) for i in range(4)},
        {"e0": ("c0", "c1", None), "e1": ("c1", "c2", None)},
    )
    y = graph(
        {f"q{i}": chr(65 + i) for i in range(4)},
        {"f0": ("q0", "q1", None), "f1": ("q1", "q2", None)},
    )
    measures(node_measure=node_measure)[name](x, y)

    assert len(calls) == len(set(calls)) == len(x.nodes) * len(y.nodes)


@pytest.mark.parametrize("partial", [False, True], ids=["dead_end", "pruned_branch"])
def test_astar_keeps_partial_matches_without_certifying_them(partial: bool) -> None:
    g = graph({"a": 1, "b": 2}, {})
    search = astar.Astar(
        node_measure=equality,
        partial_mapping=partial,
        init=EmptyMapping(),
        selection=lambda x, y, state, sims, costs: (
            None
            if state.node_mapping
            and (not partial or state.node_mapping.get("a") == "a")
            else astar.InOrder()(x, y, state, sims, costs)
        ),
    )
    sim = search(g, g)

    assert sim.mapping == ({"b": "b"} if partial else {"a": "a"})
    assert sim.value == 0.5
    assert not sim.exact


def test_astar_distinguishes_none_key_from_unmapped_node() -> None:
    """A self-loop at None requires an actual match of its node."""
    case = from_dict(
        {"nodes": {None: "A"}, "edges": {"e": {"source": None, "target": None}}}
    )
    query = graph({"a": "B"}, {"f": ("a", "a", None)})
    search = astar.Astar(
        node_measure=equality, node_matcher=lambda x, y: x == y, partial_mapping=True
    )

    assert search(case, query).edge_mapping == {}
    assert search(case, case).edge_mapping == {"e": "e"}


def test_graph_keys_round_trip_in_python_and_json() -> None:
    g = from_dict(
        {
            "nodes": {1: "a", 2: "b"},
            "edges": {3: {"source": 1, "target": 2}},
        }
    )
    adapter = TypeAdapter(Graph)

    assert from_dict(to_dict(g)) == g
    assert from_json(adapter.dump_json(g)).edges["3"].source.key == "1"
    assert adapter.dump_python(g, mode="json") == to_dict(g, mode="json")

    with pytest.raises(PydanticSerializationError, match="collide"):
        adapter.dump_json(from_dict({"nodes": {1: "a", "1": "b"}}))


def test_search_starts_from_a_measure() -> None:
    """A measure as the initialization was told apart from the inits by its MRO."""
    x = graph({"n0": "A", "n1": "B"}, {"e0": ("n0", "n1", None)})
    y = graph({"m0": "A", "m1": "B"}, {"f0": ("m0", "m1", None)})
    init = FromMeasure(measure=cbrkit.sim.graphs.LAP(node_measure=equality))
    func = astar.Astar(node_measure=equality, init=init, partial_mapping=True)

    sims = func.batch_pair_similarities([(x, y)])[0]

    assert func.init_search_state(x, y, sims).node_mapping == {"m0": "n0", "m1": "n1"}
    assert func(x, y).value == 1.0
    assert not func(x, y).exact


def test_astar_does_not_certify_negative_unique_matches() -> None:
    g = graph({"a": 1}, {})
    search = astar.Astar(node_measure=lambda x, y: -1.0, partial_mapping=True)

    assert not search(g, g).exact


def test_pathlength_weight_favors_long_paths() -> None:
    """G9: dividing by the path length factor has to favor long paths."""
    x = graph({"n0": "A", "n1": "B"}, {"e0": ("n0", "n1", None)})
    y = graph({"m0": "A", "m1": "C"}, {"f0": ("m0", "m1", None)})
    func = astar.Astar(
        node_measure=equality, pathlength_weight=2, node_deletion_cost=0.5
    )
    sims = func.batch_pair_similarities([(x, y)])[0]
    root = func.init_search_state(x, y, sims)
    deeper = func.expand(x, y, root, sims)[0]

    root_priority = func.compute_priority(x, y, root, sims)
    deeper_priority = func.compute_priority(x, y, deeper, sims)

    assert root_priority > 0.0
    assert deeper_priority < root_priority


@pytest.mark.parametrize("name", MEASURES)
def test_costs_act_as_weights(name: str) -> None:
    """Costs other than one let the similarity of identical graphs exceed one."""
    g = graph({"n0": "A", "n1": "B"}, {"e0": ("n0", "n1", None)})
    func = measures(
        node_measure=equality, edge_deletion_cost=0.5, node_insertion_cost=2.0
    )[name]

    assert func(g, g).value == pytest.approx(1.0)


@pytest.mark.parametrize("name", MEASURES)
def test_empty_query_is_fully_satisfied(name: str) -> None:
    """G10: two empty graphs used to score zero instead of one."""
    empty = graph({}, {})

    assert MEASURES[name](empty, empty).value == 1.0


def test_vf2_backends_agree() -> None:
    """G11: networkx found induced isomorphisms and dropped parallel edges."""
    rng = random.Random(11)
    matcher: Callable[[Any, Any], bool] = lambda a, b: a == b

    for _ in range(50):
        x, y = random_graph(rng), random_graph(rng)
        networkx = cbrkit.sim.graphs.VF2Networkx(
            node_measure=equality, node_matcher=matcher
        )(x, y)
        rustworkx = cbrkit.sim.graphs.VF2Rustworkx(
            node_measure=equality, node_matcher=matcher
        )(x, y)

        assert networkx.value == pytest.approx(rustworkx.value)


def test_connected_edges_are_ordered() -> None:
    """G12: a set was returned, so the greedy edge cost depended on iteration order."""
    g = graph(
        {"alpha": "A", "beta": "B"},
        {f"e{i}": ("alpha", "beta", None) for i in range(4)},
    )

    assert GraphPart.of(g).incident["alpha"] == list(g.edges.keys())


@pytest.mark.parametrize("backend", ["VF2Networkx", "VF2Rustworkx"])
def test_vf2_ties_are_broken_by_key_order(backend: str) -> None:
    """Ties compared the representation of the mapping, which ranks 10 before 2."""
    x: AnyGraph = from_dict({"nodes": {2: "A", 10: "A"}, "edges": {}, "value": None})
    y = graph({"q": "A"}, {})
    func = getattr(cbrkit.sim.graphs, backend)(node_measure=equality)

    assert dict(func(x, y).mapping) == {"q": 2}


def test_lap_helpers_use_the_edit_costs_of_the_caller() -> None:
    """The heuristic and selection of A* built their matrices from their own default costs."""
    x = graph({"n0": "A", "n1": "B"}, {})
    y = graph({"m0": "A", "m1": "C"}, {})
    func = astar.Astar(node_measure=equality, node_deletion_cost=3.0)
    sims = func.batch_pair_similarities([(x, y)])[0]
    state = func.init_search_state(x, y, sims)
    matrix = build_part_cost_matrix(
        func, GraphPart.of(x), GraphPart.of(y), sims.nodes, sims.edges
    )

    assert matrix[0, 2] == pytest.approx(3.0 / 6.0)
    assert astar.OpenAssignment()(x, y, state, sims, func) == (pytest.approx(3.0))


DETERMINISM_SCRIPT = """
import random
import cbrkit
from tests.test_graph_defects import astar, graph, measures

rng = random.Random(3)
funcs = measures(node_measure=lambda x, y: 1.0 if x[0] == y[0] else 0.5)
funcs["astar_budget"] = astar.Astar(
    node_measure=lambda x, y: 1.0 if x[0] == y[0] else 0.5, max_expansions=3
)
funcs["qap_budget"] = cbrkit.sim.graphs.QAP(
    node_measure=lambda x, y: 1.0 if x[0] == y[0] else 0.5, max_expansions=0
)

for _ in range(10):
    pair = []

    for _ in range(2):
        keys = [str(i) for i in range(rng.randint(2, 5))]
        nodes = {key: rng.choice(["A1", "A2", "B1"]) for key in keys}
        edges = {
            str(i): (rng.choice(keys), rng.choice(keys), None)
            for i in range(rng.randint(1, 5))
        }
        pair.append(graph(nodes, edges))

    for name, func in funcs.items():
        sim = func(*pair)
        print(name, sim.value, sim.exact, sorted(sim.mapping.items()))
"""


def test_results_do_not_depend_on_hash_seed() -> None:
    """Set iteration order depends on the hash seed, which made `greedy` vary."""
    outputs = {
        subprocess.run(
            [sys.executable, "-c", DETERMINISM_SCRIPT],
            env=os.environ | {"PYTHONHASHSEED": str(seed)},
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for seed in range(4)
    }

    assert len(outputs) == 1


def test_lap_explains_attribute_scores() -> None:
    """Node similarities were reduced to floats, which lost the per-attribute scores."""
    x = graph({"n0": {"name": "a", "kind": "t"}, "n1": {"name": "b", "kind": "t"}}, {})
    y = graph({"m0": {"name": "a", "kind": "t"}, "m1": {"name": "z", "kind": "g"}}, {})
    node_measure = cbrkit.sim.AttributeValue(
        attributes={"name": equality, "kind": equality},
        aggregator=cbrkit.sim.Aggregator(),
    )
    func = cbrkit.sim.graphs.LAP(
        node_measure=node_measure,
        node_matcher=lambda a, b: a["kind"] == b["kind"],
    )
    explanation = cbrkit.sim.explain(x, y, func(x, y), func)
    mapping = explanation.graph

    assert explanation.similarity == 0.5 and mapping is not None
    assert [(node.query, node.case) for node in mapping.nodes] == [("m0", "n0")]
    assert {
        name: (item.similarity, item.query, item.contribution)
        for name, item in mapping.nodes[0].attributes.items()
    } == {"name": (1.0, "a", 0.5), "kind": (1.0, "t", 0.5)}
    assert (mapping.unmapped_nodes, mapping.node_coverage) == (["m1"], 0.5)


@pytest.mark.parametrize("name", MEASURES)
def test_measures_batch_node_similarities(name: str) -> None:
    """Node similarities were computed per graph pair, so per case for a case base."""
    calls: list[int] = []

    class NodeMeasure(BatchFunc[Any, float]):
        def batch(self, pairs: Any) -> list[float]:
            calls.append(len(pairs))

            return [equality(x, y) for x, y in pairs]

    node_measure = NodeMeasure()

    g = graph({"n0": "A", "n1": "B"}, {"e0": ("n0", "n1", None)})
    func = measures(node_measure=node_measure)[name]

    assert [sim.value for sim in func.batch([(g, g), (g, g)])] == [1.0, 1.0]
    assert calls == [8]


def test_budgets_return_approximate_results() -> None:
    """Budgets have to cut the search deterministically and flag the result."""
    rng = random.Random(5)
    optimum = cbrkit.sim.graphs.BruteForce(node_measure=equality)
    lap = cbrkit.sim.graphs.LAP(node_measure=equality)
    qap = cbrkit.sim.graphs.QAP(node_measure=equality, max_expansions=0)
    search = astar.Astar(node_measure=equality, partial_mapping=True, max_expansions=1)
    results = []

    for _ in range(25):
        x, y = random_graph(rng), random_graph(rng)
        best = optimum(x, y).value
        qap_sim, astar_sim = qap(x, y), search(x, y)

        assert qap_sim.value >= lap(x, y).value - 1e-9
        assert qap_sim.exact or qap_sim.value <= best + 1e-9
        assert astar_sim.exact or astar_sim.value <= best + 1e-9
        assert is_legal(x, y, astar_sim)
        results += [qap_sim.exact, astar_sim.exact]

    assert not all(results)


def test_search_budgets_need_a_positive_limit() -> None:
    """A budget of zero iterations silently scored every pair 0.0."""
    equality = cbrkit.sim.generic.Equality()

    for cls in (cbrkit.sim.graphs.DFS, cbrkit.sim.graphs.VF2Networkx):
        with pytest.raises(ValueError):
            TypeAdapter(cls).validate_python(
                {"node_measure": equality, "max_iterations": 0}
            )

    with pytest.raises(ValueError):
        TypeAdapter(cbrkit.sim.graphs.DFS).validate_python(
            {"node_measure": equality, "timeout": 0}
        )
