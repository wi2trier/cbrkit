import asyncio
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import pytest
from pydantic import TypeAdapter

import cbrkit
from cbrkit.typing import Batch, Patch, Selection

from .conftest import SearchingRetriever, _custom_numeric_sim


def unwrap[V, S: cbrkit.typing.Float](
    measure: cbrkit.typing.SimFunc[V, S],
) -> cbrkit.sim.Transpose[Sequence[V], V, S]:
    """Runs a measure on the single case of a group."""
    return cbrkit.sim.Transpose(measure=measure, conversion=lambda group: group[0])


def interpolation_relation(case: tuple[float, ...], query: tuple[float, ...]) -> float:
    target = query[0]
    lower, upper = case

    return float(min(lower, upper) <= target <= max(lower, upper))


def _bracket_width(span: float):
    """Local measure: how tightly the pair `x` brackets the singleton query `y`."""

    def relation(x: tuple[float, ...], y: tuple[float, ...]) -> float:
        lower, upper = sorted(x)
        target = y[0]

        if not lower <= target <= upper:
            return 0.0

        return max(0.0, 1.0 - (upper - lower) / span)

    return relation


def extrapolation_relation(case: tuple[float, ...], query: tuple[float, ...]) -> float:
    target = query[0]
    first, second, third = case

    return 1.0 / (1.0 + abs((second - first) - (target - third)))


@pytest.mark.skip(reason="this test is slow on macOS")
def test_retrieve_process_pool(cars_csv_casebase):
    query_name = 42
    casebase = cars_csv_casebase
    executor = ProcessPoolExecutor(2)
    retriever = cbrkit.retrieve.Retriever(
        measure=cbrkit.sim.AttributeValue(
            attributes={
                "price": cbrkit.sim.numbers.Linear(max_distance=100000),
                "year": cbrkit.sim.numbers.Linear(max_distance=50),
                "manufacturer": cbrkit.sim.taxonomy.Taxonomy(
                    taxonomy=cbrkit.sim.taxonomy.load("./data/cars-taxonomy.yaml"),
                    measure=cbrkit.sim.taxonomy.WuPalmer(),
                ),
                "make": cbrkit.sim.strings.Levenshtein(),
                "miles": _custom_numeric_sim,
            },
            aggregator=cbrkit.sim.Aggregator(),
        ),
        parallel=cbrkit.parallel.Parallel(executor=executor, chunksize=5),
    )

    with executor:
        result = cbrkit.cycle.run_query_sync(casebase, casebase[query_name], retriever)

    assert len(result.ranking) == 999


def test_retrieve_dataframe(cars_csv_casebase):
    query_name = 42
    casebase = cars_csv_casebase
    query = casebase[query_name]
    retriever = cbrkit.retrieve.Retriever(
        measure=cbrkit.sim.AttributeValue(
            attributes={
                "price": cbrkit.sim.numbers.Linear(max_distance=100000),
                "year": cbrkit.sim.numbers.Linear(max_distance=50),
                "manufacturer": cbrkit.sim.taxonomy.Taxonomy(
                    taxonomy=cbrkit.sim.taxonomy.load("./data/cars-taxonomy.yaml"),
                    measure=cbrkit.sim.taxonomy.WuPalmer(),
                ),
                "make": cbrkit.sim.strings.Levenshtein(),
                "miles": cbrkit.sim.numbers.Linear(max_distance=1000000),
            },
            aggregator=cbrkit.sim.Aggregator(),
        ),
        limit=5,
    )
    result = cbrkit.cycle.run_query_sync(
        casebase,
        query,
        retriever,
    )

    assert len(casebase) == 999  # csv contains header
    assert len(result.similarities) == 5
    assert len(result.ranking) == 5
    assert len(result.casebase) == 5
    assert result.similarities[query_name].value == 1.0
    assert result.ranking[0] == query_name


def test_retrieve_dataframe_custom_query(cars_csv_casebase, car_query):
    casebase = cars_csv_casebase

    retriever = cbrkit.retrieve.Retriever(
        measure=cbrkit.sim.AttributeValue(
            attributes={
                "price": cbrkit.sim.numbers.Linear(max_distance=100000),
                "year": cbrkit.sim.numbers.Linear(max_distance=50),
                "manufacturer": cbrkit.sim.taxonomy.Taxonomy(
                    taxonomy=cbrkit.sim.taxonomy.load("./data/cars-taxonomy.yaml"),
                    measure=cbrkit.sim.taxonomy.WuPalmer(),
                ),
                "make": cbrkit.sim.strings.Levenshtein(),
                "miles": _custom_numeric_sim,
            },
            aggregator=cbrkit.sim.Aggregator(),
        ),
        limit=5,
    )
    result = cbrkit.cycle.run_query_sync(
        casebase,
        car_query,
        retriever,
    )

    assert len(result.similarities) == 5
    assert len(result.ranking) == 5
    assert len(result.casebase) == 5


def test_retrieve_nested(cars_yaml_casebase):
    query_name = 42
    casebase: Mapping[int, Any] = cars_yaml_casebase
    query = casebase[query_name]
    retriever = cbrkit.retrieve.Retriever(
        measure=cbrkit.sim.AttributeValue(
            attributes={
                "price": cbrkit.sim.numbers.Linear(max_distance=100000),
                "year": cbrkit.sim.numbers.Linear(max_distance=50),
                "model": cbrkit.sim.AttributeValue(
                    attributes={
                        "make": cbrkit.sim.strings.Levenshtein(),
                        "manufacturer": cbrkit.sim.taxonomy.Taxonomy(
                            taxonomy=cbrkit.sim.taxonomy.load(
                                "./data/cars-taxonomy.yaml"
                            ),
                            measure=cbrkit.sim.taxonomy.WuPalmer(),
                        ),
                    }
                ),
            },
            aggregator=cbrkit.sim.Aggregator(),
        ),
        min_similarity=0.5,
    )
    result = cbrkit.cycle.run_query_sync(
        casebase,
        query,
        retriever,
    )

    assert len(casebase) == 999
    assert result.similarities[query_name].value == 1.0
    assert result.ranking[0] == query_name

    model_sim = result.similarities[query_name].similarities["model"]

    assert isinstance(model_sim, cbrkit.model.AttributeValueSim)
    assert model_sim.value == 1.0
    assert model_sim.similarities["make"] == 1.0


def test_retrieve_interpolation_groups() -> None:
    casebase = cbrkit.retrieve.as_groups({"low": 0.0, "middle": 10.0})
    retriever = cbrkit.retrieve.Group(
        retriever=cbrkit.retrieve.Retriever(
            measure=interpolation_relation, min_similarity=1.0
        ),
        size=2,
    )

    result = cbrkit.cycle.run_query_sync(casebase, (4.0,), retriever)

    assert result.ranking == (("low", "middle"),)
    assert result.casebase[("low", "middle")] == (0.0, 10.0)


def test_retrieve_extrapolation_groups() -> None:
    casebase = cbrkit.retrieve.as_groups({"first": 0.0, "second": 2.0, "third": 5.0})
    retriever = cbrkit.retrieve.Group(
        retriever=cbrkit.retrieve.Retriever(
            measure=extrapolation_relation, min_similarity=1.0
        ),
        size=3,
        ordered=True,
    )

    result = cbrkit.cycle.run_query_sync(casebase, (7.0,), retriever)

    assert ("first", "second", "third") in result.ranking
    assert result.similarities[("first", "second", "third")] == 1.0


def test_grouped_similarity_wrappers() -> None:
    metric = cbrkit.sim.numbers.Linear(max_distance=10)
    source_proximity = cbrkit.sim.collections.IsolatedMapping(element_measure=metric)
    prediction_quality = unwrap(metric)

    assert float(source_proximity((0.0, 10.0), (4.0,))) == 0.6
    assert prediction_quality((4.0,), (5.0,)) == 0.9


def test_group_rejects_invalid_size() -> None:
    retriever = cbrkit.retrieve.Group(
        retriever=cbrkit.retrieve.Retriever(measure=lambda x, y: 1.0), size=0
    )

    with pytest.raises(ValueError, match="size must be at least 1"):
        asyncio.run(retriever([Batch(cbrkit.retrieve.as_groups({"case": 1}), (1,))]))


def test_retrieve_groups_mac_fac(cars_csv_casebase, sim_func_simple) -> None:
    """A cheap retriever pre-filters the source cases before the expansion."""
    query = cars_csv_casebase[42]
    singletons = cbrkit.retrieve.as_groups(cars_csv_casebase)

    mac = cbrkit.retrieve.Retriever(measure=unwrap(sim_func_simple), limit=20)
    fac = cbrkit.retrieve.Retriever(
        measure=cbrkit.sim.AttributeValue(
            attributes={
                "price": _bracket_width(100000),
                "year": _bracket_width(50),
            },
            value_getter=lambda group, key: tuple(case[key] for case in group),
        ),
        limit=3,
        min_similarity=0.001,
    )

    steps = cbrkit.cycle.run_sync(
        singletons,
        {"q": (query,)},
        mac,
        cbrkit.retrieve.Group(retriever=fac, size=2),
    ).steps
    first, result = steps[0]["q"], steps[1]["q"]

    assert len(steps) == 2
    assert len(first.ranking) == 20
    assert all(len(key) == 1 for key in first.ranking)
    assert all(len(key) == 2 for key in result.ranking)

    for key in result.ranking:
        lower, upper = (case["price"] for case in result.casebase[key])
        assert min(lower, upper) <= query["price"] <= max(lower, upper)


def test_group_expansion() -> None:
    """Groups are enumerated over the source keys and their cases concatenated."""

    def narrow(group: tuple[float, ...]) -> bool:
        return max(group) - min(group) <= 15.0

    casebase = {"a": 0.0, "b": 10.0, "c": 25.0}

    async def keep_all(
        batches: Sequence[Batch[tuple[str, ...], tuple[float, ...]]], /
    ) -> Sequence[Selection[tuple[str, ...], tuple[float, ...]]]:
        return [Selection(batch.casebase, {}) for batch in batches]

    retriever = cbrkit.retrieve.Group(retriever=keep_all, size=2, filter=narrow)

    results = asyncio.run(
        retriever([Batch(cbrkit.retrieve.as_groups(casebase), (4.0,))])
    )

    assert results[0][0] == {("a", "b"): (0.0, 10.0), ("b", "c"): (10.0, 25.0)}


def test_run_reads_the_current_cases_of_a_storage() -> None:
    storage = cbrkit.indexable.InMemory({0: "a", 1: "b", 2: "c"}, key_type=int)
    retriever = cbrkit.retrieve.Retriever(measure=cbrkit.sim.generic.Equality())

    result = cbrkit.cycle.run_query_sync(storage, "a", retriever)
    assert len(result.casebase) == 3
    assert result.similarities[0] == 1.0

    asyncio.run(
        storage.patch_index(Patch(upsert={3: "d"}, delete=[1, 2], expected=None))
    )
    result = cbrkit.cycle.run_query_sync(storage, "a", retriever)
    assert set(result.casebase) == {0, 3}

    assert cbrkit.cycle.run_query_sync({}, "a", retriever).casebase == {}


def test_combine_retrievers_that_search_their_storages() -> None:
    first = SearchingRetriever({1: "a", 2: "b"})
    second = SearchingRetriever({2: "b", 3: "c"})

    result = cbrkit.cycle.run_query_sync(
        None, "a", cbrkit.retrieve.Blend(retrievers=[first, second], limit=2)
    )

    assert set(result.casebase) == {1, 2}
    assert result.casebase[1] == "a"


def test_blend_and_fuse_keep_the_first_case_of_a_key() -> None:
    first = SearchingRetriever({1: "first"})
    second = SearchingRetriever({1: "second"})

    for retriever in (
        cbrkit.retrieve.Blend(retrievers=[first, second]),
        cbrkit.retrieve.Fuse(retrievers=[first, second]),
    ):
        assert cbrkit.cycle.run_query_sync(None, "x", retriever).casebase == {
            1: "first"
        }


def test_fuse_runs_retrievers_of_any_kind() -> None:
    async def searching(
        batches: Sequence[Batch[int, str]], /
    ) -> Sequence[Selection[int, str]]:
        return [Selection({2: "b", 3: "c"}, {2: 1.0, 3: 0.5}) for _ in batches]

    fused = cbrkit.retrieve.Fuse(
        retrievers=[SearchingRetriever({1: "a", 2: "b"}), searching], k=0, limit=1
    )

    assert cbrkit.cycle.run_query_sync(None, "a", fused).similarities == {2: 1.5}


def test_fuse_queries():
    retriever = cbrkit.retrieve.Retriever(
        measure=cbrkit.sim.numbers.Linear(max_distance=10)
    )
    result = cbrkit.cycle.run_sync(
        {"a": 0, "b": 5, "c": 10}, {"low": 0, "high": 10}, retriever
    )
    fused = cbrkit.retrieve.fuse([r.hits() for r in result.values()], limit=2)

    assert [hit.key for hit in fused] == ["a", "c"]
    assert [hit.score for hit in fused] == [1 / 61 + 1 / 63] * 2


def test_combine_intersection():
    def first(x, y):
        return 1.0 if x == y else 0.0

    combined = cbrkit.retrieve.Blend(
        retrievers=[
            cbrkit.retrieve.Retriever(measure=first, limit=2),
            cbrkit.retrieve.Retriever(measure=first, min_similarity=1),
        ],
        default=None,
    )
    result = cbrkit.cycle.run_query_sync({"a": 1, "b": 2, "c": 3}, 1, combined)

    assert result.similarities == {"a": 1.0}


def test_result_json_keeps_detailed_similarities() -> None:
    similarity = cbrkit.sim.AttributeValue(
        attributes={"a": cbrkit.sim.generic.Equality()}
    )
    result = cbrkit.cycle.run_query_sync(
        {"x": {"a": 1}, "y": {"a": 2}},
        {"a": 1},
        cbrkit.retrieve.Retriever(measure=similarity),
    )
    adapter = TypeAdapter(type(result))
    loaded = adapter.validate_json(adapter.dump_json(result))

    assert loaded.similarities == result.similarities
    assert isinstance(loaded.similarities["x"], cbrkit.model.AttributeValueSim)
    assert float(loaded.similarities["x"]) == 1.0


def test_semantic_embeds_the_cases_of_all_queries_once() -> None:
    calls: list[list[str]] = []

    async def embed(texts: Sequence[str]) -> list[Any]:
        calls.append(list(texts))

        return [[float(len(text)), 1.0] for text in texts]

    casebase = {"a": "x", "b": "xx", "c": "xxx"}
    queries = {1: "x", 2: "xx", 3: "xxx"}
    retriever = cbrkit.retrieve.Retriever(measure=lambda case, query: 1.0, limit=2)
    semantic = cbrkit.retrieve.Semantic(embedder=embed)

    cbrkit.cycle.run_sync(casebase, queries, retriever, semantic)

    assert len(calls) == 1
    assert len(calls[0]) == len(set(calls[0]))


def test_bm25_stopwords_and_unmatched_queries() -> None:
    casebase = {"a": "der rote Wagen", "b": "das blaue Fahrrad"}
    bm25 = cbrkit.retrieve.BM25(language="german", stopwords="german")

    assert cbrkit.cycle.run_query_sync(casebase, "Wagen", bm25).similarities == {
        "a": 1.0,
        "b": 0.0,
    }
    assert set(
        cbrkit.cycle.run_query_sync(casebase, "Hund", bm25).similarities.values()
    ) == {0.0}


def test_distribute_runs_at_most_its_concurrency_of_calls_at_once() -> None:
    running = peak = 0

    async def retriever(
        batches: Sequence[Batch[int, int]],
    ) -> list[Selection[int, int]]:
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.01)
        running -= 1

        return [Selection({}, {}) for _ in batches]

    distribute = cbrkit.retrieve.Distribute(retriever=retriever, concurrency=2)
    asyncio.run(distribute([Batch({}, 0) for _ in range(6)]))

    assert peak == 2


@pytest.mark.parametrize("count", [0, 2])
async def test_wrappers_require_one_selection_per_batch(count: int) -> None:
    async def broken(
        batches: Sequence[Batch[int, int]],
    ) -> list[Selection[int, int]]:
        return [Selection({}, {}) for _ in range(count)]

    for wrapper in (
        cbrkit.retrieve.Distribute(retriever=broken),
        cbrkit.retrieve.Fuse(retrievers=[broken]),
    ):
        with pytest.raises(ValueError):
            await wrapper([Batch({}, 1)])
