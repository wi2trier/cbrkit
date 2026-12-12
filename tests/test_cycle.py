"""Integration tests for cbrkit pipelines and CBR cycles."""

import asyncio
from dataclasses import dataclass, replace

import pytest
from pydantic import TypeAdapter
from pydantic_core import from_json

import cbrkit


def test_simple(cars_csv_casebase, car_query):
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
                "miles": cbrkit.sim.numbers.Linear(max_distance=100000),
            },
            aggregator=cbrkit.sim.Aggregator(),
        ),
        limit=5,
    )

    reuser = cbrkit.reuse.Reuser(
        limit=None,
        adaptation=cbrkit.adapt.AttributeValueAdaptation(
            attributes={
                "price": cbrkit.adapt.numbers.Aggregate(),
                "make": cbrkit.adapt.strings.RegexAdaptation(
                    case_pattern="a[0-9]", query_pattern="a[0-9]", replacement="a4"
                ),
                "manufacturer": cbrkit.adapt.strings.RegexAdaptation(
                    case_pattern="audi",
                    query_pattern="audi",
                    replacement="mercedes-benz",
                ),
                "miles": cbrkit.adapt.numbers.Aggregate(),
            }
        ),
        measure=cbrkit.sim.AttributeValue(
            attributes={
                "price": cbrkit.sim.numbers.Linear(max_distance=100000),
                "year": cbrkit.sim.numbers.Linear(max_distance=50),
                "manufacturer": cbrkit.sim.taxonomy.Taxonomy(
                    taxonomy=cbrkit.sim.taxonomy.load("./data/cars-taxonomy.yaml"),
                    measure=cbrkit.sim.taxonomy.WuPalmer(),
                ),
                "make": cbrkit.sim.strings.Levenshtein(),
                "miles": cbrkit.sim.numbers.Linear(max_distance=100000),
            },
            aggregator=cbrkit.sim.Aggregator(),
        ),
    )

    result = cbrkit.cycle.run_sync(casebase, {"q": car_query}, retriever, reuser)
    retrieval, reuse = (step["q"] for step in result.steps)

    assert len(retrieval.casebase) == len(reuse.casebase) == 5
    assert result["q"] == reuse


def test_multi_query_retrieval(cars_csv_casebase):
    """Test run with multiple queries simultaneously."""
    casebase = cars_csv_casebase
    query_keys = [10, 42]
    queries = {key: casebase[key] for key in query_keys}

    retriever = cbrkit.retrieve.Retriever(
        measure=cbrkit.sim.AttributeValue(
            attributes={
                "price": cbrkit.sim.numbers.Linear(max_distance=100000),
                "year": cbrkit.sim.numbers.Linear(max_distance=50),
                "miles": cbrkit.sim.numbers.Linear(max_distance=1000000),
            },
            aggregator=cbrkit.sim.Aggregator(),
        ),
        limit=5,
    )

    result = cbrkit.cycle.run_sync(casebase, queries, retriever)

    # Both query results should exist
    assert set(result) == set(query_keys)

    # Each query should rank itself first (perfect self-similarity)
    for key in query_keys:
        query_result = result[key]
        assert len(query_result.casebase) == 5
        assert query_result.ranking[0] == key
        assert float(query_result.similarities[key]) == 1.0


def test_multi_step_retrieval(cars_csv_casebase, car_query):
    """Test chaining two retrievers (MAC/FAC pattern)."""
    casebase = cars_csv_casebase

    # Coarse retriever: fast filter to top 50
    coarse_retriever = cbrkit.retrieve.Retriever(
        measure=cbrkit.sim.AttributeValue(
            attributes={
                "price": cbrkit.sim.numbers.Linear(max_distance=100000),
                "year": cbrkit.sim.numbers.Linear(max_distance=50),
            },
            aggregator=cbrkit.sim.Aggregator(),
        ),
        limit=50,
    )

    # Fine retriever: detailed comparison on top 5
    fine_retriever = cbrkit.retrieve.Retriever(
        measure=cbrkit.sim.AttributeValue(
            attributes={
                "price": cbrkit.sim.numbers.Linear(max_distance=100000),
                "year": cbrkit.sim.numbers.Linear(max_distance=50),
                "miles": cbrkit.sim.numbers.Linear(max_distance=1000000),
            },
            aggregator=cbrkit.sim.Aggregator(),
        ),
        limit=5,
    )

    result = cbrkit.cycle.run_sync(
        casebase, {"q": car_query}, coarse_retriever, fine_retriever
    )

    assert len(result.steps) == 2
    assert len(result.steps[0]["q"].casebase) == 50
    assert len(result["q"].casebase) == 5


def test_reuse_retrieved_cases(cars_csv_casebase, car_query):
    """A reuser applies to the cases of an earlier retrieval."""
    casebase = cars_csv_casebase

    retriever = cbrkit.retrieve.Retriever(
        measure=cbrkit.sim.AttributeValue(
            attributes={
                "price": cbrkit.sim.numbers.Linear(max_distance=100000),
                "year": cbrkit.sim.numbers.Linear(max_distance=50),
                "miles": cbrkit.sim.numbers.Linear(max_distance=1000000),
            },
            aggregator=cbrkit.sim.Aggregator(),
        ),
        limit=5,
    )

    retrieval_result = cbrkit.cycle.run_query_sync(casebase, car_query, retriever)
    assert len(retrieval_result.casebase) == 5

    reuser = cbrkit.reuse.Reuser(
        limit=None,
        adaptation=cbrkit.adapt.AttributeValueAdaptation(
            attributes={
                "price": cbrkit.adapt.numbers.Aggregate(),
                "miles": cbrkit.adapt.numbers.Aggregate(),
            }
        ),
        measure=cbrkit.sim.AttributeValue(
            attributes={
                "price": cbrkit.sim.numbers.Linear(max_distance=100000),
                "year": cbrkit.sim.numbers.Linear(max_distance=50),
                "miles": cbrkit.sim.numbers.Linear(max_distance=1000000),
            },
            aggregator=cbrkit.sim.Aggregator(),
        ),
    )

    reuse_result = cbrkit.cycle.run_query_sync(
        retrieval_result.casebase, retrieval_result.query, reuser
    )

    assert len(reuse_result.casebase) == 5

    # Reuse result should have valid similarities for all cases
    for score in reuse_result.similarities.values():
        assert 0.0 <= float(score) <= 1.0


def test_full_cycle_all_phases(medium_casebase, simple_query, sim_func_simple):
    """Test full 4-phase CBR cycle where all phases do meaningful work."""
    casebase = dict(medium_casebase)

    retriever = cbrkit.retrieve.Retriever(measure=sim_func_simple, limit=2)

    reuser = cbrkit.reuse.Reuser(
        limit=None,
        adaptation=cbrkit.adapt.AttributeValueAdaptation(
            attributes={
                "price": cbrkit.adapt.numbers.Aggregate(),
            }
        ),
        measure=sim_func_simple,
    )

    reviser = cbrkit.revise.Reviser(measure=sim_func_simple)

    storage = cbrkit.indexable.InMemory(casebase, key_type=int)
    retainer = cbrkit.retain.Retainer(measure=sim_func_simple)

    result = cbrkit.cycle.run_sync(
        storage,
        {"q": simple_query},
        retriever,
        reuser,
        reviser,
    )
    changes = asyncio.run(
        cbrkit.model.replan(
            retainer.plan,
            storage,
            [cbrkit.typing.Batch(result["q"].casebase, result["q"].query)],
        )
    )

    # The phases of the cycle produced non-empty casebases, and retain stored the solutions
    assert len(result.steps) == 3
    assert all(step["q"].casebase for step in result.steps)
    assert result.duration > 0
    assert [change.op for change in changes.items] == ["add", "add"]
    assert len(asyncio.run(storage.get_index())) == len(casebase) + 2


def test_eval_retrieval_integration(cars_csv_casebase):
    """Test cbrkit.eval on real retrieval results."""
    casebase = cars_csv_casebase
    query_keys = [10, 42]
    queries = {key: casebase[key] for key in query_keys}

    retriever = cbrkit.retrieve.Retriever(
        measure=cbrkit.sim.AttributeValue(
            attributes={
                "price": cbrkit.sim.numbers.Linear(max_distance=100000),
                "year": cbrkit.sim.numbers.Linear(max_distance=50),
                "miles": cbrkit.sim.numbers.Linear(max_distance=1000000),
            },
            aggregator=cbrkit.sim.Aggregator(),
        ),
        limit=10,
    )

    result = cbrkit.cycle.run_sync(casebase, queries, retriever)

    # Generate qrels from the result itself (self-evaluation)
    qrels = cbrkit.eval.to_qrels(result, max_qrel=5)
    metrics = cbrkit.eval.evaluate(
        qrels,
        result,
        metrics=[
            cbrkit.eval.Metric(name="correctness"),
            cbrkit.eval.Metric(name="completeness"),
        ],
    )

    assert isinstance(metrics[cbrkit.eval.Metric(name="correctness")], float)
    assert isinstance(metrics[cbrkit.eval.Metric(name="completeness")], float)


def test_retrieve_combine_weighted(cars_csv_casebase, car_query):
    """Test cbrkit.retrieve.Blend with two different similarity functions."""
    casebase = cars_csv_casebase

    retriever_price = cbrkit.retrieve.Retriever(
        measure=cbrkit.sim.AttributeValue(
            attributes={
                "price": cbrkit.sim.numbers.Linear(max_distance=100000),
            },
        ),
        limit=20,
    )

    retriever_year = cbrkit.retrieve.Retriever(
        measure=cbrkit.sim.AttributeValue(
            attributes={
                "year": cbrkit.sim.numbers.Linear(max_distance=50),
            },
        ),
        limit=20,
    )

    combined = cbrkit.retrieve.Blend(
        retrievers=[retriever_price, retriever_year],
        aggregator=cbrkit.sim.Aggregator(weights={0: 2, 1: 1}),
    )

    result = cbrkit.cycle.run_query_sync(casebase, car_query, combined)

    # A default similarity keeps the cases from both retrievers
    assert len(result.casebase) > 0
    # All combined scores should be valid floats
    for score in result.similarities.values():
        assert 0.0 <= float(score) <= 1.0


def test_metadata_follows_the_families_in_scope() -> None:
    @cbrkit.schema.serializable
    @dataclass(slots=True, frozen=True, kw_only=True)
    class Prefix:
        """Whether the case starts with the query."""

        def __call__(self, x: str, y: str) -> float:
            return float(x.startswith(y))

    retriever = cbrkit.retrieve.Retriever(measure=Prefix())
    serialized = {
        "kind": "retriever",
        "limit": None,
        "min_similarity": None,
        "normalize_scores": False,
        "measure": {"kind": "prefix"},
    }

    assert cbrkit.schema.get_metadata(retriever) != serialized

    with cbrkit.schema.using(cbrkit.schema.Family("measure", (Prefix,))):
        assert cbrkit.schema.get_metadata(retriever) == serialized


def test_a_result_needs_a_step() -> None:
    with pytest.raises(ValueError, match="at least one"):
        cbrkit.model.Result(steps=(), duration=0.0)


def test_cycle_refuses_what_it_cannot_run() -> None:
    retriever = cbrkit.retrieve.Retriever(measure=cbrkit.sim.generic.Equality())

    with pytest.raises(TypeError, match="not a function"):
        cbrkit.cycle.run_query_sync({"a": 1}, 1, from_json('"retain"'))

    async def inside() -> None:
        with pytest.raises(RuntimeError, match="Already running"):
            cbrkit.cycle.run_query_sync({"a": 1}, 1, retriever)

    asyncio.run(inside())


def test_query_result_follows_its_similarities() -> None:
    result = cbrkit.model.QueryResult(
        query=1, casebase={"a": 1, "b": 2}, similarities={"a": 0.1, "b": 0.9}
    )
    copied = replace(result, similarities={"a": 0.9, "b": 0.1})
    adapter = TypeAdapter(type(result))

    assert result.ranking == ("b", "a") and copied.ranking == ("a", "b")
    assert [hit.key for hit in copied.hits(1)] == ["a"]
    assert adapter.validate_json(adapter.dump_json(result)) == result

    with pytest.raises(ValueError, match="not kept"):
        cbrkit.model.QueryResult(
            query=1, casebase={"a": 1}, similarities={"a": 1.0, "b": 0.0}
        )

    with pytest.raises(ValueError, match="Unexpected keyword"):
        adapter.validate_python(
            {"query": 1, "casebase": {}, "similarities": {}, "limit": 1}
        )


def test_changes_round_trip_and_apply_once() -> None:
    changes = cbrkit.model.Changes[int, str](
        items=(cbrkit.typing.Add(value="c", reason="new", related=(1,)),)
    )
    storage = cbrkit.indexable.InMemory({0: "a"}, key_type=int)
    applied = asyncio.run(cbrkit.model.apply(storage, changes, None))

    assert type(applied).model_validate_json(applied.model_dump_json()) == applied

    with pytest.raises(ValueError, match="applied already"):
        asyncio.run(cbrkit.model.apply(storage, applied, None))


def test_run_refuses_a_non_function_before_any_function_runs():
    calls = []

    async def retriever(batches):
        calls.append(batches)

        return []

    with pytest.raises(TypeError, match="not a function"):
        cbrkit.cycle.run_query_sync({0: "a"}, "a", retriever, from_json('"retain"'))

    assert calls == []
