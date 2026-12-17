"""The CBR system built from a specification, without any network."""

import asyncio
import io
import itertools
from collections.abc import Collection, Sequence
from concurrent.futures import Executor
from dataclasses import FrozenInstanceError, dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated, Any, ClassVar
from unittest.mock import Mock
from uuid import UUID

import numpy as np
import polars as pl
import pytest
from pydantic import TypeAdapter, ValidationError
from pydantic_core import to_json

import cbrkit
from cbrkit import spec
from cbrkit.indexable import Dense
from cbrkit.indexable._retriever import VectorStorageRetriever
from cbrkit.schema import Family, using
from cbrkit.system import Description, Outcome, System, operations
from cbrkit.system._describe import describe

CASES = {
    0: {"price": 10.0, "fuel": "petrol"},
    1: {"price": 20.0, "fuel": "diesel"},
    2: {"price": 40.0, "fuel": "petrol"},
}


def config(**sections) -> spec.Config:
    return spec.infer(CASES, cbrkit.io.Source(format="csv")).model_copy(update=sections)


MEASURE = config().measure


def test_retrieve_reuse_and_revise():
    system = System.from_config(
        config(
            reuse=cbrkit.reuse.Reuser(
                adaptation=cbrkit.adapt.AttributeValueAdaptation(
                    attributes={"price": cbrkit.adapt.generic.Null(target="query")}
                ),
                measure=MEASURE,
            ),
            revise=cbrkit.revise.Reviser(measure=MEASURE, min_similarity=0.9),
        ),
        cbrkit.indexable.InMemory(CASES, key_type=int),
    )
    query = {"price": 18.0, "fuel": "diesel"}

    retrieved = asyncio.run(system.retrieve(query, limit=2))
    reused = asyncio.run(system.reuse(query, limit=1))
    revised = asyncio.run(system.revise(query, [CASES[1], CASES[2]]))
    explained = asyncio.run(system.retrieve(query, limit=1, explain=True))
    keyed = asyncio.run(system.reuse(key=1, limit=1, explain=True))

    assert [hit.key for hit in retrieved.hits] == [1, 0]
    assert reused.hits[0].value["price"] == 18.0
    assert keyed.hits[0].key == 0 and keyed.hits[0].explanation is not None
    assert [hit.key for hit in revised.hits] == [0]
    explanation = explained.hits[0].explanation
    assert explanation is not None and set(explanation.attributes) == {"price", "fuel"}


def test_outcomes_dump_graphs_and_frozendicts_as_json():
    graph = cbrkit.model.graph.from_dict({"nodes": {"a": {"name": "x"}}, "edges": {}})
    cases = {"g": graph}
    system = System.from_config(
        spec.infer(cases, cbrkit.io.Source(format="json", graphs=True)),
        cbrkit.indexable.InMemory(cases, key_type=str),
    )
    outcome = asyncio.run(system.retrieve(graph, explain=True))
    hit = outcome.model_dump(mode="json")["hits"][0]
    record = cbrkit.model.Hit(
        key=0, value={"a": cbrkit.helpers.frozendict(b=1)}, score=1.0
    )

    assert hit["value"] == {
        "version": 1,
        "nodes": {"a": {"name": "x"}},
        "edges": {},
        "value": None,
    }
    assert TypeAdapter(type(record)).dump_python(record, mode="json")["value"] == {
        "a": {"b": 1}
    }


def test_unbound_names_fail_on_construction():
    judge = cbrkit.sim.llm.Critique(
        model=cbrkit.sim.llm.LanguageModel("judge"), instructions="Judge."
    )

    with pytest.raises(cbrkit.errors.Unbound, match="LanguageModel 'judge'"):
        System.from_config(
            config(revise=cbrkit.revise.Reviser(measure=judge)),
            cbrkit.indexable.InMemory(CASES, key_type=int),
        )


def test_load_binds_the_functions_of_the_host(tmp_path):
    path = tmp_path / "cases.csv"
    judge = cbrkit.sim.llm.Critique(
        model=cbrkit.sim.llm.LanguageModel("judge"), instructions="Judge."
    )

    async def host[T](batch: Sequence[str], response_type: type[T], /) -> Sequence[T]:
        return []

    cbrkit.io.save(path, cbrkit.io.Source(format="csv"), CASES)
    spec.write(
        cbrkit.io.companion(path, "sidecar"),
        config(revise=cbrkit.revise.Reviser(measure=judge)),
    )
    system = System.from_path(path, models={"judge": host})

    reviser = system.reviser
    assert isinstance(reviser, cbrkit.revise.Reviser)
    assert isinstance(reviser.measure, cbrkit.sim.llm.Critique)
    assert isinstance(reviser.measure.model, cbrkit.sim.llm.LanguageModel)
    assert reviser.measure.model.func is host


def test_retain_and_maintain(tmp_path):
    path = tmp_path / "cases.csv"
    cbrkit.io.save(path, cbrkit.io.Source(format="csv"), CASES)
    spec.write(cbrkit.io.companion(path, "sidecar"), config())

    spec.write(cbrkit.io.companion(path, "sidecar"), config(retain=None))
    off = asyncio.run(
        System.from_path(path).retain({"price": 15.0}, [{"price": 15.0, "fuel": "gas"}])
    )

    assert off.changes is not None and not off.changes.items

    spec.write(
        cbrkit.io.companion(path, "sidecar"),
        config(
            retain=cbrkit.retain.Retainer(measure=MEASURE),
            maintain=cbrkit.maintain.Maintainer(measure=MEASURE, competence=0.9),
        ),
    )
    system = System.from_path(path)
    solutions = [{"price": 15.0, "fuel": "gas"}, {"price": 400.0, "fuel": "gas"}]
    dry = asyncio.run(system.retain({"price": 15.0}, solutions, dry_run=True))
    stored = asyncio.run(system.retain({"price": 15.0}, solutions))

    assert dry.changes is not None and not dry.changes.applied and not dry.hits
    assert [(c.op, c.rule) for c in dry.changes.items] == [("add", "solution")] * 2
    assert stored.changes is not None and stored.changes.applied
    assert [c.key for c in stored.changes.items] == [3, 4]
    assert asyncio.run(System.from_path(path).storage.get_index())[3] == {
        "price": 15.0,
        "fuel": "gas",
    }

    maintained = asyncio.run(system.maintain(dry_run=True))
    assert maintained.changes is not None and len(maintained.changes.reviews) == 5


def test_a_folder_is_read_only_and_offers_no_writes(tmp_path):
    source = cbrkit.io.Source(format="json", folder=True)
    cbrkit.io.save(tmp_path / "cases", source, {"a.json": {"price": 1.0}})
    folder = tmp_path / "cases"
    spec.write(
        cbrkit.io.companion(folder, "sidecar"),
        config(
            source=source,
            retain=cbrkit.retain.Retainer(measure=MEASURE),
            maintain=cbrkit.maintain.Maintainer(measure=MEASURE, competence=0.9),
        ),
    )
    system = System.from_path(folder)

    assert not system.writable
    assert {op.name for op in operations(system)}.isdisjoint({"retain", "maintain"})

    with pytest.raises(cbrkit.errors.Refused, match="read-only"):
        asyncio.run(system.retain({"price": 1.0}, [{"price": 2.0}]))


def test_language_models_of_the_providers_adapt_and_critique():
    prompts: list[str] = []

    async def model[T](batch: Sequence[str], response_type: type[T], /) -> Sequence[T]:
        prompts.extend(batch)
        response = (
            {"score": 0.8, "issues": ["used"]}
            if response_type is cbrkit.sim.llm.Judgement
            else {"price": 19.0, "fuel": "gas"}
        )

        return [TypeAdapter(response_type).validate_python(response) for _ in batch]

    system = System.from_config(
        config(
            reuse=cbrkit.reuse.Reuser(
                adaptation=cbrkit.adapt.llm.Rewrite(
                    model=cbrkit.sim.llm.LanguageModel("writer"),
                    instructions="Match the price.",
                    attributes=["price"],
                ),
                measure=MEASURE,
            ),
            revise=cbrkit.revise.Reviser(
                measure=cbrkit.sim.llm.Critique(
                    model=cbrkit.sim.llm.LanguageModel("judge"),
                    instructions="Judge the offer.",
                )
            ),
            providers=spec.Providers(models={"judge": "test:judge"}),
        ),
        cbrkit.indexable.InMemory(CASES, key_type=int),
        models={"writer": model, "judge": model},
    )
    outcome = asyncio.run(system.cycle({"price": 18.0, "fuel": "diesel"}, limit=1))
    hit = outcome.hits[0]

    assert hit.value == {"price": 19.0, "fuel": "diesel"}
    assert hit.score == cbrkit.model.CritiqueSim(
        value=0.8, issues=("used",), model="judge"
    )
    assert prompts[0].startswith("Match the price.")


def test_providers_bind_pydantic_ai_unless_the_host_passes_a_function():
    pytest.importorskip("pydantic_ai")
    rewrite = cbrkit.adapt.llm.Rewrite(
        model=cbrkit.sim.llm.LanguageModel("a"), instructions="Rewrite."
    )
    critique = cbrkit.sim.llm.Critique(
        model=cbrkit.sim.llm.LanguageModel("b"), instructions="Judge."
    )
    unbound = config(
        reuse=cbrkit.reuse.Reuser(adaptation=rewrite, measure=MEASURE),
        revise=cbrkit.revise.Reviser(measure=critique),
        providers=spec.Providers(models={"a": "test:a", "b": "test:b"}),
    )
    host = cbrkit.sim.llm.PydanticAI("test")
    bound = spec.bind(unbound, *spec.providers(unbound, models={"b": host}))

    with pytest.raises(cbrkit.errors.Unbound):
        spec.bind(unbound, models={"b": host})

    assert bound.reuse is not None and bound.revise is not None
    rewrite, critique = bound.reuse.adaptation, bound.revise.measure
    assert isinstance(rewrite, cbrkit.adapt.llm.Rewrite)
    assert isinstance(critique, cbrkit.sim.llm.Critique)
    assert isinstance(rewrite.model, cbrkit.sim.llm.LanguageModel)
    assert isinstance(critique.model, cbrkit.sim.llm.LanguageModel)
    assert rewrite.model.func == cbrkit.sim.llm.PydanticAI("test:a")
    assert critique.model.func is host


def test_operations_are_pydantic_ai_tools():
    toolset = pytest.importorskip("pydantic_ai").FunctionToolset(
        [
            o.function
            for o in operations(
                System.from_config(
                    config(), cbrkit.indexable.InMemory(CASES, key_type=int)
                )
            )
        ]
    )
    schema = toolset.tools["retrieve"].function_schema.json_schema

    assert set(toolset.tools) == {"describe", "retrieve", "reuse", "retain", "cycle"}
    assert schema["properties"]["limit"]["anyOf"][0]["maximum"] == 100


def test_describe_lists_the_attributes_with_their_values_and_ranges():
    cases = dict(
        enumerate(
            {"price": p, "fuel": f} for p, f in [(1.0, "petrol"), (2.0, "diesel")] * 2
        )
    )
    system = System.from_config(
        spec.infer(cases, cbrkit.io.Source(format="json")),
        cbrkit.indexable.InMemory(cases, key_type=int),
    )
    describe = next(op for op in operations(system) if op.name == "describe")
    description = Description.model_validate(asyncio.run(describe.run({})))
    attributes = {attribute.name: attribute for attribute in description.attributes}

    assert (description.count, description.graphs, description.limit) == (4, False, 100)
    assert set(attributes) == {"price", "fuel"}
    assert attributes["price"].measure["kind"] == "linear"
    assert attributes["price"].weight == 1
    assert attributes["fuel"].values == ["diesel", "petrol"]
    assert attributes["price"].bounds == (1.0, 2.0)
    assert describe.effect == "read"


def test_queries_leave_out_blank_attributes_and_refuse_unknown_or_empty_ones():
    system = System.from_config(
        config(), cbrkit.indexable.InMemory(CASES, key_type=int)
    )
    hits = asyncio.run(
        system.retrieve({"price": 18.0, "fuel": " ", "x": None}, limit=1)
    )

    assert [hit.key for hit in hits.hits] == [1]
    assert asyncio.run(system.retrieve(key=1, limit=1)).hits[0].key in (0, 2)

    with pytest.raises(
        cbrkit.errors.Refused, match="unknown attributes colour.*describe"
    ):
        asyncio.run(system.retrieve({"colour": "red"}))

    for query in ({}, {"fuel": " ", "price": None}):
        with pytest.raises(cbrkit.errors.Refused, match="no attribute.*describe"):
            asyncio.run(system.retrieve(query))


def test_graph_queries_stay_within_the_node_pair_budget():
    graphs = {
        key: cbrkit.model.graph.from_dict({"nodes": {"x": {"v": 1.0}, "y": {"v": 2.0}}})
        for key in ("a", "b")
    }
    config = spec.infer(graphs, cbrkit.io.Source(format="json", graphs=True))
    system = System.from_config(
        config.model_copy(update={"limits": spec.Limits(max_node_pairs=6)}),
        cbrkit.indexable.InMemory(graphs, key_type=str),
    )

    assert [hit.key for hit in asyncio.run(system.retrieve(key="a")).hits] == ["b"]

    with pytest.raises(cbrkit.errors.Refused, match="node pairs"):
        asyncio.run(system.retrieve(graphs["a"]))

    with pytest.raises(cbrkit.errors.Refused, match="node pairs"):
        asyncio.run(system.cycle(graphs["a"]))


@pytest.mark.parametrize("reuse", [False, True])
def test_the_cycle_retains_what_reuse_proposes(reuse: bool):
    reuser = cbrkit.reuse.Reuser(
        adaptation=cbrkit.adapt.AttributeValueAdaptation(
            attributes={"price": cbrkit.adapt.generic.Null(target="query")}
        ),
        measure=MEASURE,
    )
    storage = cbrkit.indexable.InMemory(CASES, key_type=int)
    system = System.from_config(
        config(
            retain=cbrkit.retain.Retainer(measure=MEASURE),
            reuse=reuser if reuse else None,
        ),
        storage,
    )
    cycle = next(op for op in operations(system) if op.name == "cycle")

    outcome = asyncio.run(
        system.cycle({"price": 18.0, "fuel": "diesel"}, limit=2, explain=True)
    )
    stored = asyncio.run(storage.get_index())
    explanation = outcome.hits[0].explanation

    assert cycle.effect == ("write" if reuse else "read")
    # Reuse proposes one solution, the best adapted case.
    assert [hit.key for hit in outcome.hits] == ([1] if reuse else [1, 0])
    assert explanation is not None and set(explanation.attributes) == {"price", "fuel"}
    assert (outcome.changes is not None) is reuse
    assert len(stored) == len(CASES) + reuse
    assert not reuse or stored[3] == {"price": 18.0, "fuel": "diesel"}


def test_the_cycle_retains_no_case_that_reuse_left_unchanged():
    storage = cbrkit.indexable.InMemory(CASES, key_type=int)
    system = System.from_config(config(), storage)

    outcome = asyncio.run(system.cycle({"price": 18.0, "fuel": "diesel"}))

    assert [hit.key for hit in outcome.hits] == [1]
    assert outcome.changes is not None and not outcome.changes.items
    assert asyncio.run(storage.get_index()) == CASES


def test_revise_needs_its_own_measure():
    data = config().model_dump(mode="json") | {"revise": {"min_similarity": 0.5}}

    with pytest.raises(ValueError, match="measure"):
        spec.Config.model_validate(data)


def test_load_bounds_and_caches_the_case_base():
    texts = [" ".join([word] * 12) for word in ("red", "green", "blue")]
    files = {"cars.json": to_json([{"text": text} for text in texts])}
    embedded: list[str] = []

    async def embed(batch: Sequence[str]):
        embedded.extend(batch)

        return [np.array([float(len(text)), 1.0]) for text in batch]

    query = {"text": " ".join(["gold"] * 12)}
    cache = cbrkit.system.CaseBaseCache()

    def build(**bounds):
        limits = spec.Limits(**bounds)
        loaded = cbrkit.system.load(
            files, limits=limits, embedder="e", cache=cache, key="cars"
        )

        return System.from_loaded(loaded, {"e": embed}, limits=limits)

    first = asyncio.run(build().retrieve(query, limit=1))

    def unread() -> dict[str, bytes]:
        raise AssertionError("the cache holds the case base")

    cached = System.from_loaded(
        cbrkit.system.load(unread, embedder="e", cache=cache, key="cars"), {"e": embed}
    )
    asyncio.run(build(max_limit=1).retrieve(query))

    assert len(first.hits) == 1 and len(asyncio.run(cached.storage.get_index())) == 3
    # the cases of the cached case base are embedded once, however many systems serve them
    assert all(embedded.count(text) == 1 for text in texts)

    system = build(max_limit=2)

    assert system.limits.max_limit == 2
    assert len(asyncio.run(system.retrieve(query)).hits) == 2

    with pytest.raises(cbrkit.errors.Refused, match="larger"):
        cbrkit.system.load(files, limits=spec.Limits(max_bytes=10))

    # a cache hit is bounded by the limits as well
    with pytest.raises(cbrkit.errors.Refused, match="larger"):
        build(max_bytes=10)

    with pytest.raises(cbrkit.errors.Refused, match="more than 2 cases"):
        build(max_cases=2)

    with pytest.raises(cbrkit.errors.Refused):
        cbrkit.system.load(files, limits=spec.Limits(max_cases=1))


async def test_loaded_description_follows_the_current_snapshot() -> None:
    loaded = cbrkit.system.load({"cars.json": b'[{"price": 1}, {"price": 9}]'})
    system = System.from_loaded(loaded)
    original = await system.describe()
    await system.forget(lambda case: case["price"] > 5, "obsolete")
    current = await system.describe()

    assert current.count == 1
    assert current.attributes[0].bounds == (1, 1)
    assert await System.from_loaded(loaded).describe() is original


def test_loaded_embeddings_belong_to_their_embedder():
    loaded = cbrkit.system.load({"cars.json": b'[{"text": "red red red red red red"}]'})

    async def first(batch: Sequence[str]):
        return [np.zeros(2) for _ in batch]

    async def second(batch: Sequence[str]):
        return [np.ones(2) for _ in batch]

    store = loaded.embedding_store("e", first)

    assert loaded.embedding_store("e", first) is store
    assert loaded.embedding_store("e", second) is not store


def test_only_workbooks_use_the_decoder_executor() -> None:
    executor = Mock(spec=Executor)
    executor.submit.side_effect = TimeoutError
    cbrkit.system.load({"cars.csv": b"price\n1\n2\n"}, executor=executor)

    with pytest.raises(TimeoutError):
        cbrkit.system.load({"cars.XLSX": b"workbook"}, executor=executor)

    executor.submit.assert_called_once()


def test_a_cached_table_meets_the_limits_of_its_files():
    # long decimals take more bytes in the file than in the decoded table
    files = {"cars.csv": b"price\n" + b"1.2345678901234\n" * 10}
    cache = cbrkit.system.CaseBaseCache()
    loaded = cbrkit.system.load(files, cache=cache, key="cars")
    limits = spec.Limits(max_bytes=len(files["cars.csv"]) - 1)

    assert loaded.size == len(files["cars.csv"])

    with pytest.raises(cbrkit.errors.Refused, match="larger"):
        cbrkit.system.load(files, cache=cache, key="cars", limits=limits)


def test_cached_packed_table_meets_decoded_size_limit():
    buffer = io.BytesIO()
    pl.DataFrame({"price": list(range(100))}).write_parquet(buffer)
    files = {"cars.parquet": buffer.getvalue()}
    cache = cbrkit.system.CaseBaseCache()
    loaded = cbrkit.system.load(files, cache=cache, key="cars")
    limits = spec.Limits(max_bytes=loaded.size - 1)

    assert loaded.size == cbrkit.io.decoded_size("cars.parquet", files["cars.parquet"])
    assert loaded.size > len(files["cars.parquet"])

    with pytest.raises(cbrkit.errors.Refused, match="larger"):
        cbrkit.system.load(files, limits=limits)

    with pytest.raises(cbrkit.errors.Refused, match="larger"):
        cbrkit.system.load(files, cache=cache, key="cars", limits=limits)


def test_loaded_keeps_cases_for_the_cache():
    files = {
        "cars.json": b'[{"fuel": "petrol"}, {"fuel": "diesel"}, {"fuel": "petrol"}]'
    }
    cache = cbrkit.system.CaseBaseCache()
    loaded = cbrkit.system.load(files, cache=cache, key="cars")

    assert cbrkit.system.load(files, cache=cache, key="cars") is loaded
    assert len(loaded.cases) == 3
    # the systems of a loaded case base share its cases and the models of their operations
    assert asyncio.run(System.from_loaded(loaded).storage.get_index()) is loaded.cases
    assert (
        operations(System.from_loaded(loaded))[1].request
        is operations(System.from_loaded(loaded))[1].request
    )


async def test_operation_schemas_share_the_measure_key_type_and_limit() -> None:
    shared = config()
    storage = cbrkit.indexable.InMemory({0: CASES[0]}, key_type=int)
    other = cbrkit.indexable.InMemory({1: CASES[1]}, key_type=int)
    first = operations(System.from_config(shared, storage))[1]
    second = operations(System.from_config(shared, other))[1]

    assert first.request is second.request
    assert first.returns is second.returns

    for operation, key in ((first, 0), (second, 1)):
        outcome = await operation.function(query=CASES[0])

        assert isinstance(outcome, Outcome) and outcome.hits[0].key == key

    for system in (
        System.from_config(config(), storage),
        System.from_config(shared, storage, limits=spec.Limits(max_limit=1)),
        System.from_config(shared, cbrkit.indexable.InMemory(key_type=str)),
    ):
        assert operations(system)[1].request is not first.request


def test_operation_schemas_respect_scoped_value_types() -> None:
    class Typed(cbrkit.sim.generic.Equality):
        value_type: ClassVar = Annotated[
            Any, Family("pooling", (cbrkit.sim.pooling.Mean,), register=False)
        ]

    measure = Typed()
    system = System(
        config=config(measure=measure),
        storage=cbrkit.indexable.InMemory(key_type=int),
        retriever=cbrkit.retrieve.Retriever(measure=measure),
    )
    plain = operations(system)[1].request
    query = {"query": {"kind": "max"}}

    with pytest.raises(ValidationError):
        plain.model_validate(query)

    with using(Family("pooling", (cbrkit.sim.pooling.Max,), register=False)):
        operations(system)[1].request.model_validate(query)

    assert operations(system)[1].request is plain


def test_planned_changes_are_applied_as_planned_unless_the_cases_changed():
    storage = cbrkit.indexable.InMemory({**CASES, 3: CASES[0]}, key_type=int)
    system = replace(
        System.from_config(config(), storage),
        maintainer=cbrkit.maintain.Maintainer(measure=MEASURE, duplicate=0.95),
    )
    plan = asyncio.run(system.plan_maintain())
    # another writer adds a duplicate while a person reviews the planned changes
    asyncio.run(
        storage.patch_index(cbrkit.typing.Patch(insert={4: CASES[2]}, expected=None))
    )

    with pytest.raises(cbrkit.errors.Conflict):
        asyncio.run(system.apply(plan))

    plan = asyncio.run(system.plan_maintain())
    applied = asyncio.run(system.apply(plan))

    assert applied.changes is not None and applied.changes.applied
    assert applied.changes.items == plan.changes.items

    with pytest.raises(ValueError, match="applied already"):
        asyncio.run(system.apply(plan))


async def test_automatic_writes_recompute_changes_after_a_conflict() -> None:
    class Concurrent(cbrkit.indexable.InMemory[int, str]):
        async def patch_index(
            self, patch: cbrkit.typing.Patch[int, str], /
        ) -> Sequence[int]:
            if patch.expected == {0: "a"}:
                await super().patch_index(cbrkit.typing.Patch(add=["b"], expected=None))

            return await super().patch_index(patch)

    system = System(
        storage=Concurrent({0: "a"}, key_type=int),
        retriever=cbrkit.retrieve.Retriever(measure=cbrkit.sim.generic.Equality()),
    )
    changes = (await system.forget(bool, reason="Expired")).changes

    assert changes is not None and changes.applied
    assert [item.key for item in changes.items] == [0, 1]


async def test_plan_cannot_be_redirected_or_replayed_after_cancellation() -> None:
    class Cancelled(cbrkit.indexable.InMemory[int, str]):
        async def patch_index(
            self, patch: cbrkit.typing.Patch[int, str], /
        ) -> Sequence[int]:
            await super().patch_index(patch)

            raise asyncio.CancelledError

    storage = Cancelled(key_type=int)
    system = System(
        storage=storage,
        retriever=cbrkit.retrieve.Retriever(measure=cbrkit.sim.generic.Equality()),
        retainer=cbrkit.retain.Retainer(),
    )
    plan = await system.plan_retain("a", ["b"])

    for name in ("changes", "snapshot", "storage"):
        with pytest.raises(FrozenInstanceError):
            setattr(plan, name, None)

    with pytest.raises(ValueError, match="another storage"):
        await replace(system, storage=Cancelled(key_type=int)).apply(plan)

    with pytest.raises(asyncio.CancelledError):
        await system.apply(plan)

    with pytest.raises(ValueError, match="applied already"):
        await system.apply(plan)

    assert await storage.get_index() == {0: "b"}


def test_retain_batches_and_forget_stay_within_the_limits():
    storage = cbrkit.indexable.InMemory({0: "a"}, key_type=int)
    equality = cbrkit.sim.generic.Equality()
    system = System(
        storage=storage,
        retriever=cbrkit.retrieve.Retriever(measure=equality),
        retainer=cbrkit.retain.Retainer(measure=equality, duplicate=1.0),
        limits=spec.Limits(max_limit=2),
    )
    # the limit bounds every batch, as it bounds the solutions of a retain run
    twice = [cbrkit.typing.Batch({0: "b", 1: "b"}, "b")] * 2

    with pytest.raises(cbrkit.errors.Refused, match="maximal limit"):
        asyncio.run(
            system.retain_batches(
                [cbrkit.typing.Batch(dict.fromkeys(range(3), "c"), "c")]
            )
        )

    retained = asyncio.run(system.retain_batches(twice))
    dry = replace(system, limits=spec.Limits(dry_run=True))
    planned = asyncio.run(dry.forget(lambda case: case == "a", reason="Requested"))

    assert retained.changes is not None and planned.changes is not None
    assert retained.changes.applied and not planned.changes.applied
    assert [(item.op, item.key) for item in retained.changes.items] == [("add", 1)]
    assert [(item.op, item.key) for item in planned.changes.items] == [("remove", 0)]
    assert dict(asyncio.run(storage.get_index())) == {0: "a", 1: "b"}

    plan = asyncio.run(system.plan_forget(lambda case: case == "a", reason="Requested"))
    asyncio.run(system.apply(plan))

    assert dict(asyncio.run(storage.get_index())) == {1: "b"}


def test_load_refuses_alias_and_decompression_bombs():
    limits = spec.Limits(max_bytes=1 << 20)
    packed, repeated = io.BytesIO(), io.BytesIO()
    pl.DataFrame({"a": ["x" * (2 << 20)]}).write_parquet(packed)
    # a value stored once in a dictionary page decodes once for every row
    pl.DataFrame({"a": ["x" * 1000] * 2000}).write_parquet(repeated)

    levels = "abcdefghijklmnopqrstuvwxyz"
    bomb = "".join(f"- &{c} [*{p}, *{p}]\n" for p, c in itertools.pairwise(levels))
    merged = System.from_loaded(
        cbrkit.system.load(
            {"cases.yaml": b"- &a {x: 1, y: 2}\n- {<<: *a, y: 3}\n- *a\n"}
        )
    )

    assert list(asyncio.run(merged.storage.get_index()).values()) == [
        {"x": 1, "y": 2},
        {"x": 1, "y": 3},
        {"x": 1, "y": 2},
    ]

    with pytest.raises(cbrkit.errors.Refused, match="aliases expand"):
        cbrkit.system.load({"cases.yaml": f"- &a [x, x]\n{bomb}".encode()})

    for table in (packed, repeated):
        with pytest.raises(cbrkit.errors.Refused, match="larger"):
            cbrkit.system.load({"cases.parquet": table.getvalue()}, limits=limits)


def test_load_checks_the_bytes_before_decoding(monkeypatch: pytest.MonkeyPatch):
    table = io.BytesIO()
    pl.DataFrame({"a": range(100_000)}).write_parquet(table)

    def decode(*args: object, **kwargs: object) -> None:
        raise AssertionError("decoded")

    monkeypatch.setattr(pl, "read_parquet", decode)

    with pytest.raises(cbrkit.errors.Refused, match="larger"):
        cbrkit.system.load(
            {"cases.parquet": table.getvalue()}, limits=spec.Limits(max_bytes=1 << 20)
        )

    with pytest.raises(cbrkit.errors.Refused, match="larger"):
        cbrkit.io.load_detected(
            {"cases.json": b"[1]" * 10}, limits=spec.Limits(max_bytes=5)
        )


def test_load_refuses_a_dtd():
    bomb = b'<!DOCTYPE l [<!ENTITY a "aaaa"><!ENTITY b "&a;&a;">]><l><x>&b;</x></l>'

    with pytest.raises(cbrkit.errors.Refused, match="declaration"):
        cbrkit.system.load({"cases.xml": bomb})


class Unreadable:
    """A storage that fails on a full read, which only records what is added."""

    def __init__(self, cases: dict[int, str]) -> None:
        self.cases = cases
        self.added: list[str] = []
        self.key_type = int

    async def get_index(self) -> dict[int, str]:
        raise AssertionError("The whole storage was read")

    async def get_keys(self) -> list[int]:
        return list(self.cases)

    async def get_cases(self, keys: Collection[int], /) -> dict[int, str]:
        assert set(keys) <= set(self.cases)

        return {key: self.cases[key] for key in keys}

    async def patch_index(self, patch: cbrkit.typing.Patch[int, str]) -> list[int]:
        self.added.extend(patch.add)

        return [len(self.added) + 1]


@dataclass(slots=True, frozen=True)
class Search[K]:
    searches_storage: ClassVar[bool] = True
    key: K

    async def __call__(
        self,
        batches: Sequence[cbrkit.typing.Batch[K, str]],
    ) -> Sequence[cbrkit.typing.Selection[K, str]]:
        return [
            cbrkit.typing.Selection({self.key: "indexed"}, {self.key: 0.9})
            for _ in batches
        ]


def test_a_searching_retriever_reads_only_its_hits_from_the_storage():
    storage = Unreadable({0: "a", 1: "b"})
    search = cbrkit.retrieve.Fuse(
        retrievers=[
            Search(1),
            cbrkit.retrieve.Blend(
                retrievers=[cbrkit.retrieve.Distribute(retriever=Search(1))]
            ),
        ]
    )

    system = System(
        storage=storage,
        retriever=search,
        reuser=cbrkit.reuse.Reuser(
            adaptation=lambda case, query: case + query,
            measure=cbrkit.sim.generic.Equality(),
        ),
        retainer=cbrkit.retain.Retainer(),
    )
    retrieved = asyncio.run(system.retrieve("q", explain=True))
    cycled = asyncio.run(system.cycle("q", explain=True))
    keyed = asyncio.run(system.retrieve(key=0))

    assert [(hit.key, hit.value) for hit in retrieved.hits] == [(1, "b")]
    assert retrieved.hits[0].explanation is None
    assert [hit.key for hit in keyed.hits] == [1]
    assert [(hit.key, hit.value) for hit in cycled.hits] == [(1, "bq")]
    assert cycled.hits[0].explanation is not None
    assert (
        storage.added == ["bq"]
        and cycled.changes is not None
        and cycled.changes.applied
    )


def test_unranked_storage_search_reranks_before_limiting() -> None:
    class Candidates:
        searches_storage: ClassVar[bool] = True

        async def __call__(
            self, batches: Sequence[cbrkit.typing.Batch[int, str]], /
        ) -> list[cbrkit.typing.Selection[int, str]]:
            return [
                cbrkit.typing.Selection({0: "a", 1: "b"}, {0: 0.9, 1: 0.8})
                for _ in batches
            ]

    system = System(
        storage=Unreadable({0: "a", 1: "b"}),
        retriever=cbrkit.retrieve.Distribute(retriever=Candidates()),
        reuser=cbrkit.reuse.Reuser(
            adaptation=cbrkit.adapt.generic.Null(),
            measure=cbrkit.sim.generic.Equality(),
            limit=None,
        ),
    )

    for retriever in (
        system.retriever,
        cbrkit.retrieve.Fuse(retrievers=[Candidates()]),
        cbrkit.retrieve.Blend(retrievers=[Candidates()]),
    ):
        search = replace(system, retriever=retriever)
        assert [hit.key for hit in asyncio.run(search.reuse("b", limit=1)).hits] == [1]

    storage = cbrkit.indexable.InMemory({1: "b"}, key_type=int)
    stale = System(storage=storage, retriever=Candidates())
    assert [hit.key for hit in asyncio.run(stale.retrieve("q", limit=1)).hits] == [1]


def test_unlimited_local_retrieval_reranks_before_limiting() -> None:
    system = System(
        storage=cbrkit.indexable.InMemory({0: "a", 1: "b"}, key_type=int),
        retriever=cbrkit.retrieve.Retriever(
            measure=lambda case, query: float(case == "a")
        ),
        reuser=cbrkit.reuse.Reuser(
            adaptation=cbrkit.adapt.generic.Null(),
            measure=cbrkit.sim.generic.Equality(),
        ),
    )

    assert [hit.key for hit in asyncio.run(system.reuse("b", limit=1)).hits] == [1]


def test_mixed_retrievers_receive_the_stored_cases() -> None:
    local = cbrkit.retrieve.Retriever(measure=cbrkit.sim.generic.Equality())
    system = System(
        storage=cbrkit.indexable.InMemory({0: "a", 1: "b"}, key_type=int),
        retriever=cbrkit.retrieve.Fuse(retrievers=[Search(1), local]),
    )

    assert {hit.key for hit in asyncio.run(system.retrieve("a")).hits} == {0, 1}


def test_retain_and_maintain_keep_the_groups_of_a_partition_apart():
    measure = cbrkit.sim.generic.Equality()
    passed = cbrkit.typing.Case(problem="task", solution="passed")
    failed = cbrkit.typing.Case(problem="task", solution="failed")

    def system(partition) -> System[int, cbrkit.typing.Case[str, str]]:
        return System(
            storage=cbrkit.indexable.InMemory({0: failed}, key_type=int),
            retriever=cbrkit.retrieve.Retriever(measure=measure),
            retainer=cbrkit.retain.Retainer(
                measure=measure, duplicate=1.0, partition=partition
            ),
            maintainer=cbrkit.maintain.Maintainer(
                measure=measure, duplicate=1.0, partition=partition
            ),
        )

    apart = system(lambda case: case.solution)
    mixed = system(None)
    query = cbrkit.typing.Case(problem="task")

    for solved in (apart, mixed):
        asyncio.run(solved.retain(query, [passed]))

    assert len(asyncio.run(apart.storage.get_index())) == 2
    assert len(asyncio.run(mixed.storage.get_index())) == 1

    storage = mixed.storage
    assert isinstance(storage, cbrkit.typing.Storage)
    asyncio.run(storage.patch_index(cbrkit.typing.Patch(add=[passed], expected=None)))

    for solved, removed in ((apart, 0), (mixed, 1)):
        changes = asyncio.run(solved.maintain(dry_run=True)).changes

        assert changes is not None and len(changes.items) == removed

    hits = asyncio.run(apart.retrieve(query)).hits

    # the hits hold the stored objects and their similarities
    assert (hits[0].value, hits[1].value) == (failed, passed) and hits[
        1
    ].value is passed
    assert float(hits[1].score) == 1.0


NESTED = dict(
    enumerate(
        {"price": price, "engine": {"fuel": fuel}}
        for price, fuel in [(1.0, "petrol"), (2.0, "diesel")] * 2
    )
)


def nested_system() -> System[Any, Any]:
    return System.from_config(
        spec.infer(NESTED, cbrkit.io.Source(format="json")),
        cbrkit.indexable.InMemory(NESTED, key_type=int),
    )


def test_the_limit_bounds_the_cost_and_explanations_use_the_scoring_measure():
    seen = []
    system = replace(
        System.from_config(config(), cbrkit.indexable.InMemory(CASES, key_type=int)),
        reuser=cbrkit.reuse.Reuser(
            adaptation=lambda case, query: seen.append(case) or case,
            measure=cbrkit.sim.AttributeValue(
                attributes={"price": cbrkit.sim.generic.Equality()},
                aggregator=cbrkit.sim.Aggregator(weights={"price": 7}),
            ),
        ),
    )
    query = {"price": 18.0, "fuel": "diesel"}

    reused = asyncio.run(system.reuse(query, limit=1, explain=True)).hits[0].explanation
    explained = asyncio.run(system.retrieve(query, explain=True)).hits[0].explanation

    assert len(seen) == 1
    assert reused is not None and reused.attributes["price"].weight == 7
    assert explained is not None and set(explained.attributes) == {"price", "fuel"}

    with pytest.raises(cbrkit.errors.Refused, match="at least 1"):
        asyncio.run(system.retrieve(query, limit=0))


def test_explanations_use_the_source_problem_of_split_cases() -> None:
    query = cbrkit.typing.Case(problem={"price": 18.0})
    case = cbrkit.typing.Case(problem={"price": 20.0}, solution="buy")
    system = System(
        storage=cbrkit.indexable.InMemory({0: case}, key_type=int),
        retriever=cbrkit.retrieve.Retriever(measure=MEASURE),
        reuser=cbrkit.reuse.Reuser(
            adaptation=lambda case, query: case, measure=MEASURE
        ),
    )
    [hit] = asyncio.run(system.reuse(query, explain=True)).hits

    assert hit.value.problem == query.problem
    assert hit.explanation is not None
    assert hit.explanation.attributes["price"].case == 20.0
    assert hit.explanation.attributes["price"].query == 18.0


type _PriceCase = dict[str, float] | cbrkit.typing.Case[dict[str, float], str]


def test_reuse_explains_the_adapted_problem_when_creating_a_split_case() -> None:
    system = System(
        storage=cbrkit.indexable.InMemory[int, _PriceCase](
            {0: {"price": 20.0}}, key_type=int
        ),
        retriever=cbrkit.retrieve.Retriever(measure=MEASURE),
        reuser=cbrkit.reuse.Reuser(
            adaptation=lambda case, query: cbrkit.typing.Case(
                problem=cbrkit.typing.problem(query), solution="buy"
            ),
            measure=MEASURE,
        ),
    )
    [hit] = asyncio.run(system.reuse({"price": 18.0}, explain=True)).hits

    assert hit.explanation is not None
    assert hit.explanation.attributes["price"].case == 18.0


def test_operations_serialize_stored_cases_that_do_not_fit_the_model():
    system = System.from_config(
        config(),
        cbrkit.indexable.InMemory(
            CASES | {3: {"price": "abc", "fuel": "gas", "extra": True}}, key_type=int
        ),
    )
    retrieve = next(op for op in operations(system) if op.name == "retrieve")
    outcome = asyncio.run(retrieve.run({"query": {"fuel": "gas"}, "limit": 1}))

    response = retrieve.returns.model_validate_json(outcome.model_dump_json())

    assert response.model_dump(mode="json")["hits"][0]["value"] == {
        "price": "abc",
        "fuel": "gas",
        "extra": True,
    }


def test_operations_validate_requests_before_running_or_planning():
    system = System.from_config(
        config(retain=cbrkit.retain.Retainer(measure=MEASURE)),
        cbrkit.indexable.InMemory(CASES, key_type=int),
    )
    ops = {op.name: op for op in operations(system)}

    with pytest.raises(ValueError, match="colour"):
        asyncio.run(
            ops["retain"].plan(
                {"query": {"price": 1}, "solutions": [{"colour": "red"}]}
            )
        )

    with pytest.raises(ValueError, match="finite"):
        asyncio.run(ops["retrieve"].function(query={"price": float("nan")}))


def test_nested_attributes_are_described_and_normalized():
    system = nested_system()
    description = asyncio.run(
        System.from_config(
            system.specification.model_copy(update={"provenance": {}}),
            system.storage,
        ).describe()
    )
    attributes = {attribute.name: attribute for attribute in description.attributes}
    hits = asyncio.run(system.retrieve({"price": 1.5, "engine": {"fuel": ""}}))

    assert set(attributes) == {"price", "engine.fuel"}
    assert attributes["engine.fuel"].values == ["diesel", "petrol"]
    assert attributes["price"].bounds == (1.0, 2.0)
    assert hits.hits[0].score > 0

    with pytest.raises(cbrkit.errors.Refused, match="no attribute"):
        asyncio.run(system.retrieve({"engine": {"fuel": " "}}))

    with pytest.raises(cbrkit.errors.Refused, match="engine.colour"):
        asyncio.run(system.retrieve({"engine": {"colour": "red"}}))


def test_loaded_case_bases_keep_the_embeddings_of_every_embedder_apart():
    async def embed(texts: Sequence[str]) -> Sequence[np.ndarray]:
        return [np.zeros(1) for _ in texts]

    loaded = cbrkit.system.load({"cars.json": b'[{"price": 1.0}]'})
    System.from_loaded(loaded, {"a": embed, "b": embed})

    assert loaded.embedding_store("a", embed) is not loaded.embedding_store("b", embed)


def test_a_key_finds_a_stored_case_of_its_key_type(tmp_path: Path):
    pytest.importorskip("sqlite_vec")
    pytest.importorskip("aiosqlite")

    from uuid import UUID, uuid4

    async def main(tmp_path: Path) -> list[Any]:
        async with cbrkit.indexable.SQLiteVec[UUID, str].open(
            tmp_path / "cases.db",
            key_type=UUID,
            value_column="text",
            index=cbrkit.indexable.Sparse(),
            scope=cbrkit.indexable.Unscoped.TABLE,
        ) as storage:
            a, b = uuid4(), uuid4()
            await cbrkit.indexable.put_index(storage, {a: "a", b: "b"})

            system = System(storage=storage, retriever=Search(b))
            keys = [hit.key for hit in (await system.retrieve(key=a)).hits]

            return [keys, b]

    keys, b = asyncio.run(main(tmp_path))

    assert keys == [b]


def test_operations_run_the_overrides_of_the_system():
    class Overriding(System[Any, Any]):
        async def describe(self):
            raise NotImplementedError("overridden")

    system = Overriding.from_config(
        config(), cbrkit.indexable.InMemory(CASES, key_type=int)
    )
    describe_operation = next(o for o in operations(system) if o.name == "describe")

    with pytest.raises(NotImplementedError, match="overridden"):
        asyncio.run(describe_operation.run({}))


def test_storage_retrievers_search_the_whole_storage_and_leave_out_the_key():
    asked = []
    texts = {0: "a", 1: "b"}

    class Searching(VectorStorageRetriever[int, Any]):
        async def _search_dense(self, queries, keys):
            asked.extend(keys)

            return [(texts, {0: 0.9, 1: 1.0}) for _ in queries]

        async def _search_sparse(self, queries, keys):
            raise NotImplementedError

    retriever = Searching(storage=SimpleNamespace(embedder=None, index=Dense()))
    system = System(
        storage=cbrkit.indexable.InMemory(texts, key_type=int), retriever=retriever
    )

    # the query case ranks first and still leaves a hit within the limit
    assert [hit.key for hit in asyncio.run(system.retrieve(key=1, limit=1)).hits] == [0]
    assert asked == [None]


def test_cached_case_bases_keep_folders_apart_and_weigh_their_vectors():
    files = {"cars.json": b'{"a": {"x": 1}}'}
    cache = cbrkit.system.CaseBaseCache()
    flat = cbrkit.system.load(files, cache=cache, key="cars")
    folder = cbrkit.system.load(files, folder=True, cache=cache, key="cars")

    assert flat is not folder

    async def embed(texts: Sequence[str]) -> Sequence[np.ndarray]:
        return [np.zeros(1000) for _ in texts]

    before = folder.weight
    folder.embedding_store("e", embed)["a"] = np.zeros(1000)

    assert folder.weight == before + 8000

    folder.embedding_store("e", embed)["a"] = np.zeros(10)

    assert folder.weight == before + 80


def test_a_cache_drops_case_bases_as_their_vectors_grow():
    async def embed(texts: Sequence[str]) -> Sequence[np.ndarray]:
        return [np.zeros(1000) for _ in texts]

    cache = cbrkit.system.CaseBaseCache(max_bytes=1000)
    old = cbrkit.system.load({"a.json": b'{"a": {"x": 1}}'}, cache=cache, key="old")
    new = cbrkit.system.load({"b.json": b'{"a": {"x": 1}}'}, cache=cache, key="new")

    assert cache.get(("old", False, None)) is old
    assert cache.get(("new", False, None)) is new

    new.embedding_store("e", embed)["a"] = np.zeros(1000)

    assert cache.get(("new", False, None)) is None
    assert cache.get(("old", False, None)) is None


def test_loaded_case_bases_compute_the_query_schema_once():
    loaded = cbrkit.system.load({"cars.json": b'[{"price": 1.0}, {"price": 2.0}]'})
    schema = loaded.query_schema()
    properties = schema["properties"]

    assert isinstance(properties, dict)
    assert "price" in properties
    assert loaded.query_schema() is schema


def test_describe_names_attributes_as_they_are_and_weights_only_weighted_ones():
    cases = {0: {"attributes": 1.0, "name": "a"}, 1: {"attributes": 2.0, "name": "b"}}
    measure = cbrkit.sim.AttributeValue(
        attributes={
            "attributes": cbrkit.sim.numbers.Linear(max_distance=2),
            "name": cbrkit.sim.generic.Equality(),
        },
        aggregator=lambda similarities: 1.0,
    )
    config = spec.infer(cases, cbrkit.io.Source(format="json")).model_copy(
        update={"measure": measure}
    )
    description = describe(config, cases, limit=10)
    attributes = {attribute.name: attribute for attribute in description.attributes}

    assert set(attributes) == {"attributes", "name"}
    assert attributes["attributes"].bounds == (1.0, 2.0)
    assert attributes["name"].weight is None


def test_operations_parse_keys_into_the_key_type_of_the_storage():
    a, b = UUID(int=1), UUID(int=2)
    cases = {a: {"price": 10.0}, b: {"price": 20.0}}
    system = System.from_config(
        spec.infer(cases, cbrkit.io.Source(format="json")),
        cbrkit.indexable.InMemory(cases, key_type=UUID),
    )
    retrieve = next(o for o in operations(system) if o.name == "retrieve")
    request = retrieve.request.model_validate({"key": str(a), "limit": 1})
    schema = retrieve.request.model_json_schema()["properties"]["key"]

    assert request.model_dump()["key"] == a
    assert {"type": "string", "format": "uuid"} in schema["anyOf"]

    with pytest.raises(ValidationError):
        retrieve.request.model_validate({"key": "1"})

    outcome = asyncio.run(retrieve.run({"key": a, "limit": 1}))

    assert isinstance(outcome, Outcome)
    assert [hit.key for hit in outcome.hits] == [b]
    assert outcome.model_dump(mode="json")["hits"][0]["key"] == str(b)


def test_operations_of_integer_keys_parse_text_and_refuse_other_text():
    system = System.from_config(
        config(), cbrkit.indexable.InMemory(CASES, key_type=int)
    )
    retrieve = next(o for o in operations(system) if o.name == "retrieve")

    assert retrieve.request.model_validate({"key": "1"}).model_dump()["key"] == 1

    with pytest.raises(ValidationError):
        retrieve.request.model_validate({"key": "x"})


def test_a_file_declares_and_checks_the_type_of_its_keys():
    detect, load = cbrkit.io.detect_files, cbrkit.io.load_files
    mapping = {"cases.json": b'{"x": {"a": 1}}'}

    assert detect(mapping).keys is str
    assert detect({"cases.json": b'[{"a": 1}]'}).keys is int
    assert detect({"cases.yaml": b"1: {a: 1}"}).keys is int
    assert dict(load(mapping, detect(mapping))) == {"x": {"a": 1}}

    with pytest.raises(cbrkit.errors.Refused, match="key_type"):
        load(mapping, cbrkit.io.Source(format="json"))
