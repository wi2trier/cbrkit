"""Declarative similarity specifications: inference, merging, sidecars, refinement and explanations."""

import asyncio
import dataclasses
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Annotated, Any
from unittest.mock import patch

import numpy as np
import pytest
from pydantic import TypeAdapter, ValidationError
from pydantic_core import PydanticSerializationError, to_json

import cbrkit
from cbrkit import spec
from cbrkit._shared.family import resolve
from cbrkit.schema import Family, extend, serializable, using
from cbrkit.sim import MEASURES, AttributeValue, Measure
from cbrkit.sim.embed import Embedder, Embedding
from cbrkit.typing import NumpyArray, Patch

MEASURE = TypeAdapter[Measure[Any, Any]](Measure[Any, Any])


def bpmn(tasks: list[tuple[str, str]]) -> str:
    nodes = "".join(
        f'<{kind} id="t{i}" name="{name}"/>' for i, (kind, name) in enumerate(tasks)
    )
    flows = "".join(
        f'<sequenceFlow id="f{i}" sourceRef="t{i}" targetRef="t{i + 1}"/>'
        for i in range(len(tasks) - 1)
    )

    return (
        '<definitions xmlns="http://www.omg.org/spec/BPMN/20100524/MODEL">'
        f'<process id="p">{nodes}{flows}</process></definitions>'
    )


def kinds(measure: Any) -> dict[str, tuple[str, float]]:
    assert isinstance(measure, cbrkit.sim.AttributeValue)
    aggregator = measure.aggregator
    assert isinstance(aggregator, cbrkit.sim.Aggregator)
    by_class = {cls: kind for kind, cls in cbrkit.sim.MEASURES.by_kind.items()}

    return {
        name: (by_class[type(value)], aggregator.weights[name])
        for name, value in measure.attributes.items()
    }


def test_records_round_trip(tmp_path):
    path = tmp_path / "cars.jsonl"
    rows = [
        {
            "id": f"c{i}",
            "price": 100 * i,
            "fuel": fuel,
            "built": f"{2019 + i}-01-01",
            "tags": tags,
            "url": f"https://x/{i}",
        }
        for i, fuel, tags in [
            (1, "petrol", ["a", "b"]),
            (2, "diesel", ["b"]),
            (3, "petrol", []),
            (4, "diesel", None),
        ]
    ]
    path.write_bytes(b"\n".join(to_json(row) for row in rows))
    source = cbrkit.io.detect(path).model_copy(update={"key_column": "id"})
    casebase = cbrkit.io.load(path, source)
    config = spec.infer(casebase, source)

    assert kinds(config.measure) == {
        "id": ("equality", 0.0),
        "price": ("linear", 1.0),
        "fuel": ("equality", 1.0),
        "built": ("date_linear", 1.0),
        "tags": ("jaccard", 1.0),
        "url": ("equality", 0.0),
    }

    sidecar = cbrkit.io.companion(path, "sidecar")
    spec.write(sidecar, config)

    assert spec.read(sidecar) == config
    assert spec.dumps(spec.read(sidecar)) == sidecar.read_text()

    query = {"price": 110, "fuel": "Petrol", "built": date(2020, 2, 1)}
    assert config.reuse is not None
    result = cbrkit.cycle.run_query_sync(casebase, query, config.retrieve, config.reuse)
    best = result.ranking[0]
    explanation = cbrkit.sim.explain(
        casebase[best], query, result.similarities[best], config.measure
    )

    assert best == "c1"
    assert sum(
        item.contribution or 0.0 for item in explanation.attributes.values()
    ) == pytest.approx(explanation.similarity)


def test_embedders_are_bound_by_name():
    async def embed(texts: Sequence[str]) -> list[NumpyArray]:
        return [np.array([float(len(text)), 1.0]) for text in texts]

    texts = {i: {"text": " ".join(["word"] * (10 + i))} for i in range(3)}
    config = spec.infer(texts, cbrkit.io.Source(format="json"), embedder="default")
    loaded = spec.Config.model_validate_json(spec.dumps(config))
    bound = spec.bind(loaded, {"default": embed}).measure

    assert isinstance(loaded.measure, AttributeValue)
    assert isinstance(bound, AttributeValue)
    unbound = loaded.measure.attributes["text"]
    embedding = bound.attributes["text"]
    assert isinstance(unbound, Embedding)
    assert isinstance(embedding, Embedding)
    assert isinstance(unbound.embedder, Embedder)
    assert isinstance(embedding.embedder, Embedder)
    assert unbound.embedder.func is None
    assert embedding.embedder.func is embed
    assert float(bound(texts[0], texts[1])) < 1.0


def test_merge_keeps_decisions_and_marks_absent():
    source = cbrkit.io.Source(format="json")
    old = spec.infer({1: {"a": 1, "b": "x", "c": {"d": 1}}}, source)
    user = cbrkit.sim.numbers.Threshold(value=5)
    measure = old.measure
    assert isinstance(measure, AttributeValue)
    old = old.model_copy(
        update={
            "measure": dataclasses.replace(
                measure, attributes={**measure.attributes, "a": user}
            ),
            "provenance": {
                **old.provenance,
                "/attributes/a": spec.Provenance(source="user", reason="tolerance"),
            },
        }
    )
    cases = {1: {"a": "text", "c": {"d": 1, "e": True}, "f": 2.0}}
    merged = spec.infer(cases, source, old)
    assert isinstance(merged.measure, AttributeValue)
    nested = merged.measure.attributes["c"]
    assert isinstance(nested, AttributeValue)

    assert merged.measure.attributes["a"] == user
    assert merged.provenance["/attributes/a"].source == "user"
    assert merged.provenance["/attributes/b"].absent
    assert list(nested.attributes) == ["d", "e"]
    assert list(merged.measure.attributes) == ["a", "b", "c", "f"]
    assert spec.infer(cases, source, merged) == merged


def test_bpmn_graphs(tmp_path):
    pytest.importorskip("xsdata")
    (tmp_path / "a.bpmn").write_text(
        bpmn(
            [("startEvent", "Start"), ("userTask", "Check order"), ("endEvent", "End")]
        )
    )
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "c.bpmn").write_text(
        bpmn(
            [
                ("startEvent", "Start"),
                ("serviceTask", "Ship goods"),
                ("endEvent", "End"),
            ]
        )
    )
    source = cbrkit.io.detect(tmp_path)
    casebase = cbrkit.io.load(tmp_path, source)
    config = spec.infer(casebase, source)
    graph = config.measure
    assert isinstance(graph, cbrkit.sim.graphs.QAP)
    table = graph.node_measure
    assert isinstance(table, cbrkit.sim.AttributeTable)
    node = kinds(table.fallback)

    assert list(casebase) == ["a.bpmn", "b/c.bpmn"]
    assert isinstance(graph.node_matcher, cbrkit.sim.graphs.SameBpmnFamily)
    assert node["type"][0] == "taxonomy" and node["process"][1] == 0

    query = cbrkit.model.graph.from_bpmn(
        cbrkit.model.graph.parse_bpmn(
            bpmn([("startEvent", "Start"), ("task", "check order")])
        )
    )
    assert config.reuse is not None
    result = cbrkit.cycle.run_query_sync(casebase, query, config.retrieve, config.reuse)
    explanation = cbrkit.sim.explain(
        casebase["a.bpmn"], query, result.similarities["a.bpmn"], config.measure
    )

    assert result.ranking[0] == "a.bpmn"
    assert explanation.graph is not None and explanation.graph.node_coverage == 1.0


def test_identical_bpmn_graphs_score_one_without_names_or_conditions():
    pytest.importorskip("xsdata")
    document = (
        '<definitions xmlns="http://www.omg.org/spec/BPMN/20100524/MODEL"><process id="p">'
        '<startEvent id="s"/><exclusiveGateway id="g"/><endEvent id="e"/>'
        '<sequenceFlow id="f" sourceRef="s" targetRef="g"/>'
        '<sequenceFlow id="h" sourceRef="g" targetRef="e">'
        "<conditionExpression>ok</conditionExpression></sequenceFlow>"
        "</process></definitions>"
    )
    graph = cbrkit.model.graph.from_bpmn(cbrkit.model.graph.parse_bpmn(document))
    config = spec.infer({"a": graph}, cbrkit.io.Source(format="bpmn", graphs=True))

    assert float(config.measure(graph, graph)) == 1.0


def test_bpmn_graphs_beyond_the_pair_budget_are_mapped_with_lap():
    pytest.importorskip("xsdata")
    from cbrkit.sim.graphs.bpmn import measure as bpmn_measure

    graph = cbrkit.model.graph.from_bpmn(
        cbrkit.model.graph.parse_bpmn(
            bpmn([("startEvent", "a"), ("task", "b"), ("task", "c"), ("endEvent", "d")])
        )
    )
    measure = bpmn_measure(max_pairs=0)
    lap = cbrkit.sim.graphs.LAP(
        node_measure=measure.node_measure,
        edge_measure=measure.edge_measure,
        node_matcher=measure.node_matcher,
        edge_matcher=measure.edge_matcher,
    )
    similarity = measure(graph, graph)

    assert not similarity.exact
    assert similarity.mapping == lap(graph, graph).mapping


def test_inference_skips_keys_but_weighs_constants_and_follows_explicit_options():
    cases = {
        i: {"uid": i, "price": float(i * 10), "fuel": "gas", "huge": 2**70 * i}
        | {"note": f"{'long text ' * 6}{i}"}
        for i in range(1, 4)
    } | {
        4: {"uid": 4, "price": float("inf"), "fuel": "gas", "huge": 5, "note": "-" * 60}
    }
    source = cbrkit.io.Source(format="json", key_column="uid")
    config = spec.infer(cases, source)
    weights = {name: weight for name, (_, weight) in kinds(config.measure).items()}

    assert weights["uid"] == 0.0
    # a query for a constant matches every case, so it weighs like any attribute
    assert weights["price"] == weights["huge"] == weights["fuel"] == 1.0
    assert spec.Config.model_validate_json(spec.dumps(config)) == config

    with pytest.raises(cbrkit.errors.Refused, match="weigh nothing"):
        asyncio.run(
            cbrkit.system.System.from_config(
                config, cbrkit.indexable.InMemory(cases, key_type=int)
            ).retrieve({"uid": 1})
        )

    rekeyed = spec.infer(cases, source.model_copy(update={"key_column": None}), config)

    assert rekeyed.source.key_column is None

    with pytest.raises(ValueError, match="embedder"):
        spec.infer(cases, saved=config, embedder="e")


def test_folders_skip_sidecars_and_hidden_files(tmp_path):
    (tmp_path / "a.json").write_text('{"price": 1}')
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "c.json").write_text('{"price": 2}')
    (tmp_path / "b" / "c.json.cbrkit.json").write_text("{}")
    (tmp_path / ".d.json").write_text("[]")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "e.bpmn").write_text("")
    source = cbrkit.io.detect(tmp_path)

    assert source == cbrkit.io.Source(format="json", folder=True)
    assert list(cbrkit.io.load(tmp_path, source)) == ["a.json", "b/c.json"]


def test_schema_reference_round_trips():
    config = spec.infer({1: {"x": 1}, 2: {"x": 2}}, cbrkit.io.Source(format="json"))

    assert "$schema" not in spec.dumps(config)

    referenced = config.model_copy(update={"schema_ref": "https://example.org/v2.json"})

    assert spec.Config.model_validate_json(spec.dumps(referenced)) == referenced


def test_edited_decisions_are_marked_as_user_decisions():
    previous = spec.infer(
        {
            1: {"x/y": 1.0, "o": {"p": "a", "q": 1.0}},
            2: {"x/y": 3.0, "o": {"p": "b", "q": 4.0}},
        },
        cbrkit.io.Source(format="json"),
    )
    data = previous.model_dump(mode="json")
    data["measure"]["aggregator"]["weights"]["x/y"] = 2.0
    data["measure"]["attributes"]["o"]["attributes"]["q"]["max_distance"] = 9.0
    edited = spec.mark_user(previous, spec.Config.model_validate(data))
    sources = {pointer: d.source for pointer, d in edited.provenance.items()}

    assert sources == {
        "": "heuristic",
        "/attributes/x~1y": "user",
        "/attributes/o": "heuristic",
        "/attributes/o/attributes/p": "heuristic",
        "/attributes/o/attributes/q": "user",
    }
    assert spec.mark_user(edited, edited) == edited


def test_refinement_is_validated():
    casebase = {
        i: {"size": size, "color": color}
        for i, (size, color) in enumerate([(1, "red"), (5, "blue"), (9, "red")])
    }
    config = spec.infer(casebase, cbrkit.io.Source(format="json"))
    patches = [
        {
            "path": "/attributes/size",
            "measure": {"kind": "exponential", "alpha": 0.5},
            "weight": 2,
            "reason": "small differences matter",
        },
        {
            "path": "/attributes/color",
            "measure": {
                "kind": "taxonomy",
                "taxonomy": {"name": "color", "children": ["red"]},
            },
            "reason": "incomplete",
        },
        {"path": "/attributes/weight", "weight": 1, "reason": "invented"},
        {"path": "", "measure": {"kind": "equality"}, "reason": "composite"},
    ]
    requests: list[tuple[str, dict[str, Any]]] = []

    async def model[T](prompts: Sequence[str], response_type: type[T], /) -> list[T]:
        adapter = TypeAdapter(response_type)
        requests.extend((prompt, adapter.json_schema()) for prompt in prompts)

        return [adapter.validate_python({"patches": patches}) for _ in prompts]

    refined, rejections = asyncio.run(
        spec.refine(
            config,
            casebase,
            cbrkit.sim.llm.LanguageModel("test-model", func=model),
            domain="paint shop",
        )
    )
    size = refined.provenance["/attributes/size"]
    prompt, schema = requests[0]

    assert schema["$defs"]["ConfigPatch"]["properties"]["path"]["enum"] == [
        "",
        "/attributes/size",
        "/attributes/color",
    ]
    assert "Critique" not in schema["$defs"]
    assert "paint shop" in prompt and "/attributes/color" in prompt
    assert kinds(refined.measure)["size"] == ("exponential", 2)
    assert (size.source, size.model) == ("llm", "test-model")
    assert isinstance(refined.measure, AttributeValue)
    assert isinstance(config.measure, AttributeValue)
    assert refined.measure.attributes["color"] == config.measure.attributes["color"]
    assert [rejection.path for rejection in rejections] == [
        "/attributes/color",
        "/attributes/weight",
        "",
    ]


def test_schema_is_derived_from_the_measures():
    schema = spec.Config.model_json_schema()
    linear = schema["$defs"]["Linear"]

    assert {
        "Measure",
        "Adaptation",
        "AttributeValue",
        "LAP",
        "Taxonomy",
        "Embedding",
    } <= set(schema["$defs"])
    assert all(name.isalnum() for name in schema["$defs"])
    assert linear["properties"]["max_distance"]["description"].startswith(
        "Distance at which"
    )
    assert linear["properties"]["kind"]["const"] == "linear"

    for mode in ("validation", "serialization"):
        properties = spec.Config.model_json_schema(mode=mode)["properties"]
        retriever = next(
            option for option in properties["retrieve"]["oneOf"] if "properties" in option
        )
        assert "measure" not in retriever["required"]
        assert "measure" not in properties["reuse"]["anyOf"][0]["required"]
        assert "measure" not in properties["maintain"]["anyOf"][0]["required"]


def test_custom_measures_need_no_second_definition():
    @serializable
    @dataclass(slots=True, frozen=True, kw_only=True)
    class Prefix:
        """Whether two strings share a prefix.

        Args:
            length: Length of the prefix.
        """

        length: int = 1

        def __call__(self, case: str, query: str) -> float:
            return float(case[: self.length] == query[: self.length])

    model = extend(spec.Config, Family("measure", (Prefix,)))
    config = spec.infer({1: "abc"}, cbrkit.io.Source(format="json"))
    measure = AttributeValue(attributes={"name": Prefix(length=2)})
    custom = model.model_validate(config.model_dump() | {"measure": measure})
    loaded = model.model_validate_json(spec.dumps(custom))

    assert loaded == custom and type(loaded) is model
    assert "Prefix" in model.model_json_schema()["$defs"]
    assert "Prefix" not in spec.Config.model_json_schema()["$defs"]

    with pytest.raises(ValidationError):
        spec.Config.model_validate_json(spec.dumps(custom))


def test_custom_composites_are_no_leaves():
    @serializable
    @dataclass(slots=True, frozen=True, kw_only=True)
    class Wrap:
        """Scores a pair by a nested measure."""

        inner: Annotated[Any, Family("measure")]

        def __call__(self, case: Any, query: Any) -> float:
            return self.inner(case, query)

    with using(Family("measure", (Wrap,))):
        assert "wrap" in resolve(MEASURES).by_kind
        assert "wrap" not in spec.leaves().by_kind


def test_custom_functions_are_never_dropped_silently():
    config = spec.infer(
        {0: {"price": 1}, 1: {"price": 2}}, cbrkit.io.Source(format="json")
    )
    measure = config.measure
    assert isinstance(measure, cbrkit.sim.AttributeValue)
    custom = config.model_copy(
        update={"measure": dataclasses.replace(measure, value_getter=getattr)}
    )

    with pytest.raises(PydanticSerializationError, match="value_getter"):
        spec.dumps(custom)


def test_sequence_and_graph_measures_round_trip():
    from cbrkit.sim.collections import TWED, SequenceMapping, SmithWaterman
    from cbrkit.sim.generic import Equality
    from cbrkit.sim.graphs import DFS, VF2Networkx
    from cbrkit.sim.wrappers import Combine

    for measure in [
        TWED(stiffness=0.5),
        SmithWaterman(element_measure=Equality()),
        SequenceMapping(element_measure=Equality(), exact=True),
        DFS(node_measure=Equality(), timeout=1.0),
        VF2Networkx(node_measure=Equality()),
        Combine(measures={"a": Equality()}),
    ]:
        dumped = MEASURE.dump_python(measure, mode="json")

        assert MEASURE.validate_python(dumped) == measure


def test_blend_preserves_positional_weights() -> None:
    config = spec.infer({0: {"price": 1.0}}, cbrkit.io.Source(format="csv"))
    blend = cbrkit.retrieve.Blend(
        retrievers=[
            cbrkit.retrieve.Retriever(measure=cbrkit.sim.numbers.Linear(max_distance=d))
            for d in (5, 10)
        ],
        aggregator=cbrkit.sim.Aggregator[int](weights={0: 3, 1: 1}),
    )
    config = config.model_copy(update={"retrieve": blend})
    restored = spec.Config.model_validate_json(spec.dumps(config))

    assert isinstance(restored.retrieve, cbrkit.retrieve.Blend)
    assert restored.retrieve.aggregator([0.0, 0.5]) == 0.125


def test_cycle_sections_round_trip_and_validate():
    config = spec.infer({0: {"price": 1.0}}, cbrkit.io.Source(format="csv"))
    measure = config.measure
    config = config.model_copy(
        update={
            "reuse": cbrkit.reuse.Reuser(
                adaptation=cbrkit.adapt.AttributeValueAdaptation(
                    attributes={"price": cbrkit.adapt.numbers.Aggregate()}
                ),
                measure=measure,
            ),
            "retain": cbrkit.retain.Retainer(measure=measure),
            "maintain": cbrkit.maintain.Maintainer(
                measure=measure, competence=0.9, remove=frozenset({"auxiliary"})
            ),
            "limits": spec.Limits(dry_run=True),
            "providers": spec.Providers(embedders={"text": "openai:small"}),
        }
    )

    assert spec.Config.model_validate_json(spec.dumps(config)) == config

    with pytest.raises(ValueError, match="written"):
        spec.Config.model_validate(config.model_dump() | {"source": {"format": "xlsx"}})

    with pytest.raises(ValueError, match="consistency"):
        cbrkit.maintain.Maintainer(measure=measure, competence=0.9, consistency=0.5)

    with pytest.raises(ValueError, match="color"):
        spec.case_model(config).model_validate({"price": 1.0, "color": "red"})


def _retriever(config: spec.Config) -> cbrkit.retrieve.Retriever[Any, Any]:
    assert isinstance(config.retrieve, cbrkit.retrieve.Retriever)

    return config.retrieve


def test_custom_retrievers_keep_their_measure_when_serialized() -> None:
    @serializable
    @dataclass(slots=True, frozen=True, kw_only=True)
    class CustomRetriever(cbrkit.retrieve.Retriever[str, float]):
        pass

    model = extend(spec.Config, Family("retrieval", (CustomRetriever,)))
    measure = cbrkit.sim.generic.Equality()
    config = model(
        source=cbrkit.io.Source(format="json"),
        fingerprint="",
        measure=measure,
        retrieve=CustomRetriever(measure=measure),
    )

    assert model.model_validate_json(spec.dumps(config)) == config
    assert spec.bind(config) == config


def test_sections_inherit_the_problem_measure_unless_overridden() -> None:
    config = spec.infer({0: {"price": 1.0}}, cbrkit.io.Source(format="csv"))
    dumped = config.model_dump(mode="json")

    assert all("measure" not in dumped[name] for name in ("retrieve", "reuse", "retain"))
    dumped["maintain"] = {"duplicate": 0.9}
    dumped["retain"] = {"duplicate": 0.9, "measure": dumped["measure"]}
    config = spec.Config.model_validate(dumped)

    assert _retriever(config).measure is config.measure
    assert config.retain is not None and config.retain.measure == config.measure

    other = cbrkit.sim.generic.Equality()
    replaced = config.with_measure(other)

    assert replaced.reuse is not None
    assert _retriever(replaced).measure == other
    assert replaced.reuse.measure is other
    assert replaced.maintain is not None and replaced.maintain.measure is other
    assert replaced.retain is not None and replaced.retain.measure == config.measure
    assert spec.Config.model_validate(replaced.model_dump()) == replaced

    own = config.model_copy(
        update={"retrieve": cbrkit.retrieve.Retriever(measure=other, limit=3)}
    )

    assert own.model_dump(mode="json")["retrieve"]["measure"]["kind"] == "equality"
    assert _retriever(own.with_measure(config.measure)).measure == other
    assert spec.Config.model_validate(
        {**dumped, "retrieve": {"kind": "bm25", "limit": 2}}
    ).retrieve == cbrkit.retrieve.BM25(limit=2)


def test_bind_refuses_python_only_values_it_would_drop() -> None:
    config = spec.infer({0: {"a": 1.0}}, cbrkit.io.Source(format="jsonl"))
    retainer = cbrkit.retain.Retainer(measure=config.measure, partition=str)
    saved = config.model_copy(update={"retain": retainer})
    merged = spec.infer({0: {"a": 1.0, "b": 2.0}}, saved=saved)

    assert merged.retain is not None and merged.retain.partition is str
    assert merged.retain.measure is merged.measure

    with pytest.raises(ValueError, match="Retainer.partition"):
        spec.bind(merged)


def test_table_keeps_python_hashable_keys() -> None:
    table = TypeAdapter(cbrkit.sim.generic.Table).validate_python(
        {"entries": [(b"foo", (1, 2), 0.7)], "default": 0.0}
    )

    assert table(b"foo", (1, 2)) == 0.7


def test_stored_cases_refuse_unmeasured_nested_fields():
    config = spec.infer({0: {"car": {"price": 1.0}}}, cbrkit.io.Source(format="jsonl"))
    case = {"car": {"price": 1.0, "color": "red"}}

    for stored in (False, True):
        with pytest.raises(ValidationError, match=r"car(\.|\n.*)color"):
            spec.case_model(config, stored=stored).model_validate(case)


def test_measures_without_attributes_score_every_pair():
    results = AttributeValue(attributes={}).batch([({}, {}), ({}, {})])

    assert [result.similarities for result in results] == [{}, {}]


@pytest.mark.parametrize(
    "source",
    [
        cbrkit.io.Source(format="csv"),
        cbrkit.io.Source(format="csv", key_column="id"),
        cbrkit.io.Source(format="parquet", key_column="id"),
        cbrkit.io.Source(format="json"),
        cbrkit.io.Source(format="jsonl"),
        cbrkit.io.Source(format="yaml", key_column="id"),
        cbrkit.io.Source(format="json", folder=True),
    ],
    ids=lambda source: f"{source.format}-{source.key_column}-{source.folder}",
)
def test_writable_formats_round_trip(tmp_path, source):
    path = tmp_path / ("cases" if source.folder else f"cases.{source.format}")
    keys = (
        ["a.json", "b.json", "c.json"]
        if source.folder
        else ["a", "b", "c"]
        if source.key_column
        else [0, 1, 2]
    )
    cases = {
        key: {"price": 10 * i, "fuel": f"f{i}"}
        | ({source.key_column: key} if source.key_column else {})
        for i, key in enumerate(keys)
    }
    cbrkit.io.save(path, source, cases)

    assert dict(cbrkit.io.load(path, source)) == cases


def test_render_changes(tmp_path):
    source = cbrkit.io.Source(format="json", folder=True)
    cbrkit.io.save(tmp_path, source, {"a.json": {"x": 1}, "b.json": {"x": 2}})
    stored = cbrkit.io.load(tmp_path, source)
    patch = Patch[str, dict[str, int]](
        upsert={"a.json": {"x": 3}}, delete=["b.json"], expected=stored
    )

    assert cbrkit.io.render(tmp_path, source, stored, patch) == {
        tmp_path / "a.json": b'{\n  "x": 3\n}',
        tmp_path / "b.json": None,
    }


def test_file_storage_writes_the_file(tmp_path):
    path = tmp_path / "cases.csv"
    path.write_text("id,price\na,1\n")
    storage = cbrkit.io.FileStorage(
        path=path, source=cbrkit.io.Source(format="csv", key_column="id")
    )
    asyncio.run(
        storage.patch_index(Patch(upsert={"b": {"id": "b", "price": 2}}, expected=None))
    )

    assert path.read_text() == "id,price\na,1\nb,2\n"
    assert asyncio.run(storage.get_index())["b"]["price"] == 2


async def test_csv_patch_checks_headers_and_keeps_new_flags_boolean(
    tmp_path: Path,
) -> None:
    path = tmp_path / "cases.csv"
    path.write_text("x,x\n1,2\n")
    storage = cbrkit.io.FileStorage(path=path, source=cbrkit.io.Source(format="csv"))
    patch = Patch[int, dict[str, bool]](add=[{"flag": True}], expected=None)

    with pytest.raises(cbrkit.errors.Refused, match="Duplicate"):
        await storage.patch_index(patch)

    path.write_text("x\n1\n")
    await storage.patch_index(patch)
    cases = await storage.get_index()

    assert cases[0]["flag"] is None
    assert cases[1]["flag"] is True


async def test_yaml_patch_preserves_integer_mapping_keys(tmp_path: Path) -> None:
    path = tmp_path / "cases.yaml"
    path.write_text("10: {a: 1}\n20: {a: 2}\n")
    storage = cbrkit.io.FileStorage(path=path, source=cbrkit.io.detect(path))
    await storage.patch_index(Patch(delete=[10], expected=None))

    assert cbrkit.io.load(path) == {20: {"a": 2}}


@pytest.mark.parametrize("data", ["[1]", '{"a": 1}'])
async def test_empty_json_preserves_key_type(tmp_path: Path, data: str) -> None:
    path = tmp_path / "cases.json"
    path.write_text(data)
    source = cbrkit.io.detect(path)
    storage = cbrkit.io.FileStorage(path=path, source=source)
    await storage.patch_index(Patch(delete=await storage.get_keys(), expected=None))

    assert cbrkit.io.detect(path).keys is source.keys


def test_file_storages_on_one_file_serialize_their_writes(tmp_path):
    path = tmp_path / "cases.jsonl"
    source = cbrkit.io.Source(format="jsonl")
    first = cbrkit.io.FileStorage(path=path, source=source)
    second = cbrkit.io.FileStorage(path=path, source=source)

    async def run():
        await asyncio.gather(
            first.patch_index(Patch(add=[{"a": 1}], expected=None)),
            second.patch_index(Patch(add=[{"a": 2}], expected=None)),
        )

    asyncio.run(run())

    assert sorted(path.read_text().splitlines()) == ['{"a":1}', '{"a":2}']


def test_file_storage_refuses_a_patch_beyond_its_limits(tmp_path):
    path = tmp_path / "cases.jsonl"
    path.write_text('{"a":1}\n')
    storage = cbrkit.io.FileStorage(
        path=path,
        source=cbrkit.io.Source(format="jsonl"),
        limits=cbrkit.limits.Limits(max_cases=1),
    )

    with pytest.raises(cbrkit.errors.Refused):
        asyncio.run(storage.patch_index(Patch(add=[{"a": 2}], expected=None)))

    assert path.read_text() == '{"a":1}\n'


async def test_jsonl_patch_checks_bytes_without_reloading(tmp_path: Path) -> None:
    path = tmp_path / "cases.jsonl"
    storage = cbrkit.io.FileStorage(
        path=path,
        source=cbrkit.io.Source(format="jsonl"),
        limits=cbrkit.limits.Limits(max_bytes=8),
    )
    addition = Patch[int, dict[str, int]](add=[{"a": 1}], expected=None)

    with patch.object(cbrkit.io._storage, "load_files") as reload_files:
        await storage.patch_index(addition)

        with pytest.raises(cbrkit.errors.Refused):
            await storage.patch_index(addition)

        reload_files.assert_not_called()

    assert path.read_bytes() == b'{"a":1}\n'


async def test_csv_patch_checks_decoded_size_before_writing(tmp_path: Path) -> None:
    path = tmp_path / "cases.csv"
    path.write_text("a\n1\n")
    storage = cbrkit.io.FileStorage(
        path=path,
        source=cbrkit.io.Source(format="csv"),
        limits=cbrkit.limits.Limits(max_bytes=60),
    )

    with pytest.raises(cbrkit.errors.Refused, match="decoded"):
        await storage.patch_index(Patch(add=[{"a": 1}] * 20, expected=None))

    assert path.read_text() == "a\n1\n"


def test_file_storage_refuses_a_file_that_changed_while_it_writes(
    tmp_path, monkeypatch
):
    path = tmp_path / "cases.jsonl"
    path.write_text('{"a":1}\n')
    storage = cbrkit.io.FileStorage(path=path, source=cbrkit.io.Source(format="jsonl"))
    contents = cbrkit.io._storage._contents

    def racing(*args):
        result = contents(*args)
        path.write_text('{"a":1}\n{"a":2}\n')

        return result

    monkeypatch.setattr(cbrkit.io._storage, "_contents", racing)

    with pytest.raises(cbrkit.errors.Conflict):
        asyncio.run(storage.patch_index(Patch(add=[{"a": 3}], expected=None)))

    assert path.read_text() == '{"a":1}\n{"a":2}\n'
