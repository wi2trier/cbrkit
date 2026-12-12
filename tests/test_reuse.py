from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

import anyio
import pytest
from pydantic import JsonValue, TypeAdapter
from pydantic_core import from_json

import cbrkit


def adapt_int(case: int, query: int) -> int:
    if case > query:
        return case - query

    return case + query


def test_reuse_simple(car_query):
    case = {
        "price": 12000,
        "year": 2008,
        "manufacturer": "audi",
        "make": "a6",
        "miles": 150000,
    }

    reuse_func = cbrkit.reuse.Reuser(
        limit=None,
        adaptation=cbrkit.adapt.AttributeValueAdaptation(
            attributes={
                "price": adapt_int,
                "make": cbrkit.adapt.strings.RegexAdaptation(
                    case_pattern="a[0-9]", query_pattern="a[0-9]", replacement="a4"
                ),
                "manufacturer": cbrkit.adapt.strings.RegexAdaptation(
                    case_pattern="(audi)", query_pattern="audi", replacement=r"\1-\1"
                ),
                "miles": cbrkit.adapt.numbers.Aggregate(),
            }
        ),
        measure=cbrkit.sim.AttributeValue(
            attributes={
                "price": cbrkit.sim.numbers.Linear(max_distance=100000),
                "year": cbrkit.sim.numbers.Linear(max_distance=50),
                "make": cbrkit.sim.strings.Levenshtein(),
                "miles": cbrkit.sim.numbers.Linear(max_distance=100000),
            }
        ),
    )

    result = cbrkit.cycle.run_query_sync({"case": case}, car_query, reuse_func)

    assert result.casebase["case"] == {
        "price": 2000,
        "year": 2008,
        "manufacturer": "audi-audi",
        "make": "a4",
        "miles": 125000,
    }


def custom_adapt(case: dict[str, Any], query: dict[str, Any]) -> dict[str, Any]:
    adapted = {
        "price": case["price"] - query["price"],
        "year": case["year"],
        "manufacturer": f"{case['manufacturer']}-{query['year']}",
        "make": case["make"],
        "miles": (case["miles"] + query["miles"]) // 2,
    }

    return adapted


def test_reuse_custom(car_query):
    case = {
        "price": 12000,
        "year": 2008,
        "manufacturer": "audi",
        "make": "a6",
        "miles": 150000,
    }

    reuse_func = cbrkit.reuse.Reuser(
        limit=None,
        adaptation=custom_adapt,
        measure=cbrkit.sim.AttributeValue(
            attributes={
                "price": cbrkit.sim.numbers.Linear(max_distance=100000),
                "year": cbrkit.sim.numbers.Linear(max_distance=50),
                "make": cbrkit.sim.strings.Levenshtein(),
                "miles": cbrkit.sim.numbers.Linear(max_distance=100000),
            }
        ),
    )

    result = cbrkit.cycle.run_query_sync({"case": case}, car_query, reuse_func)

    assert result.casebase["case"] == {
        "price": 2000,
        "year": 2008,
        "manufacturer": "audi-2010",
        "make": "a6",
        "miles": 125000,
    }


def test_reuse_nested(cars_yaml_casebase):
    query = {
        "miles": 100000,
        "model": {
            "manufacturer": "audi",
            "make": "a4",
        },
    }
    full_casebase: Mapping[int, Any] = cars_yaml_casebase
    casebase = {key: full_casebase[key] for key in list(full_casebase.keys())[:10]}

    reuse_func = cbrkit.reuse.Reuser(
        limit=None,
        adaptation=cbrkit.adapt.AttributeValueAdaptation(
            attributes={
                "miles": cbrkit.adapt.numbers.Aggregate(),
                "model": cbrkit.adapt.AttributeValueAdaptation(
                    attributes={
                        "make": cbrkit.adapt.strings.RegexAdaptation(
                            case_pattern="v.*", query_pattern=".*", replacement="vclass"
                        ),
                        "manufacturer": cbrkit.adapt.strings.RegexAdaptation(
                            case_pattern="mercedes-benz",
                            query_pattern=".*",
                            replacement="mercedes",
                        ),
                    }
                ),
            }
        ),
        measure=cbrkit.sim.AttributeValue(
            attributes={
                "miles": cbrkit.sim.numbers.Linear(max_distance=100000),
                "model": cbrkit.sim.AttributeValue(
                    attributes={
                        "make": cbrkit.sim.strings.Levenshtein(),
                        "manufacturer": cbrkit.sim.strings.Levenshtein(),
                    }
                ),
            }
        ),
    )

    result = cbrkit.cycle.run_query_sync(casebase, query, reuse_func)

    assert len(result.casebase) == len(casebase)
    assert result.casebase[0]["model"] == {
        "make": "vclass",
        "manufacturer": "mercedes",
    }


def test_reuse_does_not_mutate_casebase() -> None:
    """Adaptation must not write back into the casebase it was retrieved from."""
    casebase = {"a": {"price": 10, "model": {"make": "vw"}}}
    query = {"price": 30, "model": {"make": "audi"}}
    original = {"price": 10, "model": {"make": "vw"}}

    reuse_func = cbrkit.reuse.Reuser(
        limit=None,
        adaptation=cbrkit.adapt.AttributeValueAdaptation(
            attributes={
                "price": cbrkit.adapt.numbers.Aggregate(),
                "model": cbrkit.adapt.AttributeValueAdaptation(
                    attributes={"make": lambda case, query: query}
                ),
            }
        ),
        measure=lambda x, y: 1.0,
    )

    result = cbrkit.cycle.run_query_sync(casebase, query, reuse_func)

    assert casebase["a"] == original
    assert casebase["a"]["model"] is not result.casebase["a"]["model"]
    assert result.casebase["a"] == {"price": 20.0, "model": {"make": "audi"}}


def test_rewrite_validates_and_types_its_answers() -> None:
    @dataclass(frozen=True)
    class Inner:
        n: int

    @dataclass(frozen=True)
    class Plan:
        when: date
        inner: Inner

    requested: list[Any] = []

    async def model[T](prompts: Sequence[str], response_type: type[T]) -> Sequence[T]:
        requested.append(response_type)
        answer = (
            7 if response_type is int else {"when": "2026-01-02", "inner": {"n": 3}}
        )

        return [TypeAdapter(response_type).validate_python(answer) for _ in prompts]

    partial = cbrkit.adapt.llm.Rewrite(
        model=model, instructions="", attributes=["when", "inner"]
    )
    plan = Plan(when=date(2025, 1, 1), inner=Inner(1))

    assert partial(plan, plan) == Plan(when=date(2026, 1, 2), inner=Inner(3))

    with pytest.raises(TypeError):
        cbrkit.adapt.llm.Rewrite(model=model, instructions="", attributes=["x"]).batch(
            [("abc", "abc")]
        )

    assert requested == [dict[str, JsonValue]]

    whole = cbrkit.adapt.llm.Rewrite(model=model, instructions="")

    assert whole.batch([(1, 2), (3, 4)]) == [7, 7]
    assert requested[1:] == [int]


def test_rewrite_calls_the_model_one_group_at_a_time() -> None:
    in_flight: list[type[Any]] = []
    peaks: list[int] = []

    async def model[T](prompts: Sequence[str], response_type: type[T]) -> Sequence[T]:
        in_flight.append(response_type)
        peaks.append(len(in_flight))
        await anyio.sleep(0.01)
        in_flight.remove(response_type)

        return [response_type() for _ in prompts]

    rewrite = cbrkit.adapt.llm.Rewrite(model=model, instructions="")

    assert rewrite.batch([(1, 2), ("a", "b")]) == [0, ""]
    assert peaks == [1, 1]


def test_adaptations_validate_at_construction() -> None:
    with pytest.raises(ValueError):
        cbrkit.adapt.strings.RegexAdaptation(
            case_pattern="(", query_pattern="a", replacement="b"
        )

    with pytest.raises(ValueError):
        cbrkit.adapt.generic.Null(**from_json('{"target": "x"}'))

    regex = cbrkit.adapt.strings.RegexAdaptation(
        case_pattern="a", query_pattern="b", replacement="c"
    )

    assert regex.endpos is None
    assert regex("a", "b") == "c"
