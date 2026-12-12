import asyncio

import pytest

import cbrkit
from cbrkit.errors import Conflict
from cbrkit.model import Changes, apply, replan
from cbrkit.retain import Retainer
from cbrkit.sim.numbers import Linear
from cbrkit.typing import Add, Batch, Case, Patch, Remove, Update


def test_retain_after_the_other_phases(medium_casebase, simple_query, sim_func_simple):
    storage = cbrkit.indexable.InMemory(medium_casebase, key_type=int)
    result = cbrkit.cycle.run_query_sync(
        storage,
        simple_query,
        cbrkit.retrieve.Retriever(measure=sim_func_simple, limit=2),
        cbrkit.reuse.Reuser(
            limit=None,
            adaptation=cbrkit.adapt.AttributeValueAdaptation(
                attributes={"price": cbrkit.adapt.numbers.Aggregate()}
            ),
            measure=sim_func_simple,
        ),
        cbrkit.revise.Reviser(measure=sim_func_simple),
    )
    changes = asyncio.run(
        replan(
            Retainer(measure=sim_func_simple).plan,
            storage,
            [Batch(result.casebase, result.query)],
        )
    )

    assert [change.key for change in changes.items] == [3, 4]
    assert len(asyncio.run(storage.get_index())) == 5


def test_retain_merges_duplicates_and_is_replanned_on_conflicts():
    storage = cbrkit.indexable.InMemory({0: 1.0, 1: 5.0}, key_type=int)
    retainer = Retainer(
        measure=Linear(max_distance=10),
        duplicate=0.99,
        merge=cbrkit.adapt.numbers.Aggregate(),
    )
    batches = [Batch({"a": 1.05, "b": 1.0, "c": 9.0}, 1.0)]
    stored = asyncio.run(storage.get_index())
    changes = retainer.plan(stored, batches)

    assert [(c.op, c.key) for c in changes.items] == [("update", 0), ("add", None)]
    assert isinstance(changes.items[0], Update)
    assert changes.items[0].value == pytest.approx(1.0125)

    asyncio.run(storage.patch_index(Patch(upsert={2: 9.0}, expected=None)))

    with pytest.raises(Conflict):
        asyncio.run(apply(storage, changes, stored))

    applied = asyncio.run(replan(retainer.plan, storage, batches))

    assert [(c.op, c.rule) for c in applied.items] == [
        ("update", "duplicate"),
        ("update", "duplicate"),
    ]
    assert dict(asyncio.run(storage.get_index())) == {
        0: pytest.approx(1.0125),
        1: 5.0,
        2: 9.0,
    }


def test_retain_split_cases_by_their_problems():
    storage = cbrkit.indexable.InMemory(
        {0: Case(problem=1.0, solution="small")}, key_type=int
    )
    result = cbrkit.cycle.run_query_sync(
        storage,
        Case(problem=1.0),
        cbrkit.retrieve.Retriever(measure=Linear(max_distance=10), limit=1),
        cbrkit.reuse.Reuser(
            limit=None,
            adaptation=lambda case, query: Case(
                problem=case.problem, solution=f"{case.solution}!"
            ),
            measure=Linear(max_distance=10),
        ),
    )
    changes = asyncio.run(
        replan(
            Retainer(measure=Linear(max_distance=10), duplicate=1.0).plan,
            storage,
            [Batch(result.casebase, result.query)],
        )
    )

    assert not changes.items
    assert asyncio.run(storage.get_index()) == {0: Case(problem=1.0, solution="small")}


def test_maintenance_merges_duplicates_and_removes_by_competence():
    # 0, 1 and 2 solve each other, 3 is an outlier and 4 duplicates 0
    storage = cbrkit.indexable.InMemory(
        {0: 1.0, 1: 1.3, 2: 1.6, 3: 9.0, 4: 1.01}, key_type=int
    )
    maintainer = cbrkit.maintain.Maintainer(
        measure=Linear(max_distance=10),
        duplicate=0.99,
        merge=cbrkit.adapt.numbers.Aggregate(),
        competence=0.9,
        remove=frozenset({"auxiliary", "support", "spanning"}),
    )

    changes = maintainer.plan(asyncio.run(storage.get_index()), uses={1: 5})

    assert [(c.op, c.key, c.rule) for c in changes.items] == [
        ("update", 0, "duplicate"),
        ("remove", 4, "duplicate"),
        ("remove", 2, "competence"),
        ("remove", 1, "competence"),
    ]
    assert {a.key: a.category for a in changes.reviews}[3] == "pivotal"

    applied = asyncio.run(replan(maintainer.plan, storage, uses={1: 5}))

    assert applied.applied
    assert dict(asyncio.run(storage.get_index())) == {0: 1.005, 3: 9.0}


def test_maintenance_keeps_partitions_separate_at_zero() -> None:
    changes = cbrkit.maintain.Maintainer[int, int](
        measure=cbrkit.sim.generic.Equality(), duplicate=0, partition=lambda x: x % 2
    ).plan({0: 0, 1: 1, 2: 2})

    assert [change.key for change in changes.items] == [2]


def test_maintenance_removes_inconsistent_cases():
    # problems are the first, solutions the second value, case 1 has a deviating solution
    cases = {0: (1.0, 1.0), 1: (1.1, 9.0), 2: (1.2, 1.2)}

    def problem(case: tuple[float, float], query: tuple[float, float]) -> float:
        return Linear(max_distance=10)(case[0], query[0])

    def solution(case: tuple[float, float], query: tuple[float, float]) -> float:
        return Linear(max_distance=10)(case[1], query[1])

    maintainer = cbrkit.maintain.Maintainer(
        measure=problem, competence=0.9, solution_measure=solution, consistency=0.5
    )
    unresolved = maintainer.plan({0: cases[0], 1: cases[1]})

    assert not unresolved.items
    assert len(unresolved.reviews) == 2

    changes = maintainer.plan(cases)

    assert [(c.op, c.key, c.rule) for c in changes.items] == [
        ("remove", 1, "consistency")
    ]


def test_competence_categories_follow_smyth_and_keane():
    # 0 covers 1 and 2, which only cover themselves and 0, so they are auxiliary,
    # and 0 supports them since they solve it and their coverage is part of its own
    reviews = (
        cbrkit.maintain.Maintainer(measure=Linear(max_distance=10), competence=0.85)
        .plan({0: 5.0, 1: 4.0, 2: 6.0, 3: 20.0})
        .reviews
    )

    assert [a.category for a in reviews] == [
        "support",
        "auxiliary",
        "auxiliary",
        "pivotal",
    ]


@pytest.mark.parametrize(
    "second",
    [
        Update(key=0, value="b", rule="duplicate", reason=""),
        Remove(key=0, rule="competence", reason=""),
    ],
)
def test_changes_refuse_changing_a_case_twice(second):
    changes = Changes[int, str](
        items=(Update(key=0, value="a", rule="duplicate", reason=""), second)
    )

    with pytest.raises(ValueError, match="twice"):
        asyncio.run(
            apply(cbrkit.indexable.InMemory({0: "x"}, key_type=int), changes, None)
        )


def test_keyed_additions_insert_or_conflict():
    storage = cbrkit.indexable.InMemory({0: "x"}, key_type=int)
    changes = Changes[int, str](
        items=(Add(key=5, value="y", reason=""), Add(value="z", reason=""))
    )

    assert [
        change.key for change in asyncio.run(apply(storage, changes, None)).items
    ] == [
        5,
        6,
    ]

    with pytest.raises(Conflict):
        asyncio.run(
            apply(
                storage,
                Changes[int, str](items=(Add(key=0, value="y", reason=""),)),
                None,
            )
        )


def test_retain_deduplicates_within_a_run():
    retainer = Retainer(measure=lambda case, query: float(case == query), duplicate=1.0)
    changes = retainer.plan({}, [Batch({0: "a"}, "q"), Batch({0: "a", 1: "b"}, "q")])

    assert [c.value for c in changes.items if isinstance(c, Add)] == ["a", "b"]
