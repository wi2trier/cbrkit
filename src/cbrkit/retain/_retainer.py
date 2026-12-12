import copy
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass, field
from typing import Any

from .._util import group_of, partitions, sorted_keys
from ..adapt import Adaptation
from ..helpers import batchify
from ..model import Changes
from ..parallel import Parallel
from ..schema import PythonOnly, serializable
from ..sim import Measure
from ..typing import Add, Batch, Casebase, Float, Update, problem

__all__ = ["Retainer"]


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class Retainer[K = Any, V = Any]:
    """Plans the changes that store the solutions that revise accepted, the retain phase of the CBR cycle.

    A run adds every solution of every query under a new key,
    unless it duplicates a stored case or an earlier solution of the run by the similarity of their problems, which a `merge` combines it with,
    the narrow retention of Aamodt and Plaza (1994) that integrates one solved problem.
    The keys of the solutions are not compared with the stored keys, so any keys do.
    A `partition` keeps cases apart that must never count as duplicates although their problems are alike,
    such as runs that passed and runs that failed on the same task.
    Revise assesses and retain only stores, so it follows a `cbrkit.revise.Reviser`,
    and retrieved cases solve other problems, so it follows a `cbrkit.reuse.Reuser` that keeps the solutions to store, such as the best one,
    as `cbrkit.system.System.cycle` does.
    It is no function of `cbrkit.cycle` but a pure planner:
    `plan` plans the changes on the stored cases it is given, and `cbrkit.model.replan` applies them to a storage
    as one mutation, planned again if the storage changed in between.
    Maintaining the whole case base is a separate activity, see `cbrkit.maintain`.
    It is the `retain` section of a `cbrkit.spec.Config`.

    Args:
        measure: Similarity of the problem of a stored case to that of a solution, needed for duplicates.
        duplicate: Similarity from which a solution duplicates a stored case, duplicates are stored if None.
        merge: Combines a stored case (the case) with a solution that duplicates it (the query),
            any adaptation of `cbrkit.adapt`, such as `cbrkit.adapt.generic.Null("query")` to replace it.
            A duplicate solution changes nothing if None.
        partition: The group of a case, duplicates are only searched among the stored cases of the group of the solution,
            such as `lambda run: run.passed`, all cases form one group if None.
            It is not serialized, so a `cbrkit.system.System` built from a configuration has none unless it is set on its retainer.
        parallel: Runs chunks of pairs in parallel, in the current thread by default.

    Raises:
        ValueError: If a duplicate threshold is given without a measure.

    Examples:
        >>> import asyncio
        >>> from cbrkit.indexable import InMemory
        >>> from cbrkit.model import replan
        >>> from cbrkit.sim.generic import Equality
        >>> from cbrkit.typing import Batch
        >>> storage = InMemory({0: "a"}, key_type=int)
        >>> retainer = Retainer(measure=Equality(), duplicate=1.0)
        >>> changes = asyncio.run(replan(retainer.plan, storage, [Batch({0: "a", 1: "b"}, "b")]))
        >>> [(change.key, change.reason) for change in changes.items]
        [(1, 'The solution duplicates no stored case.')]
        >>> dict(asyncio.run(storage.get_index()))
        {0: 'a', 1: 'b'}
    """

    measure: Measure[Any, Float] | None = None
    duplicate: float | None = None
    merge: Adaptation[V] | None = None
    partition: PythonOnly[Callable[[V], Hashable] | None] = None
    parallel: PythonOnly[Parallel] = field(default_factory=Parallel)

    def __post_init__(self) -> None:
        if self.duplicate is not None and self.measure is None:
            raise ValueError("A duplicate threshold needs a measure")

    @property
    def destructive(self) -> bool:
        """Whether a run may replace stored cases."""
        return self.duplicate is not None and self.merge is not None

    def plan(
        self, stored: Casebase[K, V], batches: Sequence[Batch[Any, V]]
    ) -> Changes[K, V]:
        """Plans the changes of a run on the stored cases without applying them, such as for a dry run.

        Args:
            stored: The stored cases, which the changes expect the storage to hold.
            batches: The accepted solutions with their queries, such as the result of a `cbrkit.revise.Reviser`.

        Examples:
            >>> from cbrkit.sim.generic import Equality
            >>> from cbrkit.typing import Batch
            >>> retainer = Retainer(measure=Equality(), duplicate=1.0)
            >>> [change.reason for change in retainer.plan({0: "a"}, [Batch({0: "a", 1: "b"}, "b")]).items]
            ['The solution duplicates no stored case.']
        """
        solutions = [case for casebase, _ in batches for case in casebase.values()]

        if self.duplicate is None or self.measure is None:
            return Changes(
                items=tuple(
                    Add(
                        value=case,
                        rule="solution",
                        reason="The solution is accepted.",
                    )
                    for case in solutions
                )
            )

        merge = self.merge
        changes: list[Add[K, V] | Update[K, V]] = []
        updates: dict[K, int] = {}
        added: dict[Hashable, dict[int, Add[K, V]]] = {}
        groups = {
            group: {key: problem(case) for key, case in cases.items()}
            for group, cases in partitions(stored, self.partition).items()
        }
        scored = self.parallel.map(
            [
                Batch(
                    groups.get(group_of(self.partition, case), {}),
                    problem(case),
                )
                for case in solutions
            ],
            batchify(self.measure),
        )

        for case, scores in zip(solutions, scored, strict=True):
            key = max(
                sorted_keys(scores), key=lambda key: float(scores[key]), default=None
            )

            if key is None or float(scores[key]) < self.duplicate:
                earlier = added.setdefault(group_of(self.partition, case), {})
                twin = next(
                    (
                        idx
                        for idx, sim in zip(
                            earlier,
                            batchify(self.measure)(
                                [
                                    (problem(other.value), problem(case))
                                    for other in earlier.values()
                                ]
                            ),
                            strict=True,
                        )
                        if float(sim) >= self.duplicate
                    ),
                    None,
                )

                if twin is None:
                    earlier[len(changes)] = add = Add(
                        value=case,
                        rule="solution",
                        reason="The solution duplicates no stored case.",
                    )
                    changes.append(add)
                elif merge is not None:
                    changes[twin] = earlier[twin] = copy.replace(
                        earlier[twin], value=merge(earlier[twin].value, case)
                    )

                continue

            if merge is None:
                continue

            value = float(scores[key])
            duplication = (
                f"The solution duplicates case {key!r} with a similarity of {value:.3f},"
                f" at least {self.duplicate}"
            )

            if key in updates:
                current = changes[updates[key]]
                assert isinstance(current, Update)
                changes[updates[key]] = copy.replace(
                    current,
                    value=merge(current.value, case),
                    reason=f"{current.reason} {duplication}, so it is merged as well.",
                )
            else:
                updates[key] = len(changes)
                changes.append(
                    Update(
                        key=key,
                        value=merge(stored[key], case),
                        rule="duplicate",
                        reason=f"{duplication}, so it is merged into it.",
                        score=value,
                        related=(key,),
                    )
                )

        return Changes(items=tuple(changes))
