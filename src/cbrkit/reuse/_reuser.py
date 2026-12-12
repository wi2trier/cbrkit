from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from .._phase import Ranking, problems, reused
from ..adapt import Adaptation
from ..aio import to_thread
from ..helpers import batchify
from ..parallel import Parallel
from ..schema import PythonOnly, serializable
from ..sim import Measure
from ..typing import Batch, Float, Selection

__all__ = ["Reuser"]


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class Reuser[V = Any, S: Float = float](Ranking):
    """Adapts every case to the query and scores the adapted cases, the reuse phase of the CBR cycle.

    An unsplit case is scored as adapted.
    A split `cbrkit.typing.Case` reuses the adapted solution for the problem of the query
    and is scored by the similarity of its source problem to the query,
    since its new problem is the one of the query.
    It is the `reuse` section of a `cbrkit.spec.Config`.
    It keeps the best adapted cases by the fields of `cbrkit.retrieve.Ranking`,
    the one best by default, since reuse proposes the solution of the new problem,
    which revise assesses and retain learns, after Aamodt and Plaza (1994).

    Args:
        adaptation: Adapts a case to the query, any adaptation of `cbrkit.adapt` for unsplit cases.
            It gets a split `cbrkit.typing.Case` and its query as they are,
            so only `cbrkit.adapt.llm.Rewrite` and your own functions that read its `solution` adapt those.
        limit: Number of solutions it proposes per query, every adapted case if None.
        measure: Similarity of a problem to the one of the query.
        parallel: Runs chunks of pairs in parallel, in the current thread by default.

    Examples:
        >>> from cbrkit.adapt.generic import Null
        >>> from cbrkit.aio import run_sync
        >>> from cbrkit.typing import Batch, Case
        >>> from cbrkit.sim.generic import Equality
        >>> run_sync(Reuser(adaptation=Null(target="query"), measure=Equality())([Batch({"a": "x"}, "y")]))[0][:2]
        ({'a': 'y'}, {'a': 1.0})
        >>> upper = lambda case, query: Case(problem=case.problem, solution=case.solution.upper())
        >>> run_sync(Reuser(adaptation=upper, measure=Equality())([Batch({"a": Case(problem="x", solution="fix")}, Case(problem="y"))]))[0][:2]
        ({'a': Case(problem='y', solution='FIX')}, {'a': 0.0})
    """

    adaptation: Adaptation[V]
    limit: int | None = 1
    measure: Measure[Any, S]
    parallel: PythonOnly[Parallel] = field(default_factory=Parallel)

    async def __call__[K](
        self, batches: Sequence[Batch[K, V]], /
    ) -> list[Selection[K, V, S]]:
        return await to_thread(self._reuse, batches)

    def _reuse[K](self, batches: Sequence[Batch[K, V]]) -> list[Selection[K, V, S]]:
        adapted = self.parallel.map(batches, batchify(self.adaptation))
        reuses: list[dict[K, V]] = []
        scoring: list[Batch[K, Any]] = []

        for (casebase, query), cases in zip(batches, adapted, strict=True):
            kept: dict[K, V] = {}
            scored: dict[K, Any] = {}

            for key, case in casebase.items():
                kept[key], scored[key] = reused(case, query, cases[key])

            reuses.append(kept)
            scoring.append(Batch(scored, query))

        scores = self.parallel.map(problems(scoring), batchify(self.measure))

        return self.select(zip(reuses, scores, strict=True))
