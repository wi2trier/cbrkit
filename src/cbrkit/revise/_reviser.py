from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from .._phase import Ranking, normalize
from ..adapt import Adaptation
from ..aio import to_thread
from ..helpers import batchify
from ..parallel import Parallel
from ..schema import PythonOnly, serializable
from ..sim import Measure
from ..typing import Batch, Float, Selection

__all__ = ["Reviser"]


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class Reviser[V = Any, S: Float = float](Ranking):
    """Assesses solutions and repairs the failing ones, the revise phase of the CBR cycle.

    After Aamodt and Plaza (1994), every solution is assessed first,
    those below `min_similarity` are repaired and assessed again,
    and those that still fail are left out.
    The measure compares whole cases, so it sees the solution of a split `cbrkit.typing.Case` and the problem of the query.
    It is the `revise` section of a `cbrkit.spec.Config`, which needs its own measure of the quality of solutions.
    It keeps the best solutions by the fields of `cbrkit.retrieve.Ranking`.

    Args:
        measure: Quality of a solution for its query.
        repair: Adapts a failing solution to its query before it is assessed again, any adaptation of `cbrkit.adapt`,
            needs a `min_similarity` that tells the failing solutions.
        min_similarity: Minimal quality of an accepted solution, every solution is accepted if None.
        parallel: Runs chunks of pairs in parallel, in the current thread by default.

    Raises:
        ValueError: If a repair is given without a `min_similarity`.

    Examples:
        >>> from cbrkit.adapt.generic import Null
        >>> from cbrkit.aio import run_sync
        >>> from cbrkit.sim.generic import Equality
        >>> from cbrkit.typing import Batch
        >>> run_sync(Reviser(measure=Equality(), min_similarity=1.0)([Batch({0: "a", 1: "b"}, "a")]))[0][:2]
        ({0: 'a', 1: 'b'}, {0: 1.0})
        >>> run_sync(Reviser(measure=Equality(), repair=Null(target="query"), min_similarity=1.0)([Batch({0: "a", 1: "b"}, "a")]))[0][:2]
        ({0: 'a', 1: 'a'}, {0: 1.0, 1: 1.0})
    """

    measure: Measure[V, S]
    repair: Adaptation[V] | None = None
    parallel: PythonOnly[Parallel] = field(default_factory=Parallel)

    def __post_init__(self) -> None:
        if self.repair is not None and self.min_similarity is None:
            raise ValueError(
                "A repair needs a min_similarity that tells the failing solutions"
            )

    async def __call__[K](
        self, batches: Sequence[Batch[K, V]], /
    ) -> list[Selection[K, V, S]]:
        return await to_thread(self._revise, batches)

    def _revise[K](self, batches: Sequence[Batch[K, V]]) -> list[Selection[K, V, S]]:
        score = batchify(self.measure)
        scores = self.parallel.map(batches, score)
        casebases = [dict(casebase) for casebase, _ in batches]

        if self.repair is not None and self.min_similarity is not None:
            # the same (normalized) scores as the final selection
            assessed = [
                normalize(similarities) if self.normalize_scores else similarities
                for similarities in scores
            ]
            failing = [
                Batch(
                    {
                        key: case
                        for key, case in casebase.items()
                        if float(similarities[key]) < self.min_similarity
                    },
                    query,
                )
                for (casebase, query), similarities in zip(
                    batches, assessed, strict=True
                )
            ]
            repaired = [
                Batch(cases, query)
                for cases, (_, query) in zip(
                    self.parallel.map(failing, batchify(self.repair)),
                    failing,
                    strict=True,
                )
            ]
            rescored = self.parallel.map(repaired, score)

            for casebase, similarities, (cases, _), new in zip(
                casebases, scores, repaired, rescored, strict=True
            ):
                casebase.update(cases)
                similarities.update(new)

        return self.select(zip(casebases, scores, strict=True))
