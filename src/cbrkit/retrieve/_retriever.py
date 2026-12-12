from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from .._phase import Ranking, problems
from ..aio import to_thread
from ..helpers import batchify
from ..parallel import Parallel
from ..schema import PythonOnly, serializable
from ..sim import Measure
from ..typing import Batch, Float, Selection

__all__ = ["Retriever"]


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class Retriever[V, S: Float](Ranking):
    """Retrieves the cases most similar to the query, the retrieve phase of the CBR cycle.

    It compares the problems of the cases and the query, see `cbrkit.typing.Case`.
    It flattens all (casebase, query) batches into a single list of pairwise
    comparisons and evaluates them together using the similarity function,
    in parallel chunks of pairs with a `cbrkit.parallel.Parallel` executor.
    To parallelize across batches instead (i.e., process each (casebase, query)
    pair independently), wrap it with `Distribute`.
    It is the `retrieve` section of a `cbrkit.spec.Config`.
    It keeps the best cases by the fields of `cbrkit.retrieve.Ranking`.
    It computes in a worker thread, so its measure may embed or generate with `cbrkit.aio.run_sync`.

    Args:
        measure: Similarity of the problem of a case to that of the query.
        parallel: Runs chunks of pairs in parallel, in the current thread by default.

    Examples:
        >>> import cbrkit
        >>> retriever = cbrkit.retrieve.Retriever(
        ...     measure=cbrkit.sim.AttributeValue(
        ...         attributes={
        ...             "price": cbrkit.sim.numbers.Linear(max_distance=100000),
        ...             "year": cbrkit.sim.numbers.Linear(max_distance=50),
        ...         },
        ...     ),
        ...     limit=10,
        ... )
    """

    measure: Measure[Any, S]
    parallel: PythonOnly[Parallel] = field(default_factory=Parallel)

    async def __call__[K](
        self, batches: Sequence[Batch[K, V]], /
    ) -> list[Selection[K, V, S]]:
        return await to_thread(self._retrieve, batches)

    def _retrieve[K](self, batches: Sequence[Batch[K, V]]) -> list[Selection[K, V, S]]:
        scores = self.parallel.map(problems(batches), batchify(self.measure))

        return self.select_scores(batches, scores)
