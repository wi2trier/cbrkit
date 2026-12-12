"""Reranking of retrieved cases by a scoring function of a rerank model."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ..._phase import Ranking, problems
from ...aio import gather
from ...typing import Batch, Case, Casebase, RerankFunc, Selection, SimMap

__all__ = ["Rerank"]


@dataclass(slots=True, frozen=True, kw_only=True)
class Rerank(Ranking):
    """Rescores the cases that a preceding function retrieved with a rerank model.

    Chain it after a retriever in `cbrkit.cycle.run_query`,
    where the upstream retriever supplies the candidate cases that the model rescores,
    one call of the model per query, which receives the `limit` so an endpoint returns only the best documents.
    Split cases are compared by their problems, see `cbrkit.typing.Case`.
    The model must score documents by their position, otherwise it raises a `ValueError`.

    Args:
        model: Scores the documents for a query, such as `CrossEncoder` or `HTTP`.

    Examples:
        >>> import asyncio
        >>> async def length(query, documents, /, limit=None):
        ...     return {i: -abs(len(d) - len(query)) for i, d in enumerate(documents)}
        >>> rerank = Rerank(model=length, limit=1)
        >>> from cbrkit.typing import Batch
        >>> asyncio.run(rerank([Batch({"a": "xxxx", "b": "xx"}, "xx")]))[0].similarities
        {'b': 0}
    """

    model: RerankFunc

    async def __call__[K, V: str | Case[str, Any]](
        self, batches: Sequence[Batch[K, V]], /
    ) -> Sequence[Selection[K, V]]:
        scores = await gather(
            lambda problem: self._rerank(problem.casebase, problem.query),
            problems(batches),
        )

        return self.select_scores(batches, scores)

    async def _rerank[K](
        self, casebase: Casebase[K, str], query: str
    ) -> SimMap[K, float]:
        if not casebase:
            return {}

        keys = list(casebase)
        scores = await self.model(query, list(casebase.values()), limit=self.limit)

        if invalid := [index for index in scores if not 0 <= index < len(keys)]:
            raise ValueError(
                f"The rerank model scored documents {invalid} of {len(keys)}"
            )

        return {keys[index]: score for index, score in scores.items()}
