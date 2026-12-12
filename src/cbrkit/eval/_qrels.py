import math
from collections.abc import Callable, Mapping
from typing import Literal

from .._util import sim_map2ranking
from ..typing import Float
from ._types import QueryCaseMatrix

__all__ = ["similarities_to_qrels"]

_ROUNDERS: Mapping[str, Callable[[float], int]] = {
    "floor": math.floor,
    "ceil": math.ceil,
    "nearest": lambda value: math.floor(value + 0.5),
}


def similarities_to_qrels[Q, C, S: Float](
    similarities: QueryCaseMatrix[Q, C, S],
    max_qrel: int | None = None,
    min_qrel: int = 1,
    round_mode: Literal["floor", "ceil", "nearest"] = "nearest",
    auto_scale: bool = True,
) -> QueryCaseMatrix[Q, C, int]:
    """Convert float similarity scores to integer relevance judgments.

    Args:
        similarities: Similarities of the cases for every query.
        max_qrel: Largest relevance, which the most similar case gets,
            the cases are ranked from `min_qrel` upwards by their order if None.
        min_qrel: Smallest relevance.
        round_mode: How scaled similarities are rounded to relevances.
        auto_scale: Scale by the smallest and largest similarity instead of between 0 and 1.

    Raises:
        ValueError: If `round_mode` is unknown.

    Examples:
        >>> similarities_to_qrels({"q": {"a": 0.9, "b": 0.2, "c": 0.5}})
        {'q': {'b': 1, 'c': 2, 'a': 3}}
        >>> similarities_to_qrels({"q": {"a": 0.9, "b": 0.2, "c": 0.5}}, max_qrel=2)
        {'q': {'a': 2, 'b': 1, 'c': 1}}
        >>> similarities_to_qrels({"q": {}}, max_qrel=2)
        {'q': {}}
    """
    if (rounder := _ROUNDERS.get(round_mode)) is None:
        raise ValueError(f"Invalid rounding mode: {round_mode!r}")

    if max_qrel is None:
        return {
            query: {
                case: rank
                for rank, case in enumerate(
                    reversed(sim_map2ranking(case_sims)),
                    start=min_qrel,
                )
            }
            for query, case_sims in similarities.items()
        }

    min_sim, max_sim = 0.0, 1.0

    if auto_scale and (
        values := [
            float(sim) for sims in similarities.values() for sim in sims.values()
        ]
    ):
        min_sim, max_sim = min(values), max(values)

    def relevance(sim: S) -> int:
        normalized = (
            (float(sim) - min_sim) / (max_sim - min_sim) if max_sim != min_sim else 0.0
        )
        return rounder(normalized * (max_qrel - min_qrel) + min_qrel)

    return {
        query: {case: relevance(sim) for case, sim in case_sims.items()}
        for query, case_sims in similarities.items()
    }
