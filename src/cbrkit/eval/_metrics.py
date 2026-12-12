import itertools
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Annotated, Literal, override

from pydantic import Field

from ..schema import serializable
from ..typing import EvalMetricFunc
from ._query_metrics import (
    average_precision,
    completeness,
    correctness,
    dcg_metric,
    f1,
    hit_rate,
    hits,
    kendall_tau,
    mean_score,
    precision,
    r_precision,
    recall,
    reciprocal_rank,
)
from ._types import QueryMetricFunc

__all__ = [
    "DEFAULT_METRICS",
    "QUERY_METRICS",
    "Metric",
    "MetricName",
    "generate_metrics",
]

type MetricName = Literal[
    "hits",
    "hit_rate",
    "precision",
    "recall",
    "f1",
    "r_precision",
    "mrr",
    "map",
    "dcg",
    "dcg_burges",
    "ndcg",
    "ndcg_burges",
    "correctness",
    "completeness",
    "mean_score",
    "kendall_tau",
]
"""Names of the built-in metrics, see `Metric`."""

QUERY_METRICS: Mapping[MetricName, QueryMetricFunc] = {
    "hits": hits,
    "hit_rate": hit_rate,
    "precision": precision,
    "recall": recall,
    "f1": f1,
    "r_precision": r_precision,
    "mrr": reciprocal_rank,
    "map": average_precision,
    "dcg": dcg_metric(burges=False, normalized=False),
    "dcg_burges": dcg_metric(burges=True, normalized=False),
    "ndcg": dcg_metric(burges=False, normalized=True),
    "ndcg_burges": dcg_metric(burges=True, normalized=True),
    "correctness": correctness,
    "completeness": completeness,
    "mean_score": mean_score,
    "kendall_tau": kendall_tau,
}


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class Metric(EvalMetricFunc):
    """A built-in retrieval metric of one query, which `compute` aggregates over the queries.

    It is undefined (None) for some queries, such as `kendall_tau` with fewer than two relevant cases.
    Its text, such as `precision@5-l2`, names it in reports.

    Args:
        name: The metric.
        k: Number of top-ranked cases that count, all if None.
        relevance_level: Minimal relevance of a relevant case.

    Examples:
        >>> metric = Metric(name="ndcg", k=5, relevance_level=2)
        >>> str(metric), str(Metric(name="precision"))
        ('ndcg@5-l2', 'precision')
        >>> metric({"a": 2, "b": 1}, {"a": 0.9, "b": 0.5})
        1.0
    """

    name: MetricName
    k: Annotated[int, Field(ge=1)] | None = None
    relevance_level: int = 1

    @override
    def __str__(self) -> str:
        cutoff = "" if self.k is None else f"@{self.k}"
        level = f"-l{self.relevance_level}" if self.relevance_level != 1 else ""

        return f"{self.name}{cutoff}{level}"

    @override
    def __call__(
        self, qrel: Mapping[str, int], run: Mapping[str, float], /
    ) -> float | None:
        return QUERY_METRICS[self.name](qrel, run, self.k, self.relevance_level)


DEFAULT_METRICS: tuple[Metric, ...] = tuple(
    Metric(name=name)
    for name in (
        "precision",
        "recall",
        "f1",
        "map",
        "ndcg",
        "correctness",
        "completeness",
    )
)
"""The metrics that `compute` uses by default."""


def generate_metrics(
    names: Iterable[MetricName],
    ks: Iterable[int | None] = (None,),
    relevance_levels: Iterable[int] = (1,),
) -> list[Metric]:
    """Every combination of metric names, cutoffs, and relevance levels.

    Args:
        names: Names of the metrics.
        ks: Numbers of top-ranked cases that count, None for all.
        relevance_levels: Minimal relevance of a relevant case.

    Examples:
        >>> [str(metric) for metric in generate_metrics(["precision", "recall"], ks=[1, 5])]
        ['precision@1', 'precision@5', 'recall@1', 'recall@5']
    """
    return [
        Metric(name=name, k=k, relevance_level=level)
        for name, k, level in itertools.product(names, ks, relevance_levels)
    ]
