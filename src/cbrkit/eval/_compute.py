import logging
import statistics
from collections.abc import Callable, Mapping, Sequence

from ..typing import EvalMetricFunc, Float, ScoreMetricFunc
from ._metrics import DEFAULT_METRICS
from ._types import QueryCaseMatrix

__all__ = ["compute", "compute_score_metrics"]

logger = logging.getLogger(__name__)


def _aggregate(
    scores: Sequence[float], aggregation: Callable[[Sequence[float]], float]
) -> float:
    """The aggregated scores of a metric over the queries, NaN if there are none."""
    return aggregation(scores) if scores else float("nan")


def compute_score_metrics[Q, C](
    expected: QueryCaseMatrix[Q, C, Float],
    actual: QueryCaseMatrix[Q, C, Float],
    metrics: Sequence[ScoreMetricFunc],
    aggregation: Callable[[Sequence[float]], float] = statistics.fmean,
) -> dict[ScoreMetricFunc, float]:
    """Evaluate scores against expected scores, the counterpart of `compute` for scores instead of rankings.

    Every metric receives the scores of the cases of a query that both matrices contain,
    and its values over the shared queries are aggregated, NaN if there is none.

    Args:
        expected: Expected score of the cases for every query.
        actual: Actual score of the cases for every query, such as their similarities.
        metrics: Hashable functions of the expected and the actual scores, which key the results.
        aggregation: Aggregates the values of a metric over the queries.

    Examples:
        >>> def error(expected, actual):
        ...     return max(abs(x - y) for x, y in zip(expected, actual))
        >>> compute_score_metrics({"q": {"a": 1.0, "b": 0.5}}, {"q": {"a": 0.75, "c": 0.0}}, [error])[error]
        0.25
    """
    if not metrics:
        return {}

    scores: list[tuple[ScoreMetricFunc, list[float]]] = [
        (metric, []) for metric in metrics
    ]

    for query in expected.keys() & actual.keys():
        expected_cases, actual_cases = expected[query], actual[query]
        cases = sorted(expected_cases.keys() & actual_cases.keys(), key=str)
        targets = tuple(float(expected_cases[case]) for case in cases)
        predictions = tuple(float(actual_cases[case]) for case in cases)

        for metric, values in scores:
            values.append(metric(targets, predictions))

    return {metric: _aggregate(values, aggregation) for metric, values in scores}


def _texts[C, T](cases: Mapping[C, T]) -> dict[str, T]:
    """The cases by their text, which must tell them apart."""
    texts = {str(case): value for case, value in cases.items()}

    if len(texts) < len(cases):
        raise ValueError("The cases of a query must differ as text")

    return texts


def compute[Q, C, S: Float](
    qrels: QueryCaseMatrix[Q, C, int],
    run: QueryCaseMatrix[Q, C, S],
    metrics: Sequence[EvalMetricFunc] = DEFAULT_METRICS,
    aggregation: Callable[[Sequence[float]], float] = statistics.fmean,
) -> dict[EvalMetricFunc, float]:
    """Evaluate retrieval results against relevance judgments.

    Queries and cases are matched by their keys, and queries missing in the qrels or the run are skipped.
    The values of a metric over the queries for which it is defined are aggregated, NaN if there is none.

    Args:
        qrels: Relevance of the cases for every query, higher is more relevant.
        run: Similarities of the retrieved cases for every query.
        metrics: Metrics such as `Metric` or custom functions of the `cbrkit.typing.EvalMetricFunc` protocol.
        aggregation: Aggregates the values of a metric over the queries.

    Returns:
        The value of every metric.

    Raises:
        ValueError: If the cases of a query have the same text, since metrics take them by their text.

    Examples:
        >>> from cbrkit.eval import Metric
        >>> results = compute(
        ...     qrels={"q": {"a": 2, "b": 1, "c": 0}},
        ...     run={"q": {"a": 0.9, "c": 0.5, "b": 0.1}},
        ...     metrics=[Metric(name="precision", k=2), Metric(name="recall"), Metric(name="ndcg", relevance_level=2)],
        ... )
        >>> {str(metric): value for metric, value in results.items()}
        {'precision@2': 0.5, 'recall': 1.0, 'ndcg-l2': 1.0}
    """
    keys = qrels.keys() & run.keys()

    if missing := sorted(str(key) for key in qrels.keys() - keys):
        logger.warning(
            "Ignoring the queries missing in the run: %s", ", ".join(missing)
        )

    if missing := sorted(str(key) for key in run.keys() - keys):
        logger.warning(
            "Ignoring the queries missing in the qrels: %s", ", ".join(missing)
        )

    pairs = [
        (_texts(qrels[query]), _texts({c: float(v) for c, v in run[query].items()}))
        for query in keys
    ]
    values: dict[EvalMetricFunc, float] = {}

    for metric in metrics:
        scores = [
            score
            for qrel, ranked in pairs
            if (score := metric(qrel, ranked)) is not None
        ]
        values[metric] = _aggregate(scores, aggregation)

    return values
