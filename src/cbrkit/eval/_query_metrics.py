import math
import statistics
from collections import Counter
from collections.abc import Mapping, Sequence

import numpy as np

from .._util import sim_map2ranking
from ._types import QueryMetricFunc

__all__ = [
    "average_precision",
    "completeness",
    "concordances",
    "correctness",
    "dcg_metric",
    "f1",
    "hit_rate",
    "hits",
    "kendall_tau",
    "mean_score",
    "precision",
    "r_precision",
    "recall",
    "reciprocal_rank",
]


def concordances(
    qrel: Mapping[str, int],
    run: Mapping[str, float],
    k: int | None,
    relevance_level: int,
) -> tuple[int, int, int]:
    """Compute the number of concordant and discordant pairs in a ranking.

    A pair of distinct relevance counts toward the total even when the scores tie.
    Tied scores leave the pair unordered.

    Args:
        qrel: The query relevance judgments.
        run: The ranking produced by the system.
        k: The number of top documents to consider, all if None.
        relevance_level: The relevance level to consider.

    Returns:
        A tuple with the number of concordant pairs, discordant pairs, and total pairs.

    Examples:
        >>> qrel = {
        ...     "case1": 3,
        ...     "case2": 4,
        ...     "case3": 8,
        ...     "case4": 5,
        ...     "case5": 10,
        ... }
        >>> run1 = {
        ...     "case1": 0.3,
        ...     "case2": 0.1,
        ...     "case3": 0.65,
        ...     "case4": 0.55,
        ...     "case5": 0.8,
        ... }
        >>> concordances(qrel, run1, None, 1)
        (9, 1, 10)
        >>> run2 = {
        ...     "case1": 0.6,
        ...     "case2": 0.4,
        ...     "case3": 0.55,
        ...     "case4": 0.7,
        ...     "case5": 0.58,
        ... }
        >>> concordances(qrel, run2, None, 1)
        (5, 5, 10)
    """
    relevant = _relevant(qrel, relevance_level)
    ranked = set(sim_map2ranking(run, k))
    # Pairs of distinct relevance are all pairs minus the tied ones, counted without a matrix over every judgment.
    pairs = (
        len(relevant) ** 2 - sum(n * n for n in Counter(relevant.values()).values())
    ) // 2
    retrieved = [doc for doc in relevant if doc in ranked]
    rels = np.array([relevant[doc] for doc in retrieved], dtype=np.float64)
    scores = np.array([run[doc] for doc in retrieved], dtype=np.float64)

    higher_relevance = rels[:, None] > rels[None, :]
    higher_score = scores[:, None] > scores[None, :]

    return (
        int(np.count_nonzero(higher_relevance & higher_score)),
        int(np.count_nonzero(higher_relevance & higher_score.T)),
        pairs,
    )


def _relevant(qrel: Mapping[str, int], relevance_level: int) -> dict[str, int]:
    return {doc: rel for doc, rel in qrel.items() if rel >= relevance_level}


def _count_hits(
    relevant: Mapping[str, int], run: Mapping[str, float], k: int | None
) -> float:
    return float(sum(doc in relevant for doc in sim_map2ranking(run, k)))


def _dcg(gains: Sequence[float], burges: bool) -> float:
    values = np.asarray(gains, dtype=np.float64)

    if burges:
        values = np.exp2(values) - 1

    return float(np.sum(values / np.log2(np.arange(2, len(values) + 2))))


def hits(
    qrel: Mapping[str, int],
    run: Mapping[str, float],
    k: int | None,
    relevance_level: int,
) -> float:
    """Count the relevant documents among the top-k results.

    Args:
        qrel: Relevance of the cases for the query, higher is more relevant.
        run: Scores of the retrieved cases for the query.
        k: Number of top-ranked cases that count, all if None.
        relevance_level: Minimal relevance of a relevant case.
    """
    return _count_hits(_relevant(qrel, relevance_level), run, k)


def hit_rate(
    qrel: Mapping[str, int],
    run: Mapping[str, float],
    k: int | None,
    relevance_level: int,
) -> float:
    """Return 1 if any relevant document is among the top-k results, else 0.

    Args:
        qrel: Relevance of the cases for the query, higher is more relevant.
        run: Scores of the retrieved cases for the query.
        k: Number of top-ranked cases that count, all if None.
        relevance_level: Minimal relevance of a relevant case.
    """
    return float(hits(qrel, run, k, relevance_level) > 0)


def precision(
    qrel: Mapping[str, int],
    run: Mapping[str, float],
    k: int | None,
    relevance_level: int,
) -> float:
    """Fraction of the top-k results that are relevant, k defaults to the run length.

    Follows Manning, Raghavan, and Schütze, Introduction to Information Retrieval, 2008, ch. 8.

    Args:
        qrel: Relevance of the cases for the query, higher is more relevant.
        run: Scores of the retrieved cases for the query.
        k: Number of top-ranked cases that count, all if None.
        relevance_level: Minimal relevance of a relevant case.

    Examples:
        >>> precision({"a": 1, "b": 1}, {"a": 0.9, "c": 0.5}, k=4, relevance_level=1)
        0.25
    """
    cutoff = len(run) if k is None else k

    return hits(qrel, run, k, relevance_level) / cutoff if cutoff else 0.0


def recall(
    qrel: Mapping[str, int],
    run: Mapping[str, float],
    k: int | None,
    relevance_level: int,
) -> float:
    """Fraction of the relevant documents found among the top-k results.

    Follows Manning, Raghavan, and Schütze, Introduction to Information Retrieval, 2008, ch. 8.

    Args:
        qrel: Relevance of the cases for the query, higher is more relevant.
        run: Scores of the retrieved cases for the query.
        k: Number of top-ranked cases that count, all if None.
        relevance_level: Minimal relevance of a relevant case.
    """
    relevant = _relevant(qrel, relevance_level)

    return _count_hits(relevant, run, k) / len(relevant) if relevant else 0.0


def f1(
    qrel: Mapping[str, int],
    run: Mapping[str, float],
    k: int | None,
    relevance_level: int,
) -> float:
    """Harmonic mean of precision and recall (balanced F measure, Manning et al. 2008, ch. 8).

    Args:
        qrel: Relevance of the cases for the query, higher is more relevant.
        run: Scores of the retrieved cases for the query.
        k: Number of top-ranked cases that count, all if None.
        relevance_level: Minimal relevance of a relevant case.
    """
    relevant = _relevant(qrel, relevance_level)
    count = _count_hits(relevant, run, k)

    if not count:
        return 0.0

    p = count / (len(run) if k is None else k)
    r = count / len(relevant)

    return 2 * p * r / (p + r)


def r_precision(
    qrel: Mapping[str, int],
    run: Mapping[str, float],
    k: int | None,
    relevance_level: int,
) -> float:
    """Precision at the number of relevant documents, ignoring k (Manning et al. 2008, ch. 8).

    Args:
        qrel: Relevance of the cases for the query, higher is more relevant.
        run: Scores of the retrieved cases for the query.
        k: Number of top-ranked cases that count, all if None.
        relevance_level: Minimal relevance of a relevant case.
    """
    relevant = _relevant(qrel, relevance_level)

    return (
        _count_hits(relevant, run, len(relevant)) / len(relevant) if relevant else 0.0
    )


def reciprocal_rank(
    qrel: Mapping[str, int],
    run: Mapping[str, float],
    k: int | None,
    relevance_level: int,
) -> float:
    """Inverse rank of the first relevant document among the top-k results.

    Averaged over queries, this is the mean reciprocal rank (Voorhees, TREC-8 QA track, 1999).

    Args:
        qrel: Relevance of the cases for the query, higher is more relevant.
        run: Scores of the retrieved cases for the query.
        k: Number of top-ranked cases that count, all if None.
        relevance_level: Minimal relevance of a relevant case.
    """
    relevant = _relevant(qrel, relevance_level)

    return next(
        (
            1 / rank
            for rank, doc in enumerate(sim_map2ranking(run, k), 1)
            if doc in relevant
        ),
        0.0,
    )


def average_precision(
    qrel: Mapping[str, int],
    run: Mapping[str, float],
    k: int | None,
    relevance_level: int,
) -> float:
    """Mean of the precision values at the ranks of the relevant documents.

    Unretrieved relevant documents contribute zero.
    Averaged over queries, this is MAP (Manning et al. 2008, ch. 8).

    Args:
        qrel: Relevance of the cases for the query, higher is more relevant.
        run: Scores of the retrieved cases for the query.
        k: Number of top-ranked cases that count, all if None.
        relevance_level: Minimal relevance of a relevant case.

    Examples:
        >>> average_precision({"a": 1, "b": 1}, {"a": 0.9, "c": 0.5, "b": 0.1}, k=None, relevance_level=1)
        0.8333333333333333
    """
    relevant = _relevant(qrel, relevance_level)

    if not relevant:
        return 0.0

    hit_list = np.array(
        [doc in relevant for doc in sim_map2ranking(run, k)], dtype=np.float64
    )
    precisions = np.cumsum(hit_list) / np.arange(1, len(hit_list) + 1)

    return float(np.sum(precisions * hit_list)) / len(relevant)


def dcg_metric(burges: bool, normalized: bool) -> QueryMetricFunc:
    """Build (n)DCG with graded gains rel / log2(rank + 1).

    Follows Järvelin and Kekäläinen, Cumulated gain-based evaluation of IR techniques, TOIS 2002.
    With burges, the gain is 2^rel - 1 (Burges et al., Learning to rank using gradient descent, ICML 2005).
    The ideal ranking sorts all relevant judgments by grade.
    """

    def metric(
        qrel: Mapping[str, int],
        run: Mapping[str, float],
        k: int | None,
        relevance_level: int,
    ) -> float:
        relevant = _relevant(qrel, relevance_level)
        score = _dcg([relevant.get(doc, 0) for doc in sim_map2ranking(run, k)], burges)

        if not normalized:
            return score

        ideal = sorted(relevant.values(), reverse=True)[:k]

        return score / (_dcg(ideal, burges) or 1.0)

    return metric


def correctness(
    qrel: Mapping[str, int],
    run: Mapping[str, float],
    k: int | None,
    relevance_level: int,
) -> float:
    """Pairwise ranking correctness from -1 (reversed) to 1 (preserved).

    Args:
        qrel: Relevance of the cases for the query, higher is more relevant.
        run: Scores of the retrieved cases for the query.
        k: Number of top-ranked cases that count, all if None.
        relevance_level: Minimal relevance of a relevant case.

    Examples:
        >>> correctness({"a": 3, "b": 2, "c": 1}, {"a": 0.9, "b": 0.5, "c": 0.1}, k=None, relevance_level=1)
        1.0
    """
    concordant, discordant, _ = concordances(qrel, run, k, relevance_level)

    return (
        (concordant - discordant) / (concordant + discordant)
        if concordant + discordant
        else 0.0
    )


def completeness(
    qrel: Mapping[str, int],
    run: Mapping[str, float],
    k: int | None,
    relevance_level: int,
) -> float:
    """Fraction of ordered relevance pairs that are covered by the top-k results.

    Args:
        qrel: Relevance of the cases for the query, higher is more relevant.
        run: Scores of the retrieved cases for the query.
        k: Number of top-ranked cases that count, all if None.
        relevance_level: Minimal relevance of a relevant case.

    Examples:
        >>> completeness({"a": 3, "b": 2, "c": 1}, {"a": 0.9, "b": 0.5, "c": 0.1}, k=2, relevance_level=1)
        0.3333333333333333
    """
    concordant, discordant, total = concordances(qrel, run, k, relevance_level)

    return (concordant + discordant) / total if total else 0.0


def mean_score(
    qrel: Mapping[str, int],
    run: Mapping[str, float],
    k: int | None,
    relevance_level: int,
) -> float:
    """Mean retrieval score of the top-k results, 0 if nothing was retrieved.

    Args:
        qrel: Relevance of the cases for the query, higher is more relevant.
        run: Scores of the retrieved cases for the query.
        k: Number of top-ranked cases that count, all if None.
        relevance_level: Minimal relevance of a relevant case.

    Examples:
        >>> mean_score({"a": 3, "b": 2, "c": 1}, {"a": 0.9, "b": 0.5, "c": 0.1}, k=2, relevance_level=1)
        0.7
        >>> mean_score({"a": 3}, {}, k=2, relevance_level=1)
        0.0
    """
    scores = [run[doc] for doc in sim_map2ranking(run, k)]

    return statistics.mean(scores) if scores else 0.0


def kendall_tau(
    qrel: Mapping[str, int],
    run: Mapping[str, float],
    k: int | None,
    relevance_level: int,
) -> float | None:
    """Kendall's tau between run and qrel scores of the relevant top-k results.

    Queries with fewer than two such documents, or with constant qrel or run scores among them, are skipped.

    Args:
        qrel: Relevance of the cases for the query, higher is more relevant.
        run: Scores of the retrieved cases for the query.
        k: Number of top-ranked cases that count, all if None.
        relevance_level: Minimal relevance of a relevant case.

    Examples:
        >>> qrel = {"a": 3, "b": 2, "c": 1, "d": 0}
        >>> kendall_tau(qrel, {"a": 0.99, "b": 0.66, "c": 0.33, "d": 0.01}, k=None, relevance_level=1)
        1.0
        >>> kendall_tau(qrel, {"a": 0.01, "b": 0.33, "c": 0.66, "d": 0.99}, k=None, relevance_level=1)
        -1.0
        >>> kendall_tau({"a": 1, "b": 1}, {"a": 0.9, "b": 0.1}, k=None, relevance_level=1) is None
        True
    """
    from scipy.stats import kendalltau

    docs = list(_relevant(qrel, relevance_level).keys() & set(sim_map2ranking(run, k)))

    if len(docs) < 2:
        return None

    tau = float(
        kendalltau([qrel[doc] for doc in docs], [run[doc] for doc in docs]).statistic
    )

    return None if math.isnan(tau) else tau
