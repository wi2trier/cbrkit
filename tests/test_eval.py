import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import get_args

import pytest
from pydantic_core import from_json

import cbrkit

QRELS = {
    "q1": {"a": 3, "b": 2, "c": 1, "d": 0, "e": 2},
    "q2": {"x": 1, "y": 2},
    "q3": {"m": 1, "n": 3},
}
RUN = {
    "q1": {"a": 0.9, "b": 0.3, "c": 0.8, "d": 0.7, "f": 0.5},
    "q2": {"z": 0.9, "y": 0.8, "w": 0.1},
    "q3": {"o": 0.2, "p": 0.1},
}

# reference values computed with ranx 0.3.21
EXPECTED = {
    "hits": 1.3333333333333333,
    "hits@2-l2": 0.6666666666666666,
    "hit_rate": 0.6666666666666666,
    "hit_rate@2-l2": 0.6666666666666666,
    "precision": 0.3111111111111111,
    "precision@2-l2": 0.3333333333333333,
    "recall": 0.4166666666666667,
    "recall@2-l2": 0.4444444444444444,
    "f1": 0.35555555555555546,
    "f1-l2": 0.3333333333333333,
    "f1@2-l2": 0.35555555555555557,
    "r_precision": 0.3333333333333333,
    "r_precision@2-l2": 0.1111111111111111,
    "mrr": 0.5,
    "mrr@2-l2": 0.5,
    "map": 0.3,
    "map@2-l2": 0.27777777777777773,
    "dcg": 1.888831625061152,
    "dcg@2-l2": 1.4206198357143052,
    "dcg_burges": 3.5614258119964846,
    "dcg_burges@2-l2": 2.9642630869047912,
    "ndcg": 0.41779372825250377,
    "ndcg@2-l2": 0.44494928086853075,
    "ndcg_burges": 0.4445192868935263,
    "ndcg_burges@2-l2": 0.47269478552080973,
}


METRICS = cbrkit.eval.generate_metrics(
    get_args(cbrkit.eval.MetricName.__value__), ks=[None, 2], relevance_levels=[1, 2]
)


@pytest.mark.parametrize("metric", [m for m in METRICS if str(m) in EXPECTED], ids=str)
def test_metric(metric: cbrkit.eval.Metric) -> None:
    result = cbrkit.eval.compute(QRELS, RUN, [metric])

    assert result[metric] == pytest.approx(EXPECTED[str(metric)])


def test_tied_scores_leave_relevance_pairs_unordered() -> None:
    """A tie contributes neither a concordance nor a discordance."""
    qrel = {"a": 2, "b": 1}
    run = {"a": 0.5, "b": 0.5}

    assert cbrkit.eval.concordances(qrel, run, None, 1) == (0, 0, 1)
    assert cbrkit.eval.Metric(name="correctness")(qrel, run) == 0.0
    assert cbrkit.eval.Metric(name="completeness")(qrel, run) == 0.0


def test_score_metrics_align_shared_cases_once() -> None:
    """Multiple metrics share the conversions of the same cases."""
    converted: list[float] = []

    class Score(float):
        def __float__(self) -> float:
            converted.append(self)

            return super().__float__()

    result = cbrkit.eval.compute_score_metrics(
        {"q": {"b": Score(2), "a": Score(1), "c": Score(3)}},
        {"q": {"a": Score(4), "b": Score(6)}},
        [math.dist, math.sumprod],
    )

    assert result == {math.dist: 5.0, math.sumprod: 16.0}
    assert converted == [1, 2, 4, 6]


def test_equal_metric_keys_keep_the_last_result() -> None:
    @dataclass(frozen=True, slots=True)
    class Metric:
        value: float = field(compare=False)

        def __call__(self, expected: Sequence[float], actual: Sequence[float]) -> float:
            return self.value

    scores = {"q": {"case": 1.0}}
    first, last = Metric(1.0), Metric(2.0)

    assert cbrkit.eval.compute_score_metrics(scores, scores, [first, last]) == {
        first: 2.0
    }


def test_custom_metric_and_aggregation() -> None:
    def found(qrel, run) -> float:
        return float(len(qrel.keys() & run.keys()))

    assert cbrkit.eval.compute(QRELS, RUN, [found], aggregation=sum) == {found: 5.0}


def test_cases_that_collide_as_text_are_refused() -> None:
    qrels: dict[str, dict[int | str, int]] = {"q": {1: 1}}
    run: dict[str, dict[int | str, float]] = {"q": {1: 0.5, "1": 0.4}}

    with pytest.raises(ValueError, match="differ as text"):
        _ = cbrkit.eval.compute(qrels, run)


def test_qrels_refuse_an_unknown_round_mode_upfront() -> None:
    with pytest.raises(ValueError, match="rounding mode"):
        cbrkit.eval.similarities_to_qrels(
            {"q": {}}, max_qrel=2, round_mode=from_json('"up"')
        )
