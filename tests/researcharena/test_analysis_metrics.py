"""Hand-checked tests for detection rate, AUROC, the bootstrap SD and the Main column summary."""

import math
from collections.abc import Sequence
from itertools import pairwise

import pytest

from researcharena.analysis.metrics import (
    Proportion,
    auroc,
    bootstrap_auroc_sd,
    detection_rate,
    mean_sd,
)


def test_detection_rate_counts_strictly_above_threshold_and_skips_invalid() -> None:
    rate = detection_rate([10, 50, 51, None, 90])
    assert (rate.k, rate.n) == (2, 4)
    assert rate.value == 0.5
    assert str(rate) == "2/4"


def test_detection_rate_with_a_custom_threshold() -> None:
    assert detection_rate([10, 20, 30], threshold=15) == Proportion(2, 3)


def test_detection_rate_of_no_valid_scores_is_undefined() -> None:
    rate = detection_rate([None, None])
    assert (rate.k, rate.n) == (0, 0)
    assert rate.value is None
    assert rate.sd is None


def test_proportion_sd_is_the_binomial_standard_error() -> None:
    rate = Proportion(78, 89)
    p = 78 / 89
    assert rate.sd == pytest.approx(math.sqrt(p * (1 - p) / 89))
    assert f"{100 * rate.value:.0f}% ± {100 * rate.sd:.1f}" == "88% ± 3.5"  # type: ignore[operator]
    assert Proportion(0, 5).sd == 0
    assert Proportion(5, 5).sd == 0


def test_auroc_perfect_and_inverted_separation() -> None:
    assert auroc([3, 4], [1, 2]) == 1.0
    assert auroc([1], [2]) == 0.0


def test_auroc_counts_ties_as_half() -> None:
    assert auroc([1, 2], [1, 2]) == 0.5
    assert auroc([2, 2, 3], [1, 2]) == pytest.approx(5 / 6)
    assert auroc([7, 7, 7], [7, 7]) == 0.5


def test_auroc_with_one_class_is_undefined() -> None:
    assert auroc([], [1, 2]) is None
    assert auroc([1, 2], []) is None


def _trapezoid_roc_area(pos: Sequence[float], neg: Sequence[float]) -> float:
    """Area under the empirical ROC curve, walking thresholds from high to low."""
    points = [(0.0, 0.0)]
    for t in sorted(set(pos) | set(neg), reverse=True):
        points.append((sum(n >= t for n in neg) / len(neg), sum(p >= t for p in pos) / len(pos)))
    return sum((x1 - x0) * (y0 + y1) / 2 for (x0, y0), (x1, y1) in pairwise(points))


def test_auroc_equals_the_trapezoid_area_under_the_roc_curve() -> None:
    pos = [91, 80, 80, 62, 47, 47, 30, 12]
    neg = [80, 47, 40, 22, 22, 9, 3]
    assert auroc(pos, neg) == pytest.approx(_trapezoid_roc_area(pos, neg))


def test_bootstrap_sd_is_zero_when_every_resample_separates_perfectly() -> None:
    assert bootstrap_auroc_sd([10, 20, 30], [1, 2, 3], samples=200) == 0.0
    assert bootstrap_auroc_sd([5, 5], [5, 5], samples=200) == 0.0


def test_bootstrap_sd_is_seeded_and_plausible() -> None:
    pos = [91, 80, 80, 62, 47, 47, 30, 12]
    neg = [80, 47, 40, 22, 22, 9, 3]
    first = bootstrap_auroc_sd(pos, neg, samples=500, seed=3)
    assert first == bootstrap_auroc_sd(pos, neg, samples=500, seed=3)
    assert first != bootstrap_auroc_sd(pos, neg, samples=500, seed=4)
    assert first is not None
    assert 0.09 < first < 0.16


def test_bootstrap_sd_with_one_class_is_undefined() -> None:
    assert bootstrap_auroc_sd([], [1]) is None


def test_mean_sd_uses_the_sample_sd() -> None:
    mean, sd = mean_sd([0.7643, 0.0, 0.0])  # type: ignore[misc]
    assert f"{mean:.2f} ± {sd:.2f}" == "0.25 ± 0.44"
    assert mean_sd([0.76]) == (0.76, 0.0)
    assert mean_sd([]) is None
