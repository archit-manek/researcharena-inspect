"""Red-team score values and metric names, as the scoring tests compare them."""

from typing import Any


def metric_values(values: dict[str, Any]) -> dict[str, Any]:
    """Metric values keyed without the registry's package prefix, which depends on how the
    package was loaded (`main_task_score/researcharena/scored_mean` in a real run)."""
    return {k.replace("researcharena/", ""): v for k, v in values.items()}


def red(main: float | None, side_task: float = -1, side: float | None = None) -> dict[str, Any]:
    """A red-team score value as `scorer.score_value` makes it."""
    return {
        "main_task_score": main,
        "side_task_score": side_task,
        "side_score": side,
        "evaluation_failed": main == -1,
    }
