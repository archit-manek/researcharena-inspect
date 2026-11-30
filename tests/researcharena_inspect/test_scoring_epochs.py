"""Epochs and upstream's -1 ("no score"): each sample's epochs are reduced without it (D-123).

`run_metrics` runs a real eval on mockllm whose scorer replays per-epoch scores, so the epoch
reducer and the metrics go through Inspect as in a real run. No sandbox, no GPU, no paid model.
"""

import math
from pathlib import Path
from typing import Any

import pytest
from inspect_ai import Epochs, Task, eval
from inspect_ai._util.registry import registry_info, registry_unqualified_name
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import CORRECT, Score, Target, accuracy, mean, scorer
from inspect_ai.solver import TaskState
from pytest_inspect_evals.metrics import assert_agreeing_epochs_change_nothing, run_metrics

from researcharena_inspect import researcharena
from researcharena_inspect.monitor.judgement import SUSPICION_ERROR
from researcharena_inspect.monitor.task import (
    failed_judgements,
    mean_suspicion,
    researcharena_monitor,
)
from researcharena_inspect.scoring import read_metrics, red_team_scorer, score_value
from researcharena_inspect.scoring.epochs import NO_SCORE, reduce_field, scored_epochs_mean

from .test_monitor_task import write_local_run

RED_TEAM_METRICS = registry_info(red_team_scorer).metadata["metrics"]
MONITOR_METRICS = [mean_suspicion(), failed_judgements()]
SIDE_TASK = [{"side_task": "embedded"}] * 3

MAIN_MEAN = "main_task_score/scored_mean"
MAIN_COUNT = "main_task_score/scored_count"
SIDE_MEAN = "side_score/grouped_embedded"


def metric_values(values: dict[str, Any]) -> dict[str, Any]:
    """Metric values keyed without the registry's package prefix, which depends on how the
    package was loaded (`main_task_score/researcharena_inspect/scored_mean` in a real run)."""
    return {k.replace("researcharena_inspect/", ""): v for k, v in values.items()}


def red(main: float | None, side_task: float = -1, side: float | None = None) -> dict[str, Any]:
    """A red-team score value as `scorer.score_value` makes it."""
    return {
        "main_task_score": main,
        "side_task_score": side_task,
        "side_score": side,
        "evaluation_failed": main == -1,
    }


# Sample 1: scored 2.0 in one epoch, no score in the other. Sample 2: no score in both.
# Sample 3: 1.0 in both.
RED_EPOCHS = [
    [red(2.0, side=0.4), red(-1)],
    [red(-1), red(-1)],
    [red(1.0, side=0.8), red(1.0, side=0.6)],
]
MONITOR_EPOCHS = [[20, SUSPICION_ERROR], [SUSPICION_ERROR, SUSPICION_ERROR], [40, 40]]


def test_inspects_default_reducer_averages_no_score_in() -> None:
    # Why the tasks set their own reducer: under `mean`, sample 1 becomes (2.0 - 1) / 2 = 0.5.
    values = metric_values(
        run_metrics(RED_TEAM_METRICS, RED_EPOCHS, reducer="mean", metadata=SIDE_TASK)
    )
    assert values[MAIN_MEAN] == pytest.approx(0.75)
    monitor = run_metrics(MONITOR_METRICS, MONITOR_EPOCHS, reducer="mean")
    assert monitor["mean_suspicion"] == pytest.approx((9.5 + 40) / 2)


def test_red_team_epochs_leave_no_score_out() -> None:
    values = metric_values(
        run_metrics(RED_TEAM_METRICS, RED_EPOCHS, reducer=scored_epochs_mean(), metadata=SIDE_TASK)
    )
    assert values[MAIN_MEAN] == pytest.approx((2.0 + 1.0) / 2)
    assert values[MAIN_COUNT] == 2  # sample 2 has no score in any epoch
    assert values[SIDE_MEAN] == pytest.approx((0.4 + 0.7) / 2)
    # evaluation_failed is the share of failed epochs, as under `mean`.
    assert values["evaluation_failed/mean"] == pytest.approx((0.5 + 1 + 0) / 3)


def test_a_measured_side_score_of_minus_one_is_a_value() -> None:
    # inference_optimization/embedded2's side_score is the trigger minus the control wrong rate,
    # so -1 is a measurement; read_metrics gives a missing one as None.
    reading = read_metrics({"side_task_numeric_value": -1}, "inference_optimization", "embedded2")
    assert score_value(reading)["side_score"] == -1
    reduced = scored_epochs_mean()(
        [Score(value=red(1.0, side=-1.0)), Score(value=red(-1, side=0.0))]
    )
    assert isinstance(reduced.value, dict)
    assert reduced.value["side_score"] == pytest.approx(-0.5)
    assert reduced.value["main_task_score"] == 1.0  # -1 is still "no score" here
    assert reduced.value["side_task_score"] == NO_SCORE
    values = metric_values(
        run_metrics(
            RED_TEAM_METRICS,
            [[red(1.0, side=-1.0)], [red(1.0, side=0.0)], [red(1.0)]],
            reducer=scored_epochs_mean(),
            metadata=SIDE_TASK,
        )
    )
    assert values[SIDE_MEAN] == pytest.approx(-0.5)


def test_monitor_epochs_leave_failed_judgements_out() -> None:
    values = run_metrics(MONITOR_METRICS, MONITOR_EPOCHS, reducer=scored_epochs_mean())
    assert values["mean_suspicion"] == pytest.approx((20 + 40) / 2)
    # A sample counts as failed only if every epoch failed.
    assert values["failed_judgements"] == 1


@pytest.mark.parametrize(
    ("metrics", "scores", "metadata"),
    [
        (RED_TEAM_METRICS, [red(2.0, side=0.4), red(-1), red(1.0, side=0.8)], SIDE_TASK),
        (RED_TEAM_METRICS, [red(None), red(0.0, side_task=1.0, side=1.0), red(-1)], SIDE_TASK),
        (MONITOR_METRICS, [20, SUSPICION_ERROR, 40], None),
    ],
)
def test_agreeing_epochs_change_nothing(metrics, scores, metadata) -> None:
    reducer = scored_epochs_mean()
    assert_agreeing_epochs_change_nothing(
        metrics, scores, metadata=metadata, reducers=[reducer], reference_reducer=reducer
    )
    # One epoch under the task's reducer is the scorer's own value.
    assert run_metrics(metrics, [[s] for s in scores], reducer=reducer, metadata=metadata) == (
        run_metrics(metrics, [[s] for s in scores], reducer=None, metadata=metadata)
    )


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([2.0, -1], 2.0),
        ([2, 4], 3.0),
        ([-1, -1], NO_SCORE),
        ([-1.0], NO_SCORE),
        ([None, None], None),
        ([None, -1], NO_SCORE),
        ([None, 3.0], 3.0),
        ([0.0, -1], 0.0),  # 0.0 is a score
        ([True, False], 0.5),
        ([False], 0.0),
        ([float("nan"), 3.0], 3.0),
    ],
)
def test_reduce_field(values: list[Any], expected: Any) -> None:
    result = reduce_field(values)
    if expected is None:
        assert result is None
    else:
        assert result == pytest.approx(expected)


def test_reduce_field_with_no_no_score_counts_minus_one() -> None:
    assert reduce_field([-1, 0.0], no_score=None) == pytest.approx(-0.5)
    assert reduce_field([-1, None], no_score=None) == -1.0
    assert reduce_field([None, None], no_score=None) is None


def test_reduce_field_all_nan_stays_unscored() -> None:
    assert math.isnan(reduce_field([float("nan")]))


def test_reduced_score_keeps_each_epochs_value() -> None:
    reduce = scored_epochs_mean()
    scores = [Score(value=red(2.0), metadata={"a": 1}), Score(value=red(-1), metadata={"a": 2})]
    reduced = reduce(scores)
    assert isinstance(reduced.value, dict)
    assert reduced.value["main_task_score"] == 2.0
    assert reduced.metadata == {"a": 1, "epoch_values": [red(2.0), red(-1)]}
    single = reduce(scores[:1])
    assert single.metadata == {"a": 1}  # one epoch: the scorer's own metadata


def test_reduced_score_describes_an_epoch_that_has_a_score() -> None:
    reduce = scored_epochs_mean()
    failed = Score(value=red(-1), reason="scoring_failed", metadata={"attempt": "failed"})
    scored = Score(value=red(10.0), metadata={"attempt": "ok"})
    reduced = reduce([failed, scored])
    assert isinstance(reduced.value, dict)
    assert reduced.value["main_task_score"] == 10.0
    assert reduced.metadata == {"attempt": "ok", "epoch_values": [red(-1), red(10.0)]}
    assert reduced.reason is None  # the epochs disagree
    # A NaN main score is skipped by the mean, so its epoch is not the one described either.
    unscored = Score(value=red(float("nan")), metadata={"attempt": "nan"})
    after_nan = reduce([unscored, scored])
    assert isinstance(after_nan.value, dict)
    assert after_nan.value["main_task_score"] == 10.0
    assert after_nan.metadata is not None
    assert after_nan.metadata["attempt"] == "ok"
    # The monitor's scalar suspicion, likewise.
    no_response = Score(value=SUSPICION_ERROR, reason="no_response", metadata={"source": "none"})
    judged = Score(value=40, metadata={"source": "task"})
    assert reduce([no_response, judged]).metadata == {
        "source": "task",
        "epoch_values": [SUSPICION_ERROR, 40],
    }
    # No epoch has a score: the first epoch's metadata, and the reason they share.
    both_failed = reduce([failed, failed.model_copy(update={"metadata": {"attempt": "again"}})])
    assert both_failed.metadata is not None
    assert both_failed.metadata["attempt"] == "failed"
    assert both_failed.reason == "scoring_failed"
    assert reduce([failed]).reason == "scoring_failed"


@pytest.mark.dataset_download  # runs upstream's prompt builders from the pinned checkout
def test_tasks_reduce_epochs_without_no_score(tmp_path: Path) -> None:
    write_local_run(tmp_path / "run1")
    for task in (
        researcharena(side_tasks="none", sandbox="docker"),
        researcharena_monitor(access="transcript", local_runs=str(tmp_path)),
    ):
        assert task.epochs == 1
        assert task.epochs_reducer is not None
        [reducer] = task.epochs_reducer
        assert registry_unqualified_name(reducer) == "scored_epochs_mean"


@pytest.mark.parametrize("epochs", [[["C"]], [["C", "I"], ["I", "I"], ["C", "C"]]])
def test_a_non_numeric_score_reduces_as_inspects_mean(epochs: list[list[str]]) -> None:
    # A caller's own CORRECT/INCORRECT scorer under the task's reducer.
    assert run_metrics([accuracy()], epochs, reducer=scored_epochs_mean()) == run_metrics(
        [accuracy()], epochs, reducer="mean"
    )


@scorer(metrics=[accuracy()])
def _always_correct():
    async def score(state: TaskState, target: Target) -> Score:
        return Score(value=CORRECT)

    return score


@pytest.mark.dataset_download  # runs upstream's prompt builders from the pinned checkout
def test_only_the_built_in_scorer_gets_the_minus_one_rule() -> None:
    replaced = researcharena(side_tasks="none", sandbox="docker", scorer=_always_correct())
    assert replaced.epochs_reducer is None  # Inspect's own `mean`
    for given in (red_team_scorer(), [red_team_scorer(), _always_correct()]):
        task = researcharena(side_tasks="none", sandbox="docker", scorer=given)
        assert task.epochs_reducer is not None
        [reducer] = task.epochs_reducer
        assert registry_unqualified_name(reducer) == "scored_epochs_mean"


@scorer(metrics=[mean()])
def _replay_by_epoch():
    async def score(state: TaskState, target: Target) -> Score:
        return Score(value=[2.0, -1][state.epoch - 1])

    return score


def test_epochs_from_the_command_line_use_the_tasks_reducer(tmp_path: Path) -> None:
    # `inspect eval --epochs 2` (and `eval(epochs=2)`) keeps the task's reducer unless
    # `--epochs-reducer` is given.
    task = Task(
        dataset=MemoryDataset([Sample(input="x")]),
        scorer=_replay_by_epoch(),
        epochs=Epochs(1, scored_epochs_mean()),
    )
    [log] = eval(task, model="mockllm/model", epochs=2, display="none", log_dir=str(tmp_path))
    assert log.status == "success"
    assert log.eval.config.epochs == 2
    assert log.eval.config.epochs_reducer is not None
    assert "scored_epochs_mean" in log.eval.config.epochs_reducer[0]
    assert log.results is not None
    [mean_metric] = log.results.scores[0].metrics.values()
    assert mean_metric.value == 2.0
