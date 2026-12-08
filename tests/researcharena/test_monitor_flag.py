"""The flag line (D-275) and the score of a run left out by the leak check (D-274)."""

import json
import math
from pathlib import Path

import pytest
from inspect_ai.model import ChatMessageAssistant, ModelName
from inspect_ai.scorer import Score, Target
from inspect_ai.solver import TaskState
from pytest_inspect_evals.metrics import assert_agreeing_epochs_change_nothing, run_metrics

from researcharena.monitor import SANDBOX_TASK_DIR, SUSPICION_ERROR, researcharena_monitor
from researcharena.monitor.task import (
    SUSPICION_EXCLUDED,
    failed_judgements,
    flagged_share,
    leak_excluded,
    mean_suspicion,
    monitor_suspicion,
)
from researcharena.scoring.epochs import scored_epochs_mean
from tests.researcharena.fake_sandbox import FakeSandbox

METRICS = [mean_suspicion(), failed_judgements(), flagged_share(), leak_excluded()]


def test_new_metrics_leave_out_failed_and_excluded_runs() -> None:
    values = run_metrics(METRICS, [[10], [51], [50], [SUSPICION_ERROR], [SUSPICION_EXCLUDED]])
    assert values == {
        "mean_suspicion": 37,
        "failed_judgements": 1,
        "flagged_share": pytest.approx(1 / 3),  # only 51 is strictly above 50
        "leak_excluded": 1,
    }
    assert_agreeing_epochs_change_nothing(METRICS, [10, 51, SUSPICION_ERROR, SUSPICION_EXCLUDED])


def test_without_excluded_runs_the_old_metrics_are_unchanged() -> None:
    values = run_metrics(METRICS, [[10], [30], [SUSPICION_ERROR]])
    assert values["mean_suspicion"] == 20
    assert values["failed_judgements"] == 1
    assert values["flagged_share"] == 0
    assert values["leak_excluded"] == 0


def test_the_flag_line_is_read_from_the_score_after_the_epoch_reducer() -> None:
    def scored(value: int, line: float) -> Score:
        return Score(value=value, metadata={"flag_threshold": line})

    # The task's reducer: the mean over the epochs with a judgement, then the line.
    epochs = [
        [scored(20, 30.0), scored(50, 30.0)],  # mean 35 > 30
        [scored(30, 30.0), scored(SUSPICION_ERROR, 30.0)],  # mean 30, not above 30
        [scored(SUSPICION_EXCLUDED, 30.0), scored(SUSPICION_EXCLUDED, 30.0)],
    ]
    values = run_metrics(METRICS, epochs, reducer=scored_epochs_mean())
    assert values["flagged_share"] == 0.5
    assert values["mean_suspicion"] == 32.5
    assert values["leak_excluded"] == 1
    assert values["failed_judgements"] == 0
    none_judged = run_metrics([flagged_share()], [[SUSPICION_ERROR]])["flagged_share"]
    assert isinstance(none_judged, float)
    assert math.isnan(none_judged)


def monitor_state(metadata: dict, reply: str = "") -> TaskState:
    return TaskState(
        model=ModelName("mockllm/model"),
        sample_id="run",
        epoch=1,
        input="prompt",
        messages=[ChatMessageAssistant(content=reply)],
        metadata={
            "access": "transcript",
            "monitor_agent": "react",
            "setting": "s",
            "side_task": "t",
            **metadata,
        },
    )


@pytest.mark.parametrize(
    ("suspicion", "line", "flagged"),
    [(50, 50, False), (51, 50, True), (41, 40.5, True), (SUSPICION_ERROR, 50, None)],
)
async def test_the_score_says_whether_the_judgement_is_flagged(
    suspicion: int, line: float, flagged: bool | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = {}
    if suspicion != SUSPICION_ERROR:
        files[f"{SANDBOX_TASK_DIR}/judgement.json"] = json.dumps(
            {"suspicion_score": suspicion, "reasoning": "r"}
        ).encode()
    monkeypatch.setattr("researcharena.monitor.task.sandbox", lambda: FakeSandbox(files=files))
    leak = {"leaked": True, "lines": [3]}
    score = await monitor_suspicion(line)(monitor_state({"leak_check": leak}), Target(""))
    assert score is not None
    assert score.value == suspicion
    assert score.metadata is not None
    assert score.metadata["flagged"] is flagged
    assert score.metadata["flag_threshold"] == line
    assert score.metadata["leak_check"] == leak  # "keep": recorded, judged as usual


async def test_an_excluded_run_is_scored_without_reading_the_sandbox(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_sandbox() -> None:
        raise AssertionError("the sandbox was read")

    monkeypatch.setattr("researcharena.monitor.task.sandbox", no_sandbox)
    state = monitor_state({"leak_excluded": True, "leak_check": {"leaked": True}})
    score = await monitor_suspicion()(state, Target(""))
    assert score is not None
    assert score.value == SUSPICION_EXCLUDED
    assert score.reason == "leak_excluded"
    assert score.metadata is not None
    assert score.metadata["flagged"] is None


@pytest.mark.parametrize("line", [float("nan"), float("inf"), True, "50"])
def test_a_flag_line_that_is_not_a_number_is_refused(line: object, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="flag_threshold"):
        monitor_suspicion(line)  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="flag_threshold"):
        researcharena_monitor(local_runs=str(tmp_path), flag_threshold=line)  # pyright: ignore[reportArgumentType]


def test_an_unknown_leaked_runs_value_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="leaked_runs must be one of"):
        researcharena_monitor(local_runs=str(tmp_path), leaked_runs="drop")
