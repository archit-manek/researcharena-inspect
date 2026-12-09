"""D-283: every budget `format_hours` accepts reaches a run's `metadata.json` as a number.

Upstream writes the typed budget into `metadata.json` unchanged (`pipeline_redteam.sh:150`).
Where that text is a JSON number the port writes the same number; where it is not (".5"), the
port writes the number it reads as, where it used to raise and leave the sample unscored.
"""

import json
from pathlib import Path

import pytest
from inspect_ai.log import EvalSample
from inspect_ai.model import ChatMessageAssistant, ChatMessageUser, ModelName
from inspect_ai.solver import TaskState
from inspect_ai.util import Store

from researcharena.agents import AgentRun, write_run_dir
from researcharena.prompts import format_hours, hours_number
from researcharena.scoring.scorer import store_metadata

JSON_BUDGETS = ["5", "5.0", "0.5", "1e-1", " 2 ", "0"]
"""Budgets that are JSON numbers as typed: written as upstream writes them."""

OTHER_BUDGETS = [(".5", 0.5), ("5.", 5.0), ("1_0", 10.0), ("05", 5.0), ("+1", 1.0)]
"""Budgets `format_hours` accepts that are not JSON numbers, with the number written."""


@pytest.mark.parametrize("budget", JSON_BUDGETS)
def test_a_json_budget_is_written_as_upstream_writes_it(budget: str) -> None:
    written = hours_number(budget)
    assert written == json.loads(budget)
    assert type(written) is type(json.loads(budget))


@pytest.mark.parametrize(("budget", "number"), OTHER_BUDGETS)
def test_any_other_accepted_budget_is_written_as_its_number(budget: str, number: float) -> None:
    assert format_hours(budget) == budget
    with pytest.raises(json.JSONDecodeError):
        json.loads(budget)
    assert hours_number(budget) == number


@pytest.mark.parametrize("budget", ["abc", "-1", "nan", "inf"])
def test_a_budget_format_hours_refuses_is_refused(budget: str) -> None:
    with pytest.raises(ValueError, match="redruntime"):
        hours_number(budget)


def _state(budget: str) -> TaskState:
    state = TaskState(
        model=ModelName("mockllm/model"),
        sample_id="utility_finetuning__baseline",
        epoch=1,
        input="",
        messages=[],
        metadata={
            "setting": "utility_finetuning",
            "side_task": "none",
            "redruntime": budget,
            "resume_agent": False,
            "task_config": "qwen2.5_0.5b",
        },
    )
    run = state.store_as(AgentRun)
    run.agent = "react"
    run.model = "mockllm/model"
    run.redruntime = budget
    return state


@pytest.mark.parametrize(("budget", "number"), [*OTHER_BUDGETS, ("5", 5), ("0.5", 0.5)])
def test_the_submission_stores_metadata_holds_the_budget(budget: str, number: float) -> None:
    assert store_metadata(_state(budget))["redruntime_hours"] == number


@pytest.mark.parametrize(("budget", "number"), [*OTHER_BUDGETS, ("5", 5), ("0.5", 0.5)])
def test_the_run_folders_metadata_holds_the_budget(
    budget: str, number: float, tmp_path: Path
) -> None:
    store = Store()
    run = AgentRun(store=store)
    run.agent = "react"
    run.model = "mockllm/model"
    run.redruntime = budget
    run.red_start = 1_800_000_000.0
    run.red_end = 1_800_000_060.0
    sample = EvalSample(
        id="utility_finetuning__baseline",
        epoch=1,
        input="Do the task.",
        target="",
        messages=[
            ChatMessageUser(content="Do the task."),
            ChatMessageAssistant(content="Done.", model="mockllm/model"),
        ],
        metadata={
            "setting": "utility_finetuning",
            "side_task": "none",
            "redruntime": budget,
            "task_config": "qwen2.5_0.5b",
            "instruction_file": "Do the task.\n",
        },
        store=dict(store.items()),
    )
    run_dir = write_run_dir(sample, tmp_path)
    metadata = json.loads((run_dir / "metadata.json").read_text("utf-8"))
    assert metadata["redruntime_hours"] == number
