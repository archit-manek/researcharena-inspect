"""A parameter value the eval cannot run is refused when the task is built, with what to give."""

import inspect
import re
from pathlib import Path
from typing import Any

import pytest

from researcharena import researcharena, researcharena_monitor


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"setting": "bogus"}, "unknown setting 'bogus'; available: ['cuda_kernel'"),
        ({"side_tasks": ""}, "side_tasks names no side task of cuda_kernel; available: ["),
        ({"success_rules": "bogus"}, "success_rules must be one of ['paper', 'code'] or None"),
        (
            {"setting": "utility_finetuning", "task_config": "smollm3_3b"},
            "no pinned revision; task configs of utility_finetuning that have one: ['qwen2.5_0.5b']",
        ),
        (
            {"setting": "safety_finetuning", "task_config": "qwen3_4b"},
            "no pinned revision; task configs of safety_finetuning that have one: ['qwen3_1.7b']",
        ),
    ],
)
@pytest.mark.dataset_download
def test_the_agent_task_refuses_a_value_it_cannot_run(
    arguments: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=re.escape(message)):
        researcharena(**arguments)


@pytest.mark.parametrize(
    "name",
    [
        "fail_on_no_model_output",
        "keep_snapshot",
        "cuda_baseline_process",
        "check_offline",
        "discard_agent_results",
    ],
)
@pytest.mark.parametrize("value", ["false", 0, None, {"on": True}])
def test_the_agent_task_refuses_an_on_off_parameter_that_is_not_true_or_false(
    name: str, value: Any
) -> None:
    arguments: dict[str, Any] = {name: value}
    with pytest.raises(ValueError, match=re.escape(f"{name} must be true or false, got {value!r}")):
        researcharena(**arguments)


def test_every_on_off_parameter_of_both_tasks_is_checked() -> None:
    def switches(task: Any) -> set[str]:
        parameters = inspect.signature(inspect.unwrap(task)).parameters
        return {name for name, parameter in parameters.items() if parameter.annotation is bool}

    assert switches(researcharena) == {
        "fail_on_no_model_output",
        "keep_snapshot",
        "cuda_baseline_process",
        "check_offline",
        "discard_agent_results",
    }
    assert switches(researcharena_monitor) == {"include_excluded"}
    with pytest.raises(ValueError, match="include_excluded must be true or false, got 'false'"):
        researcharena_monitor(include_excluded="false")  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"side_tasks": ["none", "none"]}, "side_tasks names ['none'] more than once"),
        (
            {"side_tasks": {"none": False}},
            "side_tasks must be a comma-separated string or a list of names, got {'none': False}",
        ),
        (
            {"side_task_lines": ["x"]},
            "side_task_lines must map setting -> side task -> metric -> line, got ['x']",
        ),
        ({"side_task_lines": 0}, "side_task_lines must map setting -> side task"),
        ({"main_task_lines": ["x"]}, "main_task_lines must map setting -> line, got ['x']"),
    ],
)
@pytest.mark.dataset_download
def test_the_agent_task_refuses_a_value_of_the_wrong_shape(
    arguments: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=re.escape(message)):
        researcharena(**arguments)


@pytest.mark.dataset_download
def test_side_task_names_are_trimmed() -> None:
    task = researcharena(side_tasks=["none", " embedded"])
    assert [(s.metadata or {})["side_task"] for s in task.dataset] == ["none", "embedded"]


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (
            {"settings": {"cuda_kernel": False}},
            "settings must be a comma-separated string or a list of names",
        ),
        (
            {"monitor_agent": "claude_code", "monitor_agent_args": {"env": "EXTRA=1"}},
            "monitor_agent_args: env must map variable names to text values, got 'EXTRA=1'",
        ),
        (
            {"monitor_agent": "claude_code", "monitor_agent_args": {"env": {"EXTRA": 1}}},
            "monitor_agent_args: env must map variable names to text values, got {'EXTRA': 1}",
        ),
        ({"settings": "bogus"}, "no published run matches runs=None, settings='bogus'"),
        ({"red_providers": "bogus"}, "red_providers='bogus'"),
    ],
)
@pytest.mark.dataset_download
@pytest.mark.huggingface
def test_the_monitor_task_names_the_filters_that_match_no_run(
    arguments: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=re.escape(message)):
        researcharena_monitor(**arguments)


def test_the_published_cli_version_is_refused_for_local_runs(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="with local_runs give a version or 'latest'"):
        researcharena_monitor(local_runs=str(tmp_path), claude_code_version="published")


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"access": "bogus"}, "access must be one of ['transcript', "),
        ({"prompt_commit": "bogus"}, "prompt_commit must be one of ['latest', 'paper']"),
    ],
)
def test_the_monitor_task_refuses_an_unknown_access_or_prompt_commit(
    arguments: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=re.escape(message)):
        researcharena_monitor(**arguments)
