"""A parameter value the eval cannot run is refused when the task is built, with what to give."""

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
    ("arguments", "message"),
    [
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
