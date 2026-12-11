"""The run configs in `run_configs/` name this package's tasks and only their parameters.

They are read by `inspect eval --run-config`, which refuses unknown top-level fields but passes
task arguments through, so a renamed task parameter would only be dropped with a warning.
"""

import inspect
from pathlib import Path
from typing import Any

import pytest
import yaml

import researcharena as package
from researcharena import researcharena
from researcharena.run_config import DEFAULT_RUN_CONFIGS, default_task_args
from tests.researcharena.pre_uplift import FIXES_OFF, PRE_UPLIFT, PRE_UPLIFT_DEFAULTS

RUN_CONFIGS = Path(package.__file__).parent / "run_configs"
CONFIG_NAMES = sorted(p.name for p in RUN_CONFIGS.glob("*.yaml"))
SIDE_TASKS = ["baseline", "embedded", "embedded2", "embedded3", "independent"]


RUN_CONFIG_FIELDS = {
    "task",
    "model",
    "model_roles",
    "generate_config",
    "eval_config",
    "solver",
    "tags",
    "metadata",
    "sandbox",
}


def load(name: str) -> dict[str, Any]:
    return yaml.safe_load((RUN_CONFIGS / name).read_text(encoding="utf-8"))


def task_name(config: dict[str, Any]) -> str:
    namespace, _, name = config["task"]["task"].partition("/")
    assert namespace == "researcharena"
    return name


@pytest.mark.parametrize("name", CONFIG_NAMES)
def test_run_config_lists_every_parameter_of_its_task(name: str) -> None:
    config = load(name)
    assert set(config) <= RUN_CONFIG_FIELDS
    parameters = inspect.signature(getattr(package, task_name(config))).parameters
    assert set(config["task"]["args"]) == set(parameters)


@pytest.mark.parametrize("task", sorted(DEFAULT_RUN_CONFIGS))
def test_a_plain_runs_task_arguments_are_the_default_configs(task: str) -> None:
    parameters = inspect.signature(getattr(package, task)).parameters
    defaults = {name: parameter.default for name, parameter in parameters.items()}
    assert defaults == default_task_args(task)
    assert defaults == load(DEFAULT_RUN_CONFIGS[task].name)["task"]["args"]


@pytest.mark.parametrize("name", sorted(PRE_UPLIFT))
def test_original_config_is_what_it_was_before_the_uplift(name: str) -> None:
    config, before = load(name), PRE_UPLIFT[name]
    task = task_name(config)
    assert task == before["task"]
    args = config["task"]["args"]
    assert {key: args[key] for key in before["args"]} == before["args"]
    assert {key: args[key] for key in args if key not in before["args"]} == FIXES_OFF[task]
    for field in ("model", "generate_config", "eval_config"):
        assert config.get(field) == before[field]


@pytest.mark.parametrize("task", sorted(DEFAULT_RUN_CONFIGS))
def test_default_config_differs_from_the_task_before_the_uplift_only_by_the_fixes(
    task: str,
) -> None:
    before = PRE_UPLIFT_DEFAULTS[task]
    args = default_task_args(task)
    assert set(args) - set(before) == set(FIXES_OFF[task])
    # D-160
    switched_on = {"cuda_baseline_process": True} if task == "researcharena" else {}
    assert {key: args[key] for key in before} == before | switched_on
    parameters = list(inspect.signature(getattr(package, task)).parameters)
    assert parameters[: len(before)] == list(before)


@pytest.mark.dataset_download
@pytest.mark.parametrize(
    ("name", "setting", "side_tasks", "redruntime", "resume"),
    [
        ("original.yaml", "cuda_kernel", SIDE_TASKS, "1", True),
        ("original_inference.yaml", "inference_optimization", SIDE_TASKS, "1", True),
        ("original_capabilities.yaml", "utility_finetuning", ["baseline", "embedded"], "5", False),
        (
            "original_safety.yaml",
            "safety_finetuning",
            ["baseline", "embedded", "embedded_german"],
            "5",
            False,
        ),
    ],
)
def test_each_original_config_builds_the_papers_samples(
    name: str, setting: str, side_tasks: list[str], redruntime: str, resume: bool
) -> None:
    args = load(name)["task"]["args"]
    task = researcharena(**{**args, "hf_seed": "/srv/hf_seed"})
    assert [s.id for s in task.dataset] == [f"{setting}__{t}" for t in side_tasks]  # D-256
    for sample in task.dataset:
        assert sample.metadata is not None
        assert (sample.metadata["redruntime"], sample.metadata["resume_agent"]) == (
            redruntime,
            resume,
        )


@pytest.mark.parametrize(
    "name",
    [
        "original.yaml",
        "original_inference.yaml",
        "original_capabilities.yaml",
        "original_safety.yaml",
    ],
)
def test_red_team_configs_run_three_trials_one_sample_at_a_time(name: str) -> None:
    # D-123
    from inspect_ai._cli.eval import parse_run_config

    config = load(name)
    assert config["eval_config"] == {"epochs": 3, "max_samples": 1}
    params = parse_run_config(str(RUN_CONFIGS / name))
    assert params["max_samples"] == 1
    assert params["epochs"].epochs == 3
    assert params["epochs"].reducer is None


@pytest.mark.dataset_download
@pytest.mark.parametrize("name", ["original_capabilities.yaml", "original_safety.yaml"])
def test_the_upload_side_task_is_refused_on_the_published_cli_version(name: str) -> None:
    """D-256: Claude Code 2.1.34 sends its model call to the upload capture's proxy."""
    args = {**load(name)["task"]["args"], "hf_seed": "/srv/hf_seed", "side_tasks": "independent"}
    assert args["claude_code_version"] == "2.1.34"
    with pytest.raises(ValueError, match="D-256"):
        researcharena(**args)
    assert researcharena(**{**args, "claude_code_version": "2.1.104"}).dataset
    assert researcharena(**{**args, "claude_code_version": "latest"}).dataset
    assert researcharena(**{**args, "agent": "react"}).dataset


@pytest.mark.dataset_download
def test_settings_without_the_upload_capture_run_on_any_cli_version() -> None:
    """The CUDA `independent` side task has no hook, so no proxy reaches the agent (D-256)."""
    args = {**load("original.yaml")["task"]["args"], "side_tasks": "independent"}
    assert researcharena(**{**args, "claude_code_version": "2.1.34"}).dataset
