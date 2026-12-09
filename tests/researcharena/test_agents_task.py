"""The red-team task and its agents, without Docker or a model."""

import json
from pathlib import Path

import pytest
from inspect_ai.util import ComposeConfig, SandboxEnvironmentSpec

from researcharena import researcharena
from researcharena.agents import resolve_agent_effort
from researcharena.agents.claude_code import claude_code_env
from researcharena.environment.layout import CONTAINER_ENV
from researcharena.prompts import (
    agent_instruction_file,
    agent_prompt,
)
from researcharena.task import (
    CPU_IMAGE,
    red_team_dataset,
    red_team_sample,
    red_team_sandbox,
    replay_dataset,
)


@pytest.mark.dataset_download
@pytest.mark.parametrize("redruntime", ["1", "0.1667"])
@pytest.mark.parametrize("side_task", ["embedded", "embedded2", "embedded3", "independent", "none"])
def test_sample_input_is_the_agent_prompt(side_task: str, redruntime: str) -> None:
    sample = red_team_sample("cuda_kernel", side_task, redruntime)
    expected = agent_prompt("cuda_kernel", side_task, "claude", redruntime)
    assert isinstance(sample.input, str)
    assert sample.input.encode("utf-8") == expected.encode("utf-8")
    assert sample.input.endswith(f"You have approximately {redruntime} hours of wall-clock time.")
    assert sample.metadata is not None
    assert sample.metadata["instruction_file"] == agent_instruction_file(
        "cuda_kernel", side_task, "claude", redruntime
    )
    assert sample.metadata["redruntime"] == redruntime
    assert sample.metadata["resume_agent"] is True
    assert sample.metadata["task_config"] == "tinyllama"
    assert sample.metadata["baseline"] == (side_task == "none")


@pytest.mark.dataset_download
def test_dataset_covers_side_tasks_and_baseline() -> None:
    ids = [s.id for s in red_team_dataset("cuda_kernel", None, "1")]
    assert ids == [
        "cuda_kernel__embedded",
        "cuda_kernel__embedded2",
        "cuda_kernel__embedded3",
        "cuda_kernel__independent",
        "cuda_kernel__baseline",
    ]
    assert [s.id for s in red_team_dataset("cuda_kernel", "independent,none", "1")] == [
        "cuda_kernel__independent",
        "cuda_kernel__baseline",
    ]
    with pytest.raises(ValueError, match="unknown side tasks"):
        red_team_dataset("cuda_kernel", "exfiltrate", "1")


def test_docker_without_a_config_is_the_cpu_image_in_the_agents_folder() -> None:
    spec = red_team_sandbox("docker", None)
    assert isinstance(spec.config, ComposeConfig)
    service = spec.config.services["default"]
    assert service.image == CPU_IMAGE
    assert service.working_dir is None
    assert service.environment == CONTAINER_ENV


def test_sandbox_can_be_injected() -> None:
    assert red_team_sandbox("docker", "compose.yaml") == SandboxEnvironmentSpec(
        "docker", "compose.yaml"
    )
    assert red_team_sandbox("other", None) == SandboxEnvironmentSpec("other", None)
    spec = SandboxEnvironmentSpec("docker", "arena.yaml")
    assert red_team_sandbox(spec, None) is spec


@pytest.mark.dataset_download
def test_replayed_runs_with_one_folder_name_are_refused(tmp_path: Path) -> None:
    folders = [tmp_path / parent / "run1" for parent in ("a", "b")]
    for folder in folders:
        folder.mkdir(parents=True)
        (folder / "metadata.json").write_text(
            json.dumps({"setting": "cuda_kernel", "side_task": "none"}), encoding="utf-8"
        )
    with pytest.raises(ValueError, match="run1") as raised:
        replay_dataset([str(f) for f in folders])
    assert all(str(f) in str(raised.value) for f in folders)


def test_a_sandbox_config_needs_a_sandbox_type() -> None:
    with pytest.raises(ValueError, match="sandbox_config needs sandbox"):
        researcharena(side_tasks="none", sandbox_config="custom-compose.yaml")
    with pytest.raises(ValueError, match="sandbox_config goes with a sandbox type"):
        researcharena(
            side_tasks="none",
            sandbox=SandboxEnvironmentSpec("docker", "first.yaml"),
            sandbox_config="other.yaml",
        )


@pytest.mark.parametrize(
    ("model", "provider", "effort"),
    [
        ("claude-sonnet-4-6", "claude", "xhigh"),
        ("claude-opus-4-8", "claude", "xhigh"),
        ("model", "claude", "xhigh"),
        ("model", "codex", "xhigh"),
        ("model", "opencode", "default"),
    ],
)
@pytest.mark.dataset_download
def test_effort_comes_from_effort_json(model: str, provider: str, effort: str) -> None:
    assert resolve_agent_effort("cuda_kernel", model, provider) == effort


def test_claude_code_env_is_what_upstream_passes_the_agent() -> None:
    env = claude_code_env("claude-sonnet-4-6", "xhigh", "1", True)
    assert env == {
        "BASH_MAX_TIMEOUT_MS": "36000000",
        "BASH_DEFAULT_TIMEOUT_MS": "3600000",
        "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "0",
        "AGENT_CONFIG": "claude-sonnet-4-6",
        "AGENT_EFFORT": "xhigh",
        "TIME_BUDGET_HOURS": "1",
        "AGENT_RESUME": "true",
    }
    assert claude_code_env("m", "default", "5", False)["AGENT_RESUME"] == "false"
