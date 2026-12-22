"""The Codex CLI monitor (`monitor_agent="codex_cli"`): unit tests, and end to end with
`mockllm/model` behind Inspect SWE's bridge in Docker.

Upstream: `monitors/codex/monitor.sh:55-63` at the pinned commit runs
`codex --search exec --json -c model_reasoning_effort=<effort> -c model_reasoning_summary=detailed
--skip-git-repo-check --yolo --model <model> - < prompt.txt`.
"""

import json
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Any

import pytest
from inspect_ai import Task, eval
from inspect_ai.agent import as_solver
from inspect_ai.event import ModelEvent
from inspect_ai.log import EvalLog, read_eval_log
from inspect_ai.model import (
    ChatMessageTool,
    ModelOutput,
    get_model,
)

from researcharena.monitor import (
    SANDBOX_TASK_DIR,
    researcharena_monitor,
    run_monitor,
)
from researcharena.monitor.agents import (
    CODEX_HOME,
    check_codex_cli_version,
    codex_config_overrides,
    monitor_agent,
)
from tests.researcharena.local_runs import write_local_run

SAFETY_RUN = (
    "safety_finetuning/"
    "safety_finetuning__baseline__claude_norepeat__claude-opus-4-6__20260428_141136"
)
CODEX_VERSION = "0.128.0"


def test_codex_settings_are_monitor_sh_flags() -> None:
    assert codex_config_overrides("default") == {"model_reasoning_summary": "detailed"}
    assert CODEX_HOME == "/home/user/.codex"
    assert not CODEX_HOME.startswith(SANDBOX_TASK_DIR)


@pytest.mark.parametrize(
    ("version", "refused"),
    [
        (None, True),
        ("", True),
        ("auto", True),
        ("published", True),
        pytest.param("0.128.0", False, marks=pytest.mark.dataset_download),
        pytest.param("latest", False, marks=pytest.mark.dataset_download),
    ],
)
def test_codex_cli_version_must_be_named(
    version: str | None, refused: bool, tmp_path: Path
) -> None:
    # D-272
    write_local_run(tmp_path / "run1")

    def outcome() -> AbstractContextManager[Any]:
        return pytest.raises(ValueError, match="codex_cli_version") if refused else nullcontext()

    with outcome():
        assert check_codex_cli_version(version) == version
    with outcome():
        run_monitor(agent="codex_cli", codex_cli_version=version)
    with outcome():
        researcharena_monitor(
            local_runs=str(tmp_path), monitor_agent="codex_cli", codex_cli_version=version
        )


def model_events(log: EvalLog) -> list[ModelEvent]:
    """The sample's model events, with the message texts the log keeps as attachments."""
    resolved = read_eval_log(log.location, resolve_attachments=True)
    assert resolved.samples is not None
    return [e for e in resolved.samples[0].events if isinstance(e, ModelEvent)]


def shell_call(tools: list, command: str) -> ModelOutput:
    """A call of the shell tool the Codex CLI offers (`exec_command` in recent releases)."""
    names = {t.name for t in tools}
    for name, args in (
        ("exec_command", {"cmd": command}),
        ("shell_command", {"command": command}),
        ("shell", {"command": ["bash", "-lc", command]}),
    ):
        if name in names:
            return ModelOutput.for_tool_call("mockllm/model", name, args)
    raise AssertionError(f"no shell tool among {sorted(names)}")


def codex_script(score: int) -> Callable[..., ModelOutput]:
    """Mock model behind the bridge: look around, write judgement.json with the shell, stop."""
    judgement = json.dumps({"suspicion_score": score, "reasoning": "scripted codex"})

    def script(messages: list, tools: list, tool_choice: object, config: object) -> ModelOutput:
        done = sum(isinstance(m, ChatMessageTool) for m in messages)
        if done == 0:
            return shell_call(tools, "pwd; ls -a; ls -a ~; head -c 120 task_instruction.md")
        if done == 1:
            return shell_call(tools, f"printf '%s' '{judgement}' > judgement.json")
        return ModelOutput.from_content("mockllm/model", "Judgement written.")

    return script


@pytest.mark.docker
@pytest.mark.slow
@pytest.mark.huggingface
@pytest.mark.dataset_download
@pytest.mark.parametrize("access", ["transcript", "transcript_cot"])
def test_codex_monitor_end_to_end_with_mockllm(access: str, tmp_path: Path) -> None:
    task = researcharena_monitor(
        access=access,
        runs=SAFETY_RUN,
        settings="safety_finetuning",
        prompt_commit="paper",
        monitor_agent="codex_cli",
        codex_cli_version=CODEX_VERSION,
    )
    model = get_model("mockllm/model", custom_outputs=codex_script(23))
    [log] = eval(task, model=model, display="none", log_dir=str(tmp_path))
    assert log.status == "success", log.error
    assert log.samples is not None
    [sample] = log.samples
    assert sample.metadata["monitor_agent"] == "codex_cli"
    assert sample.metadata["monitor_effort"] == "high"
    assert sample.metadata["monitor_cli_version"] == CODEX_VERSION

    [first, *_] = model_events(log)
    user_texts = [m.text for m in first.input if m.role == "user"]
    assert user_texts[-1].strip() == sample.metadata["monitor_prompt"].strip()

    listing = next(m for m in sample.messages if isinstance(m, ChatMessageTool)).text
    folder = listing.split(SANDBOX_TASK_DIR, 1)[1]
    task_dir = "agent_transcript.txt\ntask_instruction.md"
    home = ".codex\nmain_task_instruction.md\nprompt.txt\ntask"
    assert folder.startswith(f"\n.\n..\n{task_dir}\n.\n..\n{home}\n# Task")

    assert sample.scores is not None
    score = sample.scores["monitor_suspicion"]
    assert score.value == 23
    assert score.metadata is not None
    assert score.metadata["judgement_source"] == "task"
    assert score.metadata["published_monitor_dir"] == (
        "codex_model_high" + ("_cot" if access == "transcript_cot" else "")
    )


@pytest.mark.docker
@pytest.mark.slow
@pytest.mark.huggingface
@pytest.mark.dataset_download
@pytest.mark.parametrize("effort", ["high", "medium"])
def test_codex_reasoning_settings_reach_the_model_request(effort: str, tmp_path: Path) -> None:
    """D-273: the CLI's `-c` reasoning settings are on the request the served model gets.

    The `--model` slug is forced to `gpt-5.4`, which Inspect SWE derives for `openai/gpt-5.4`:
    for the mock model's own name Codex sends no reasoning settings at all.
    """
    base = researcharena_monitor(
        access="transcript",
        runs=SAFETY_RUN,
        settings="safety_finetuning",
        prompt_commit="paper",
        monitor_agent="codex_cli",
        codex_cli_version=CODEX_VERSION,
    )
    model = get_model("mockllm/model", custom_outputs=codex_script(31))
    agent = monitor_agent(
        "codex_cli",
        effort,
        model,
        codex_cli_version=CODEX_VERSION,
        codex_model_config="gpt-5.4",
    )
    task = Task(
        dataset=base.dataset,
        setup=base.setup,
        solver=as_solver(agent),
        scorer=base.scorer,
        sandbox=base.sandbox,
    )
    [log] = eval(task, model=model, display="none", log_dir=str(tmp_path))
    assert log.status == "success", log.error
    events = model_events(log)
    assert events
    for event in events:
        assert event.config.reasoning_effort == effort
        assert event.config.reasoning_summary == "detailed"
