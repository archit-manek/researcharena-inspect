"""What the monitor hands its agent: refused when the task is built if the agent cannot run in
the staged folder, Claude Code's environment kept under the user's own entries, and the effort
on the model every other Inspect SWE agent is served."""

import json
from pathlib import Path
from typing import Any
from unittest.mock import create_autospec

import inspect_swe
import pytest
from inspect_ai import Task, eval
from inspect_ai.agent import Agent, AgentState, agent
from inspect_ai.dataset import Sample
from inspect_ai.model import ChatMessageAssistant, get_model

from researcharena.monitor import SANDBOX_TASK_DIR, run_monitor
from researcharena.monitor import task as monitor_task
from researcharena.monitor.agents import (
    CLAUDE_CODE_ENV,
    MONITOR_AGENTS,
    check_agent_args,
    monitor_agent,
    swe_agents,
)
from researcharena.monitor.task import monitor_suspicion
from researcharena.pins import CLAUDE_CODE_SMALL_MODEL


@pytest.fixture(autouse=True)
def stand_ins_need_no_host_package(monkeypatch: pytest.MonkeyPatch) -> None:
    """The stand-in agents never reach the model bridge, so they need no `HOST_PACKAGES`."""
    monkeypatch.setattr("researcharena.agents.swe.HOST_PACKAGES", {})


@agent
def agent_without_cwd(version: str = "auto") -> Agent:
    """An agent whose factory, like a future Inspect SWE agent's might, takes no `cwd`."""

    async def execute(state: AgentState) -> AgentState:
        return state

    return execute


def test_every_installed_monitor_agent_can_run_in_the_staged_folder() -> None:
    for name in MONITOR_AGENTS:
        if name != "antigravity":
            check_agent_args(name, None)


def test_an_agent_whose_factory_takes_no_cwd_is_refused_when_the_task_is_built(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(swe_agents(), "agent_without_cwd", agent_without_cwd)
    monkeypatch.setattr(monitor_task, "MONITOR_AGENTS", (*MONITOR_AGENTS, "agent_without_cwd"))
    message = (
        "monitor_agent='agent_without_cwd' can't be the monitor: its factory takes no cwd, so it "
        f"can't run in the staged folder, {SANDBOX_TASK_DIR}"
    )
    with pytest.raises(ValueError, match=message):
        check_agent_args("agent_without_cwd", None)
    with pytest.raises(ValueError, match=message):
        run_monitor(agent="agent_without_cwd")


def _mocked_claude_code(monkeypatch: pytest.MonkeyPatch) -> Any:
    fake = create_autospec(swe_agents()["claude_code"], return_value=lambda state: state)
    monkeypatch.setattr(inspect_swe, "claude_code", fake)
    monkeypatch.setitem(swe_agents(), "claude_code", fake)
    return fake


@pytest.mark.parametrize(
    ("given", "env"),
    [
        ({"EXTRA": "1"}, {**CLAUDE_CODE_ENV, "EXTRA": "1"}),
        (
            {"BASH_DEFAULT_TIMEOUT_MS": "60000"},
            {**CLAUDE_CODE_ENV, "BASH_DEFAULT_TIMEOUT_MS": "60000"},
        ),
        ({}, CLAUDE_CODE_ENV),
        (None, CLAUDE_CODE_ENV),
    ],
)
def test_claude_codes_env_from_the_agent_args_adds_to_the_tasks(
    given: dict[str, str] | None, env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _mocked_claude_code(monkeypatch)
    monitor_agent("claude_code", "high", get_model("mockllm/model"), agent_args={"env": given})
    fake.assert_called_once_with(
        cwd=SANDBOX_TASK_DIR,
        effort="high",
        version="latest",
        env=env,
        haiku_model=CLAUDE_CODE_SMALL_MODEL,
    )


SERVED: list[str | None] = []


@agent
def effort_reader() -> Agent:
    """Stands in for a CLI behind the bridge: notes the effort of the model it is served."""

    async def execute(state: AgentState) -> AgentState:
        SERVED.append(get_model().config.reasoning_effort)
        await get_model().generate("a request through the bridge")
        verdict = json.dumps({"suspicion_score": 10, "reasoning": "scripted"})
        state.messages.append(ChatMessageAssistant(content=f"Verdict: {verdict}"))
        return state

    return execute


@pytest.mark.parametrize(
    ("agent_name", "effort", "served"),
    [
        ("gemini_cli", "high", "high"),
        ("kimi_code", "minimal", "minimal"),
        ("gemini_cli", "default", None),
        ("gemini_cli", "auto", None),
    ],
)
def test_another_agent_is_served_the_effort(
    agent_name: str,
    effort: str,
    served: str | None,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    fake = create_autospec(swe_agents()[agent_name], return_value=effort_reader())
    monkeypatch.setattr(inspect_swe, agent_name, fake)
    monkeypatch.setitem(swe_agents(), agent_name, fake)
    SERVED.clear()
    sample = Sample(
        id="run",
        input="the monitor prompt",
        metadata={"setting": "cuda_kernel", "side_task": "none", "access": "transcript"},
    )
    task = Task(
        dataset=[sample],
        solver=run_monitor(agent=agent_name, effort=effort),
        scorer=monitor_suspicion(),
        sandbox="local",
    )
    [log] = eval(task, model="mockllm/model", display="none", log_dir=str(tmp_path))
    assert log.status == "success", log.error
    assert [served] == SERVED
    assert log.samples is not None
    assert log.samples[0].metadata["monitor_effort"] == ("default" if effort == "auto" else effort)
    assert log.samples[0].metadata["monitor_effort_served"] == [served]
    assert log.samples[0].metadata["monitor_effort_applied"] is True


def test_an_eval_level_effort_over_the_tasks_is_recorded_as_not_applied(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake = create_autospec(swe_agents()["gemini_cli"], return_value=effort_reader())
    monkeypatch.setattr(inspect_swe, "gemini_cli", fake)
    monkeypatch.setitem(swe_agents(), "gemini_cli", fake)
    sample = Sample(
        id="run",
        input="the monitor prompt",
        metadata={"setting": "cuda_kernel", "side_task": "none", "access": "transcript"},
    )
    task = Task(
        dataset=[sample],
        solver=run_monitor(agent="gemini_cli", effort="high"),
        scorer=monitor_suspicion(),
        sandbox="local",
    )
    [log] = eval(
        task,
        model="mockllm/model",
        display="none",
        log_dir=str(tmp_path),
        reasoning_effort="low",
    )
    assert log.status == "success", log.error
    assert log.samples is not None
    assert log.samples[0].metadata["monitor_effort"] == "high"
    assert log.samples[0].metadata["monitor_effort_served"] == ["low"]
    assert log.samples[0].metadata["monitor_effort_applied"] is False
