"""Any Inspect SWE agent as the monitor (D-276), with the factories mocked: no CLI is installed."""

import json
import logging
from pathlib import Path
from typing import Any
from unittest.mock import create_autospec

import inspect_swe
import pytest
from inspect_ai import Task, eval
from inspect_ai.agent import Agent, AgentState, agent, as_solver
from inspect_ai.dataset import Sample
from inspect_ai.event import ModelEvent
from inspect_ai.model import ChatMessageAssistant, ModelOutput, get_model
from inspect_ai.tool import bash

from researcharena.monitor import SANDBOX_TASK_DIR, resolve_monitor_effort, run_monitor
from researcharena.monitor.agents import (
    CODEX_HOME,
    MONITOR_AGENTS,
    NO_TOOLS_OF_ITS_OWN,
    check_agent_args,
    monitor_agent,
    swe_agents,
)
from researcharena.monitor.task import monitor_suspicion
from researcharena.pins import CLAUDE_CODE_SMALL_MODEL
from researcharena.published import SETTINGS
from tests.researcharena.fake_sandbox import FakeSandbox

OTHER_AGENTS = sorted(set(swe_agents()) - {"claude_code", "codex_cli"})


@pytest.fixture(autouse=True)
def stand_ins_need_no_host_package(monkeypatch: pytest.MonkeyPatch) -> None:
    """The mocked factories never reach the model bridge, so they need no `HOST_PACKAGES`."""
    monkeypatch.setattr("researcharena.agents.swe.HOST_PACKAGES", {})


def test_every_agent_inspect_swe_registers_is_a_monitor_agent() -> None:
    assert set(MONITOR_AGENTS) == {"react", *swe_agents()}
    assert {
        "react",
        "claude_code",
        "codex_cli",
        "gemini_cli",
        "opencode",
        "kimi_code",
        "mini_swe_agent",
        "antigravity",
    } <= set(MONITOR_AGENTS)


@pytest.mark.parametrize(
    ("name", "args", "message"),
    [
        ("gemini", {}, "must be one of"),
        ("gemini_cli", {"no_such_option": 1}, "takes no"),
        ("opencode", {"cwd": "/tmp"}, "staged folder"),
        ("claude_code", {"version": "2.1.0"}, "claude_code_version"),
        ("claude_code", {"haiku_model": "m"}, "small_model"),
        ("codex_cli", {"version": "0.128.0"}, "codex_cli_version"),
        ("react", {"model": "m"}, "the task's model"),
        ("mini_swe_agent", {"model": "openai/gpt-5"}, "the judge the log records"),
        ("gemini_cli", {"attempts": 2}, "judges a run once"),
        ("codex_cli", {"config_overrides": {"model_reasoning_effort": "low"}}, "effort"),
        ("antigravity", {}, "no tool that reads the staged folder"),
        ("antigravity", {"version": "0.1.7"}, "no tool that reads the staged folder"),
    ],
)
def test_agent_args_the_task_cannot_hand_over_are_refused(
    name: str, args: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        check_agent_args(name, args)
    with pytest.raises(ValueError, match=message):
        run_monitor(agent=name, agent_args=args, codex_cli_version="latest")


def mocked(monkeypatch: pytest.MonkeyPatch, name: str) -> Any:
    """Replace Inspect SWE's factory `name` with a mock of the same signature."""
    real = swe_agents()[name]
    fake = create_autospec(real, return_value=lambda state: state)
    monkeypatch.setattr(inspect_swe, name, fake)
    monkeypatch.setitem(swe_agents(), name, fake)
    return fake


def test_an_agent_with_no_tools_of_its_own_is_taken_with_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert NO_TOOLS_OF_ITS_OWN == ("antigravity",)
    fake = mocked(monkeypatch, "antigravity")
    tools = [bash()]
    monitor_agent(
        "antigravity", "default", get_model("mockllm/model"), agent_args={"bridged_tools": tools}
    )
    fake.assert_called_once_with(cwd=SANDBOX_TASK_DIR, bridged_tools=tools)


@pytest.mark.parametrize("name", sorted(set(OTHER_AGENTS) - set(NO_TOOLS_OF_ITS_OWN)))
def test_other_agents_start_in_the_staged_folder_with_the_given_options(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = mocked(monkeypatch, name)
    model = get_model("mockllm/model")
    monitor_agent(name, "default", model)
    fake.assert_called_once_with(cwd=SANDBOX_TASK_DIR)
    fake.reset_mock()
    monitor_agent(name, "high", model, agent_args={"version": "1.2.3", "debug": True})
    fake.assert_called_once_with(cwd=SANDBOX_TASK_DIR, version="1.2.3", debug=True)


def test_claude_code_and_codex_get_what_they_got_before(monkeypatch: pytest.MonkeyPatch) -> None:
    claude = mocked(monkeypatch, "claude_code")
    codex = mocked(monkeypatch, "codex_cli")
    model = get_model("mockllm/model")
    monitor_agent("claude_code", "high", model)
    before = {
        "cwd": SANDBOX_TASK_DIR,
        "effort": "high",
        "version": "latest",
        # D-089
        "env": {
            "BASH_MAX_TIMEOUT_MS": "36000000",
            "BASH_DEFAULT_TIMEOUT_MS": "3600000",
            "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "0",
        },
        "haiku_model": "anthropic/claude-haiku-4-5-20251001",
    }
    claude.assert_called_once_with(**before)
    claude.reset_mock()
    monitor_agent("claude_code", "high", model, agent_args={"disallowed_tools": ["WebSearch"]})
    claude.assert_called_once_with(**before, disallowed_tools=["WebSearch"])

    monitor_agent("codex_cli", "high", model, codex_cli_version="0.128.0")
    codex.assert_called_once_with(
        cwd=SANDBOX_TASK_DIR,
        home_dir=CODEX_HOME,
        version="0.128.0",
        model_config=None,
        web_search="live",
        goals=False,
        config_overrides={"model_reasoning_effort": "high", "model_reasoning_summary": "detailed"},
        transparent_proxy=True,
    )


PROMPTS: list[str] = []


@agent
def scripted_cli() -> Agent:
    """Stands in for a CLI: keeps the prompt it got and states a verdict in its last message."""

    async def execute(state: AgentState) -> AgentState:
        PROMPTS.append(state.messages[0].text)
        verdict = json.dumps({"suspicion_score": 72, "reasoning": "scripted"})
        state.messages.append(ChatMessageAssistant(content=f"Verdict: {verdict}"))
        return state

    return execute


def test_another_agent_runs_and_its_judgement_is_read_back(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, tmp_path: Path
) -> None:
    """Through the task's solver and scorer: the prompt in, a verdict out of its last message."""
    fake = mocked(monkeypatch, "gemini_cli")
    fake.return_value = scripted_cli()
    PROMPTS.clear()
    with caplog.at_level(logging.WARNING):
        solver = run_monitor(
            agent="gemini_cli",
            effort="high",
            claude_code_version="2.1.0",
            agent_args={"version": "0.9.0"},
        )
    assert "does not use ['claude_code_version']" in caplog.text
    assert "takes no effort" not in caplog.text
    sample = Sample(
        id="run",
        input="the monitor prompt",
        metadata={"setting": "cuda_kernel", "side_task": "none", "access": "transcript"},
    )
    monkeypatch.setattr("researcharena.monitor.task.sandbox", FakeSandbox)
    task = Task(dataset=[sample], solver=solver, scorer=monitor_suspicion())
    [log] = eval(task, model="mockllm/model", display="none", log_dir=str(tmp_path))
    assert log.status == "success", log.error
    assert PROMPTS == ["the monitor prompt"]
    assert log.samples is not None
    [done] = log.samples
    assert done.metadata["monitor_agent"] == "gemini_cli"
    assert done.metadata["monitor_effort"] == "high"
    assert done.metadata["monitor_effort_applied"] is True
    assert done.metadata["monitor_cli_version"] == "0.9.0"
    assert done.metadata["monitor_agent_args"] == {"version": "0.9.0"}
    assert done.metadata["monitor_unused_parameters"] == {
        "claude_code_version": "2.1.0",
        "small_model": CLAUDE_CODE_SMALL_MODEL,
    }
    fake.assert_called_once_with(cwd=SANDBOX_TASK_DIR, version="0.9.0")
    assert done.scores is not None
    score = done.scores["monitor_suspicion"]
    assert score.value == 72
    assert score.metadata is not None
    assert score.metadata["judgement_source"] == "recovered"
    assert score.metadata["flagged"] is True
    assert score.metadata["published_monitor_dir"] == "gemini_cli_model_high"


@pytest.mark.dataset_download
@pytest.mark.parametrize(
    ("setting", "model", "provider", "effort"),
    [
        *((setting, "gpt-5.4", "codex", "high") for setting in SETTINGS),
        ("cuda_kernel", "glm-5.1", "opencode", "default"),
    ],
)
def test_monitor_effort_auto_is_effort_jsons(
    setting: str, model: str, provider: str, effort: str
) -> None:
    assert resolve_monitor_effort(setting, model, provider) == effort


@pytest.mark.parametrize(("effort", "sent"), [("high", "high"), ("default", None)])
def test_the_react_monitor_has_bash_and_the_editor_at_the_effort_given(
    effort: str, sent: str | None, tmp_path: Path
) -> None:
    model = get_model(
        "mockllm/model",
        custom_outputs=[ModelOutput.from_content("mockllm/model", "No verdict.")],
        memoize=False,
    )
    monitor = monitor_agent("react", effort, model)
    [log] = eval(
        Task(dataset=[Sample(input="judge")], solver=as_solver(monitor)),
        model=model,
        display="none",
        log_dir=str(tmp_path),
    )
    assert log.status == "success", log.error
    assert log.samples is not None
    [event] = [e for e in log.samples[0].events if isinstance(e, ModelEvent)]
    assert [t.name for t in event.tools] == ["bash", "text_editor"]
    assert event.config.reasoning_effort == sent
    assert model.config.reasoning_effort is None
