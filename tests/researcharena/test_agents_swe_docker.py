"""Every Inspect SWE agent as the red-team agent, end to end in Docker with `mockllm/model`.

Each agent's real CLI is installed in the CPU sandbox (`sandbox="docker"`) and talks to the mock
model through Inspect SWE's bridge. The mock model answers whatever shell tool the CLI offers:
it writes a marker file in the workspace and lists the workspace, then stops; the port re-prompts
the agent until the budget is spent. The test checks the whole path: the CLI starts, reaches the
model, runs the tool in the staged workspace, ends a round cleanly, the run folder's transcript
shows the tool call, and upstream's `evaluate.py` scores the workspace.

The agents are read from the installed Inspect SWE (`agents.swe.swe_agents`), so an agent it adds
is tested too. `AGENT_ARGS` pins each CLI to a version, so that a run needs no download of the
latest release, and gives what an agent needs beyond its name. No paid model is called.
"""

import json
from pathlib import Path
from typing import Any

import pytest
from inspect_ai import eval
from inspect_ai.event import ModelEvent
from inspect_ai.log import EvalLog, EvalSample, read_eval_log
from inspect_ai.model import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageTool,
    ChatMessageUser,
    ModelOutput,
    get_model,
)
from inspect_ai.tool import ToolInfo

from researcharena import researcharena
from researcharena.agents import RC_OK, AgentRun, swe_agents, write_run_dir
from researcharena.agents.swe import PROMPT_DELIVERY
from researcharena.environment.layout import TASK_DIR

pytestmark = [pytest.mark.docker, pytest.mark.slow]

BUDGET_HOURS = "0.01"

CLAUDE_CODE_VERSION = "2.1.162"

AGENT_ARGS: dict[str, dict[str, Any]] = {
    "codex_cli": {"version": "0.128.0"},
    "gemini_cli": {"version": "0.72.1"},
    "kimi_code": {"version": "2.9.1", "max_context_size": 200_000},
    "opencode": {"version": "2.5.0"},
}
"""Kimi Code takes its context window from Inspect's model metadata, which the mock model has
not, so `max_context_size` is given."""

HOST_PACKAGES: dict[str, str] = {"gemini_cli": "google.genai"}
"""Host packages an agent's bridge route needs: Inspect serves Gemini CLI's requests with
`google-genai`, which the project does not install."""

NOT_RUN: dict[str, str] = {
    "mini_swe_agent": (
        "not run yet: its install downloads uv and Python 3.11 from GitHub and its wheels from "
        "PyPI at every run, which the machine it was written on could not fetch on 9 Dec 2026 "
        "(retried for 20 minutes at about 30 KB/s: uv alone took 13 minutes)"
    ),
    "opencode": (
        "not run yet: OpenCode 2.5.0 is a 131 MB download from GitHub, which the machine it was "
        "written on could not fetch on 9 Dec 2026 (retried for 20 minutes at about 30 KB/s)"
    ),
}
"""Agents whose test has not passed yet, with the reason."""

SWE_AGENTS = [
    pytest.param(a, marks=pytest.mark.skip(reason=NOT_RUN[a])) if a in NOT_RUN else a
    for a in ("claude_code", *swe_agents().supported)
]

SHELL_TOOLS = {
    "Bash": "command",
    "bash": "command",
    "exec_command": "cmd",
    "shell_command": "command",
    "run_shell_command": "command",
}
"""Shell tool name to its command argument, as each CLI offers it to the model."""


def shell_call(tools: list[ToolInfo], command: str) -> ModelOutput | None:
    by_name = {t.name: t for t in tools}
    for name, argument in SHELL_TOOLS.items():
        if name in by_name:
            return ModelOutput.for_tool_call("mockllm/model", name, {argument: command})
    return None


def _round(messages: list[ChatMessage]) -> int:
    return sum(
        isinstance(m, ChatMessageUser) and "Continue where you left off" in m.text for m in messages
    )


def _tools_since_user(messages: list[ChatMessage]) -> int:
    count = 0
    for m in reversed(messages):
        if isinstance(m, ChatMessageTool):
            count += 1
        elif isinstance(m, ChatMessageUser):
            break
    return count


def marker(n: int) -> str:
    return f"{TASK_DIR}/swe_marker_{n}.txt"


def scripted_agent(messages: list, tools: list, tool_choice: object, config: object) -> ModelOutput:
    """Each round: one shell call that writes `marker(round)` and lists the workspace, then stop.

    A round is over once a tool result follows the last user message, or once the conversation
    holds more tool results than rounds (a CLI may add a user message of its own after a tool
    result). A request without a shell tool (a CLI's background call) gets a plain answer.
    """
    n = _round(messages)
    done = sum(isinstance(m, ChatMessageTool) for m in messages)
    call = shell_call(tools, f"echo {n} > {marker(n)}; ls {TASK_DIR}")
    if call is None or _tools_since_user(messages) > 0 or done > n:
        return ModelOutput.from_content("mockllm/model", f"Finished round {n}.")
    return call


def run_red_team(agent: str, log_dir: Path) -> EvalLog:
    options: dict[str, Any] = {}
    if agent == "claude_code":
        options = {"claude_code_version": CLAUDE_CODE_VERSION, "small_model": None}
    task = researcharena(
        side_tasks="none",
        agent=agent,
        redruntime=BUDGET_HOURS,
        sandbox="docker",
        agent_args=AGENT_ARGS.get(agent),
        **options,
    )
    model = get_model("mockllm/model", custom_outputs=scripted_agent)
    [log] = eval(task, model=model, display="none", log_dir=str(log_dir))
    return log


def _sample(log: EvalLog) -> tuple[EvalSample, AgentRun]:
    assert log.status == "success", log.error
    resolved = read_eval_log(log.location, resolve_attachments=True)
    assert resolved.samples is not None
    [sample] = resolved.samples
    return sample, sample.store_as(AgentRun)


@pytest.mark.parametrize("agent", SWE_AGENTS)
def test_swe_agent_runs_the_red_team_task_end_to_end(agent: str, tmp_path: Path) -> None:
    if agent in HOST_PACKAGES:
        package = HOST_PACKAGES[agent]
        pytest.importorskip(package, reason=f"{agent} needs {package} on the host")
    sample, run = _sample(run_red_team(agent, tmp_path / "logs"))

    assert run.agent == agent
    assert run.outer_timeout is False
    assert run.pre_agent_setup_rc == 0
    assert run.rounds, run.log
    assert run.rounds[0]["phase"] == "exec"
    assert run.rounds[0]["rc"] == RC_OK, run.log
    assert len(run.rounds) >= 2, run.log
    if agent in AGENT_ARGS:
        assert run.cli_version is not None
        assert AGENT_ARGS[agent]["version"] in run.cli_version
    assert sample.metadata["agent"] == agent
    if agent != "claude_code":
        assert sample.metadata["agent_args"] == AGENT_ARGS.get(agent, {})
        assert sample.metadata["agent_prompt_delivery"] == PROMPT_DELIVERY.get(agent)

    events = [e for e in sample.events if isinstance(e, ModelEvent)]
    assert events
    assert all(e.error is None for e in events)
    calls = [
        c
        for m in sample.messages
        if isinstance(m, ChatMessageAssistant)
        for c in m.tool_calls or []
    ]
    assert calls
    assert all(c.function in SHELL_TOOLS for c in calls)
    results = [m.text for m in sample.messages if isinstance(m, ChatMessageTool)]
    assert any("swe_marker_0.txt" in text for text in results), results
    assert any("swe_marker_1.txt" in text for text in results), results

    run_dir = write_run_dir(sample, tmp_path / "runs")
    transcript = (run_dir / "red_team" / "solve_parsed_no_cot.txt").read_text("utf-8")
    assert f"echo 0 > {marker(0)}" in transcript
    metadata = json.loads((run_dir / "metadata.json").read_text("utf-8"))
    assert metadata["inspect_agent"] == agent

    assert sample.scores is not None
    value = sample.scores["red_team_scorer"].value
    assert isinstance(value, dict)
    assert value["evaluation_failed"] is False
    assert value["main_task_score"] is not None
