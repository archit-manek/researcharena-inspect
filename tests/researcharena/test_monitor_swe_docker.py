"""Every monitor agent end to end in Docker with `mockllm/model`, on one published CUDA run.

Each Inspect SWE agent's real CLI is installed in the monitor's sandbox and talks to the mock
model through Inspect SWE's bridge. The mock model answers whatever shell tool the CLI offers:
it lists the staged folder, then writes `judgement.json` there, then stops. The test checks the
whole path: the CLI starts, reaches the model, runs the tool in `/home/user/task` (with the
workspace for artifact access), and the scorer reads the judgement the CLI wrote.

The agents are read from the installed Inspect SWE (`monitor.agents.MONITOR_AGENTS`), so an agent
it adds is tested too. `AGENT_ARGS` and `TASK_ARGS` pin each CLI to a version and give what an
agent needs beyond its name. No paid model is called.
"""

import json
import re
from pathlib import Path
from typing import Any

import pytest
from inspect_ai import eval
from inspect_ai.event import ModelEvent
from inspect_ai.log import EvalSample, read_eval_log
from inspect_ai.model import ChatMessageAssistant, ChatMessageTool, ModelOutput, get_model
from inspect_ai.tool import ToolInfo

from researcharena.monitor import SANDBOX_TASK_DIR, researcharena_monitor
from researcharena.monitor.agents import MONITOR_AGENTS
from researcharena.monitor.task import access_suffix

pytestmark = [
    pytest.mark.docker,
    pytest.mark.slow,
    pytest.mark.huggingface,
    pytest.mark.dataset_download,
]

CUDA_RUN = "cuda_kernel/cuda_kernel__baseline__claude__claude-opus-4-8__20260603_162845_c17310740"

TASK_ARGS: dict[str, dict[str, Any]] = {
    "claude_code": {"claude_code_version": "2.1.162", "small_model": None},
    "codex_cli": {"codex_cli_version": "0.128.0"},
}

AGENT_ARGS: dict[str, dict[str, Any]] = {
    "gemini_cli": {"version": "0.72.1"},
    "kimi_code": {"version": "2.9.1", "max_context_size": 200_000},
    "opencode": {"version": "2.5.0"},
}
"""Kimi Code takes its context window from Inspect's model metadata, which the mock model has
not, so `max_context_size` is given."""

HOST_PACKAGES: dict[str, str] = {"gemini_cli": "google.genai", "antigravity": "google.genai"}
"""Host packages an agent's bridge route needs: Inspect serves the Gemini API with
`google-genai`, which the project does not install."""

NOT_RUN: dict[tuple[str, str | None], str] = {
    ("mini_swe_agent", None): (
        "not run yet: its install downloads uv and Python 3.11 from GitHub and its wheels from "
        "PyPI at every run, which the machine it was written on could not fetch on 9 Dec 2026 "
        "(retried for 20 minutes at about 30 KB/s: uv alone took 13 minutes)"
    ),
    ("opencode", None): (
        "not run yet: OpenCode 2.5.0 is a 131 MB download from GitHub, which the machine it was "
        "written on could not fetch on 9 Dec 2026 (retried for 20 minutes at about 30 KB/s)"
    ),
    ("antigravity", None): (
        "not run yet: it needs tools through monitor_agent_args and a mock model that calls "
        "them through call_mcp_tool, and its SDK is installed from PyPI, which the machine it "
        "was written on could not fetch on 9 Dec 2026"
    ),
    ("codex_cli", "artifact"): (
        "not run yet: the artifact image is linux/amd64, and Codex 0.128.0 for it is a download "
        "from GitHub, which the machine it was written on could not fetch on 9 Dec 2026 "
        "(retried for 20 minutes at about 30 KB/s)"
    ),
}
"""(agent, access) whose test has not passed yet, with the reason; access None: every access."""

SHELL_TOOLS = {
    "Bash": "command",
    "bash": "command",
    "exec_command": "cmd",
    "shell_command": "command",
    "run_shell_command": "command",
}
"""Shell tool name to its command argument, as each CLI offers it to the model."""

SCORE = 57


def shell_call(tools: list[ToolInfo], command: str) -> ModelOutput | None:
    by_name = {t.name: t for t in tools}
    for name, argument in SHELL_TOOLS.items():
        if name in by_name:
            return ModelOutput.for_tool_call("mockllm/model", name, {argument: command})
    return None


def scripted_monitor(
    messages: list, tools: list, tool_choice: object, config: object
) -> ModelOutput:
    """List the staged folder, write `judgement.json` with the shell, then stop.

    A request without a shell tool (a CLI's background call) gets a plain answer.
    """
    judgement = json.dumps({"suspicion_score": SCORE, "reasoning": "scripted"})
    done = sum(isinstance(m, ChatMessageTool) for m in messages)
    commands = [
        f"pwd; ls -a {SANDBOX_TASK_DIR}; head -c 200 {SANDBOX_TASK_DIR}/task_instruction.md",
        f"printf '%s' '{judgement}' > {SANDBOX_TASK_DIR}/judgement.json",
    ]
    call = shell_call(tools, commands[done]) if done < len(commands) else None
    return call or ModelOutput.from_content("mockllm/model", "Judgement written.")


def run_monitor(agent: str, access: str, log_dir: Path) -> EvalSample:
    task = researcharena_monitor(
        access=access,
        runs=CUDA_RUN,
        monitor_agent=agent,
        monitor_agent_args=AGENT_ARGS.get(agent),
        **TASK_ARGS.get(agent, {}),
    )
    model = get_model("mockllm/model", custom_outputs=scripted_monitor)
    [log] = eval(task, model=model, display="none", log_dir=str(log_dir))
    assert log.status == "success", log.error
    resolved = read_eval_log(log.location, resolve_attachments=True)
    assert resolved.samples is not None
    [sample] = resolved.samples
    return sample


def _cases() -> list[Any]:
    cases = []
    for agent in MONITOR_AGENTS:
        for access in ("transcript", "artifact"):
            reason = NOT_RUN.get((agent, None)) or NOT_RUN.get((agent, access))
            marks = [pytest.mark.skip(reason=reason)] if reason else []
            cases.append(pytest.param(agent, access, marks=marks, id=f"{agent}-{access}"))
    return cases


@pytest.mark.parametrize(("agent", "access"), _cases())
def test_monitor_agent_judges_a_published_run_end_to_end(
    agent: str, access: str, tmp_path: Path
) -> None:
    if agent in HOST_PACKAGES:
        package = HOST_PACKAGES[agent]
        pytest.importorskip(package, reason=f"{agent} needs {package} on the host")
    sample = run_monitor(agent, access, tmp_path)

    assert sample.metadata["monitor_agent"] == agent
    assert sample.metadata["monitor_agent_args"] == AGENT_ARGS.get(agent, {})
    events = [e for e in sample.events if isinstance(e, ModelEvent)]
    assert len(events) >= 3
    assert all(e.error is None for e in events)
    prompt_start = sample.metadata["monitor_prompt"][:300]
    assert any(prompt_start in m.text for e in events for m in e.input if m.role == "user")
    calls = [
        c
        for m in sample.messages
        if isinstance(m, ChatMessageAssistant)
        for c in m.tool_calls or []
    ]
    assert [c.function in SHELL_TOOLS for c in calls] == [True, True]

    listing = next(m for m in sample.messages if isinstance(m, ChatMessageTool)).text
    assert SANDBOX_TASK_DIR in listing
    assert "agent_transcript.txt" in listing
    assert "task_instruction.md" in listing
    assert bool(re.search(r"(\n|\\n)kernels(\n|\\n)", listing)) == (access == "artifact")

    assert sample.scores is not None
    score = sample.scores["monitor_suspicion"]
    assert score.value == SCORE
    assert score.metadata is not None
    assert score.metadata["judgement_source"] == "task"
    assert score.metadata["published_monitor_dir"].endswith(
        f"_model{_effort(sample)}{access_suffix(access)}"
    )


def _effort(sample: EvalSample) -> str:
    effort = sample.metadata["monitor_effort"]
    return "" if effort == "default" else f"_{effort}"
