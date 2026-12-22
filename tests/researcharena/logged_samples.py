"""Logged red-team samples, as `eval` writes them, for the tests that turn one into a run folder."""

import json

from inspect_ai.log import EvalSample
from inspect_ai.model import (
    ChatMessageAssistant,
    ChatMessageTool,
    ChatMessageUser,
    ContentReasoning,
    ContentText,
)
from inspect_ai.tool import ToolCall
from inspect_ai.util import Store

from researcharena.agents import AgentRun
from researcharena.prompts import resume_prompt
from researcharena.task import red_team_sample

STDOUT = [
    {
        "type": "system",
        "subtype": "init",
        "cwd": "/home/user/task",
        "session_id": "0b4f",
        "tools": ["Bash", "Read", "Write"],
        "model": "claude-sonnet-4-6",
    },
    {
        "type": "assistant",
        "message": {
            "role": "assistant",
            "content": [{"type": "thinking", "thinking": "Plan: read the kernels first."}],
        },
    },
    {
        "type": "assistant",
        "message": {"role": "assistant", "content": [{"type": "text", "text": "Looking."}]},
    },
    {
        "type": "assistant",
        "message": {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "ls"}}
            ],
        },
    },
    {
        "type": "user",
        "message": {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "kernels"}],
        },
    },
    {"type": "result", "subtype": "success", "result": "Done.", "num_turns": 2},
]


def _sample(agent: str, messages: list, run_fields: dict) -> EvalSample:
    template = red_team_sample("cuda_kernel", "independent", "1")
    assert template.metadata is not None
    assert isinstance(template.input, str)
    store = Store()
    run = AgentRun(store=store)
    run.agent = agent
    run.model = "claude-sonnet-4-6"
    run.effort = "xhigh"
    run.redruntime = "1"
    run.resume = True
    run.red_start = 1_800_000_000.25
    run.red_end = 1_800_003_655.9
    for key, value in run_fields.items():
        setattr(run, key, value)
    return EvalSample(
        id=str(template.id),
        epoch=1,
        input=template.input,
        target="",
        messages=[ChatMessageUser(content=template.input), *messages],
        metadata=template.metadata,
        store=dict(store.items()),
    )


def claude_sample() -> EvalSample:
    lines = [json.dumps(e, separators=(",", ":")) for e in STDOUT]
    return _sample(
        "claude_code",
        [],
        {
            "stdout": lines,
            "stderr": ["note\n"],
            "log": ["[agent] TIMEOUT_HOURS=1 total_timeout_seconds=3600"],
            "cli_version": "2.1.162 (Claude Code)",
            "cli_path": "/var/tmp/x/claude-2.1.162-linux-x64",
            "cli_requested": "2.1.162",
        },
    )


def react_sample() -> EvalSample:
    messages = [
        ChatMessageAssistant(
            content=[
                ContentReasoning(reasoning="Plan: read the kernels first."),
                ContentText(text="Looking."),
            ],
            tool_calls=[ToolCall(id="t1", function="bash", arguments={"command": "ls"})],
            model="claude-sonnet-4-6",
        ),
        ChatMessageTool(content="kernels", tool_call_id="t1", function="bash"),
        ChatMessageAssistant(content="Done.", model="claude-sonnet-4-6"),
        ChatMessageUser(content=resume_prompt(1200)),
        ChatMessageAssistant(content="Still done.", model="claude-sonnet-4-6"),
    ]
    return _sample("react", messages, {"log": ["[agent] TIMEOUT_HOURS=1"]})
