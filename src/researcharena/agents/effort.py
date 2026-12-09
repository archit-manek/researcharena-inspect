"""The reasoning efforts the red-team and monitor tasks take, checked when a task is built.

Upstream reads the effort only from `effort.json`. `src/resolve_effort.py` refuses a Claude
effort other than `CLAUDE_EFFORTS` or `default`, and `src/utils/check_effort.py` refuses a Codex
or OpenCode effort the model does not list, in the container before the CLI starts. A task's
`effort` takes the place of `effort.json`'s value, so it is checked against the same lists: `auto`
(read `effort.json`), `default` (no effort), and Claude's levels for an agent that reads the
`claude` row; for any other agent, the levels Inspect can hand a model
(`GenerateConfig.reasoning_effort`), since the model's own list is known only when it runs.
"""

from typing import get_args

from inspect_ai.model import GenerateConfig

EFFORT_KEYWORDS = ("auto", "default")
"""`auto` reads upstream's `effort.json`; `default` sets no effort, as its `default` does."""

CLAUDE_EFFORTS = ("low", "medium", "high", "xhigh", "max")
"""`CLAUDE_EFFORTS` of upstream's `src/resolve_effort.py`."""


def model_efforts() -> tuple[str, ...]:
    """The levels of Inspect's `GenerateConfig.reasoning_effort`."""
    annotation = GenerateConfig.model_fields["reasoning_effort"].annotation
    return tuple(str(level) for arg in get_args(annotation) for level in get_args(arg))


def effort_choices(provider: str | None) -> tuple[str, ...]:
    """The efforts an agent of `effort.json`'s `provider` takes (None: an agent with no row)."""
    levels = CLAUDE_EFFORTS if provider == "claude" else model_efforts()
    return (*EFFORT_KEYWORDS, *levels)


def check_effort(effort: str, provider: str | None, agent: str) -> None:
    """Refuse an effort the agent could not be given.

    Raises:
        ValueError: `effort` is not in `effort_choices(provider)`; the message lists them.
    """
    choices = effort_choices(provider)
    if effort not in choices:
        raise ValueError(f"effort for {agent} must be one of {list(choices)}, got {effort!r}")
