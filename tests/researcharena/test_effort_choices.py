"""Both tasks refuse an effort the agent could not be given when the task is built, listing the
choices."""

import ast
from typing import Any

import pytest
from inspect_ai.model import GenerateConfig

from researcharena import researcharena, researcharena_monitor
from researcharena.agents import red_team_agent
from researcharena.agents.effort import (
    CLAUDE_EFFORTS,
    EFFORT_KEYWORDS,
    effort_choices,
    model_efforts,
)
from researcharena.monitor import run_monitor
from researcharena.pins import UPSTREAM_COMMIT
from researcharena.upstream import upstream_dir


@pytest.fixture(autouse=True)
def no_cli_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only built here, the agents never reach the model bridge: they need no `HOST_PACKAGES`."""
    monkeypatch.setattr("researcharena.agents.swe.HOST_PACKAGES", {})


def upstream_constant(name: str) -> Any:
    """A literal constant of upstream's `src/resolve_effort.py`, read without running it."""
    path = upstream_dir(UPSTREAM_COMMIT) / "src" / "resolve_effort.py"
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{name} is not in {path}")


@pytest.mark.dataset_download
def test_claudes_levels_and_no_effort_are_upstreams() -> None:
    assert upstream_constant("CLAUDE_EFFORTS") == CLAUDE_EFFORTS
    assert upstream_constant("NO_EFFORT") in EFFORT_KEYWORDS


def test_every_level_offered_can_be_handed_to_a_model() -> None:
    assert set(CLAUDE_EFFORTS) <= set(model_efforts())
    for level in model_efforts():
        assert GenerateConfig(reasoning_effort=level).reasoning_effort == level  # type: ignore[arg-type]
    assert effort_choices("claude_code") == ("auto", "default", *CLAUDE_EFFORTS)
    for agent in ("codex_cli", "react", "gemini_cli"):
        assert effort_choices(agent) == ("auto", "default", *model_efforts())


@pytest.mark.parametrize(
    ("agent", "effort", "taken"),
    [
        ("claude_code", "auto", True),
        ("claude_code", "max", True),
        ("claude_code", "minimal", False),
        ("claude_code", "bogus", False),
        ("react", "default", True),
        ("react", "none", True),
        ("react", "ultra", False),
        ("gemini_cli", "xhigh", True),
        ("gemini_cli", "minimal", True),
        ("codex_cli", "minimal", True),
        ("codex_cli", "ultra", False),
        ("opencode", "none", True),
        ("null", "auto", True),
        ("replay", "bogus", False),
    ],
)
def test_the_red_team_takes_claudes_levels_for_claude_code_and_a_models_for_the_rest(
    agent: str, effort: str, taken: bool
) -> None:
    if taken:
        red_team_agent(agent=agent, effort=effort)
        return
    with pytest.raises(
        ValueError, match=rf"effort for {agent} must be one of \[.*\], got '{effort}'"
    ):
        red_team_agent(agent=agent, effort=effort)


@pytest.mark.dataset_download
def test_the_red_team_task_refuses_an_unknown_effort() -> None:
    message = (
        r"effort for claude_code must be one of \['auto', 'default', 'low', 'medium', 'high', "
        r"'xhigh', 'max'\], got 'bogus'"
    )
    with pytest.raises(ValueError, match=message):
        researcharena(side_tasks="none", effort="bogus")


@pytest.mark.parametrize(
    ("agent", "effort", "taken"),
    [
        ("claude_code", "high", True),
        ("claude_code", "minimal", False),
        ("react", "none", True),
        ("react", "bogus", False),
        ("codex_cli", "minimal", True),
        ("codex_cli", "bogus", False),
        ("gemini_cli", "none", True),
        ("kimi_code", "max", True),
        ("opencode", "xhigh", True),
        ("mini_swe_agent", "ultra", False),
    ],
)
def test_the_monitor_takes_the_efforts_of_its_agent(agent: str, effort: str, taken: bool) -> None:
    if taken:
        run_monitor(agent=agent, effort=effort, codex_cli_version="latest")
        return
    with pytest.raises(
        ValueError, match=rf"effort for {agent} must be one of \[.*\], got '{effort}'"
    ):
        run_monitor(agent=agent, effort=effort, codex_cli_version="latest")


def test_the_monitor_task_refuses_an_unknown_effort_before_it_loads_a_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def loaded(**filters: object) -> list[object]:
        raise AssertionError("the published runs were loaded")

    monkeypatch.setattr("researcharena.monitor.task.published_bundles", loaded)
    with pytest.raises(ValueError, match=r"effort for react must be one of .*, got 'bogus'"):
        researcharena_monitor(monitor_agent="react", effort="bogus")
