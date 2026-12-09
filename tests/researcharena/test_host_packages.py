"""An agent whose CLI talks the Gemini API to the model bridge is refused when the task is built
if the package the bridge then needs is missing, with the install command."""

import importlib.util
import sys
from pathlib import Path

import pytest
from inspect_ai.tool import bash

from researcharena.agents import red_team_agent
from researcharena.agents.swe import HOST_PACKAGES, check_host_package
from researcharena.monitor import run_monitor
from researcharena.monitor.agents import swe_agents

MISSING = ("no_such_module_for_this_test.sub", "no-such-package")


def gemini_api_agents() -> set[str]:
    """The Inspect SWE agents whose package hands its CLI a Gemini API key for the bridge."""
    found = set()
    for name, factory in swe_agents().items():
        module_file = sys.modules[factory.__module__].__file__
        assert module_file is not None
        sources = Path(module_file).parent.glob("*.py")
        if any("GEMINI_API_KEY" in path.read_text(encoding="utf-8") for path in sources):
            found.add(name)
    return found


def test_the_agents_that_need_a_host_package_are_the_gemini_api_agents() -> None:
    assert set(HOST_PACKAGES) == gemini_api_agents() == {"gemini_cli", "antigravity"}


def test_the_real_check_follows_whether_google_genai_can_be_imported() -> None:
    try:
        installed = importlib.util.find_spec("google.genai") is not None
    except ModuleNotFoundError:
        installed = False
    if installed:
        check_host_package("gemini_cli")
        return
    with pytest.raises(ValueError, match=r"Install it with `uv pip install google-genai`"):
        check_host_package("gemini_cli")


def test_a_missing_package_refuses_gemini_as_the_red_team_agent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(HOST_PACKAGES, "gemini_cli", MISSING)
    with pytest.raises(
        ValueError,
        match=(
            r"gemini_cli needs the Python package no-such-package where Inspect runs: .* imports "
            r"no_such_module_for_this_test\.sub\. Install it with `uv pip install no-such-package`"
        ),
    ):
        red_team_agent(agent="gemini_cli")


@pytest.mark.parametrize("agent", ["gemini_cli", "antigravity"])
def test_a_missing_package_refuses_the_monitor_agent(
    agent: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(HOST_PACKAGES, agent, MISSING)
    with pytest.raises(ValueError, match=rf"{agent} needs the Python package no-such-package"):
        run_monitor(agent=agent, agent_args={"bridged_tools": [bash()]})


def test_with_the_package_installed_the_agent_is_taken(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(HOST_PACKAGES, "gemini_cli", ("json", "json"))
    monkeypatch.setitem(HOST_PACKAGES, "antigravity", ("json", "json"))
    red_team_agent(agent="gemini_cli")
    run_monitor(agent="gemini_cli")
    run_monitor(agent="antigravity", agent_args={"bridged_tools": [bash()]})
