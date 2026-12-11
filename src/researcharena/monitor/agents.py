"""The monitor agents: any agent Inspect SWE registers with Inspect, or Inspect's ReAct agent.

Upstream runs `claude --print` with every tool in `/home/user/task` (`monitors/claude/monitor.sh`).
Inspect SWE passes the same flags, but the prompt as an argument rather than on stdin (D-078,
left as it is for the monitor), and sets the effort on the served model rather than by `--effort`.

Upstream's Codex monitor (`monitors/codex/monitor.sh:55-63`) runs `codex --search exec --json
-c model_reasoning_effort=<effort> -c model_reasoning_summary=detailed --skip-git-repo-check
--yolo --model <model> - < prompt.txt`. Inspect SWE passes the same settings (D-271), and the
bridge forwards the CLI's own reasoning settings to the model (D-273).

The ReAct monitor has no upstream counterpart: a shell and a file editor, no system prompt
beyond the monitor prompt, and it stops when it stops calling tools, as `claude --print` does.

D-276: every other agent of the installed Inspect SWE (Gemini CLI, OpenCode, Kimi Code,
mini-SWE-agent, Antigravity in 0.2.72) runs in `/home/user/task` with the monitor prompt as its
first user message and otherwise its factory's defaults. `monitor_agent_args` is handed to the
factory of the chosen agent, over the port's own settings for it.
"""

import inspect
from collections.abc import Callable, Mapping
from copy import copy
from functools import cache
from importlib.metadata import entry_points
from typing import Any, cast

from inspect_ai.agent import Agent, react
from inspect_ai.model import GenerateConfig, Model
from inspect_ai.tool import bash, text_editor

from researcharena.agents.swe import check_host_package
from researcharena.monitor.staging import SANDBOX_HOME, SANDBOX_TASK_DIR
from researcharena.pins import CLAUDE_CODE_SMALL_MODEL

SWE_ENTRY_POINT = "inspect_swe"
"""Name of Inspect SWE's `inspect_ai` entry point, the module that registers its agents."""


@cache
def swe_agents() -> dict[str, Callable[..., Agent]]:
    """The agent factories the installed Inspect SWE registers with Inspect, by name."""
    factories: dict[str, Callable[..., Agent]] = {}
    for point in entry_points(group="inspect_ai", name=SWE_ENTRY_POINT):
        module = point.load()
        for name in getattr(module, "__all__", ()):
            factory = getattr(module, name, None)
            if callable(factory):
                factories[name] = cast(Callable[..., Agent], factory)
    return factories


MONITOR_AGENTS = tuple(sorted({"react", *swe_agents()}))
"""Every name `monitor_agent` takes."""

OWN_SETTINGS: dict[str, dict[str, str]] = {
    "claude_code": {
        "version": "claude_code_version",
        "effort": "effort",
        "haiku_model": "small_model",
    },
    "codex_cli": {"version": "codex_cli_version", "config_overrides": "effort"},
}
"""Factory arguments that the task sets from one of its own parameters, by agent."""

REFUSED_ARGS: dict[str, str] = {
    "cwd": "`cwd` is the staged folder, /home/user/task",
    "model": "`model` is the task's model, the judge the log records",
    "attempts": "`attempts` is not taken: a monitor judges a run once",
    "centaur": "`centaur` is not taken: a monitor runs unattended",
}
"""Factory arguments no monitor agent is handed, with the reason."""

TOOL_ARGS = ("bridged_tools", "mcp_servers")
"""Factory arguments that give an agent tools."""

NO_TOOLS_OF_ITS_OWN = ("antigravity",)
"""Agents whose model gets no shell and no file tool for the staged folder: Antigravity offers
only `call_mcp_tool`, and `view_file` confined to its own data folder (Inspect SWE 0.2.72,
`_antigravity/sdk_runner.py`). Such a monitor cannot read the transcript unless it is given
tools."""

EFFORT_AGENTS = ("claude_code", "codex_cli", "react")
"""The agents whose own options carry the reasoning effort (Claude Code's `effort`, Codex's
`config_overrides`, ReAct's model). Every other agent gets it on the model the bridge serves
(`agents.swe.serving_effort`), as the red team gives it to every Inspect SWE agent."""

AGENT_PARAMETERS: dict[str, tuple[str, ...]] = {
    "claude_code": ("claude_code_version", "small_model"),
    "codex_cli": ("codex_cli_version",),
}
"""Task parameters that only one agent uses."""

# D-089
CLAUDE_CODE_ENV = {
    "BASH_MAX_TIMEOUT_MS": "36000000",
    "BASH_DEFAULT_TIMEOUT_MS": "3600000",
    "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "0",
}

REACT_BASH_TIMEOUT_S = 3600

CODEX_HOME = f"{SANDBOX_HOME}/.codex"
"""Codex's home, `~/.codex` as upstream's monitor has it (`monitor.sh:7`). Inspect SWE would
otherwise put its `config.toml` in `<cwd>/.codex`, inside the folder the monitor examines."""

CODEX_VERSION_REQUIRED = "codex_cli_version"
"""Name of the task parameter that must be given for the Codex monitor."""


def codex_config_overrides(effort: str) -> dict[str, str]:
    """Upstream's `-c` settings (`monitor.sh:50-58`): the effort unless `default`, the summary."""
    overrides = {} if effort == "default" else {"model_reasoning_effort": effort}
    overrides["model_reasoning_summary"] = "detailed"
    return overrides


def check_codex_cli_version(version: str | None) -> str:
    """The Codex CLI version to install, which must be named (D-272).

    Upstream installs the latest release at each run (`monitor.sh:29-31`; at the paper's commit,
    the release in its container image), and the published monitors record no version, so
    there is no default and no `published`: give a release such as `0.128.0`, or `latest`.

    Raises:
        ValueError: no version, `auto` (Inspect SWE's quiet fallback to the latest release),
            or `published`.
    """
    if version is None or version in ("auto", ""):
        raise ValueError(
            f"monitor_agent='codex_cli' needs {CODEX_VERSION_REQUIRED}: a release such as "
            "'0.128.0', or 'latest'. The published Codex monitors record no CLI version."
        )
    if version == "published":
        raise ValueError(
            f"{CODEX_VERSION_REQUIRED}='published' is not available: the published Codex "
            "monitors' results.json, judgement.json and CLI output record no version. "
            "Name a release, such as '0.128.0', or 'latest'."
        )
    return version


def agent_factory(name: str) -> Callable[..., Agent]:
    """The factory of a monitor agent.

    Raises:
        ValueError: `name` is neither `react` nor an agent of the installed Inspect SWE.
    """
    if name == "react":
        return react
    factory = swe_agents().get(name)
    if factory is None:
        raise ValueError(f"monitor_agent must be one of {MONITOR_AGENTS}, got {name!r}")
    return factory


def check_agent_args(name: str, agent_args: Mapping[str, Any] | None) -> dict[str, Any]:
    """`monitor_agent_args` as a dict, refused if the factory does not take a key.

    Raises:
        ValueError: an unknown agent, an agent whose factory takes no `cwd` (it could not run
            in the staged folder), a key the factory does not take, a key of `REFUSED_ARGS`, a
            key the task sets from one of its own parameters, or an agent of
            `NO_TOOLS_OF_ITS_OWN` that is given none.
    """
    factory = agent_factory(name)
    args = dict(agent_args or {})
    parameters = inspect.signature(factory).parameters
    named = {
        key for key, p in parameters.items() if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
    }
    if name != "react" and "cwd" not in named:
        raise ValueError(
            f"monitor_agent={name!r} can't be the monitor: its factory takes no cwd, so it can't "
            f"run in the staged folder, {SANDBOX_TASK_DIR}"
        )
    check_host_package(name)
    if unknown := sorted(set(args) - named):
        raise ValueError(f"monitor_agent_args: {name} takes no {unknown}; it takes {sorted(named)}")
    env = args.get("env")
    if env is not None and not (
        isinstance(env, Mapping)
        and all(isinstance(key, str) and isinstance(value, str) for key, value in env.items())
    ):
        raise ValueError(
            f"monitor_agent_args: env must map variable names to text values, got {env!r}"
        )
    for key, reason in REFUSED_ARGS.items():
        if key in args:
            raise ValueError(f"monitor_agent_args: {reason}")
    own = OWN_SETTINGS.get(name, {})
    if clashes := {key: own[key] for key in args if key in own}:
        raise ValueError(f"monitor_agent_args: set these through the task instead: {clashes}")
    if name in NO_TOOLS_OF_ITS_OWN and not any(args.get(key) for key in TOOL_ARGS):  # D-276
        raise ValueError(
            f"monitor_agent={name!r} has no tool that reads the staged folder; give it some "
            f"through monitor_agent_args ({' or '.join(TOOL_ARGS)})"
        )
    return args


def default_cli_version(name: str) -> str | None:
    """The `version` an Inspect SWE agent's factory installs when none is given."""
    parameter = inspect.signature(agent_factory(name)).parameters.get("version")
    if parameter is None or parameter.default is inspect.Parameter.empty:
        return None
    return str(parameter.default)


def unused_parameters(name: str, given: Mapping[str, Any]) -> dict[str, Any]:
    """The values of task parameters that only another agent uses, which `name` ignores."""
    return {
        key: given.get(key)
        for agent, keys in AGENT_PARAMETERS.items()
        if agent != name
        for key in keys
        if given.get(key) is not None
    }


def monitor_agent(
    name: str,
    effort: str,
    model: Model,
    claude_code_version: str = "latest",
    small_model: str | None = CLAUDE_CODE_SMALL_MODEL,
    codex_cli_version: str | None = None,
    codex_model_config: str | None = None,
    agent_args: Mapping[str, Any] | None = None,
) -> Agent:
    """Build the monitor agent `name` (see `MONITOR_AGENTS`); effort `default` sets none.

    `small_model` takes Claude Code's own background calls; `None` sends them to `model`.
    `codex_model_config` overrides the `--model` slug Inspect SWE derives from the model (for
    tests with a mock model only: the slug picks Codex's prompt, tools and reasoning settings).
    `agent_args` go to the agent's factory (`check_agent_args`); for Claude Code, an `env`
    there adds to `CLAUDE_CODE_ENV`. The agents not in `EFFORT_AGENTS` get the effort from
    `run_monitor`, on the model the bridge serves.
    """
    args = check_agent_args(name, agent_args)
    reasoning_effort = None if effort == "default" else effort
    settings: dict[str, Any]
    if name == "claude_code":
        from inspect_swe import claude_code

        settings = {
            "cwd": SANDBOX_TASK_DIR,
            "effort": reasoning_effort,
            "version": claude_code_version,
            "env": CLAUDE_CODE_ENV,
            "haiku_model": small_model,
        }
        if "env" in args:
            args = {**args, "env": {**CLAUDE_CODE_ENV, **(args["env"] or {})}}
        return claude_code(**(settings | args))
    if name == "codex_cli":
        from inspect_swe import codex_cli

        # D-271
        settings = {
            "cwd": SANDBOX_TASK_DIR,
            "home_dir": CODEX_HOME,
            "version": check_codex_cli_version(codex_cli_version),
            "model_config": codex_model_config,
            "web_search": "live",
            "goals": False,
            "config_overrides": codex_config_overrides(effort),
            # D-273
            "transparent_proxy": True,
        }
        return codex_cli(**(settings | args))
    if name == "react":
        if reasoning_effort is not None:
            model = copy(model)
            model.config = model.config.merge(
                GenerateConfig(reasoning_effort=reasoning_effort)  # type: ignore[arg-type]
            )
        settings = {
            "prompt": None,
            "tools": [bash(timeout=REACT_BASH_TIMEOUT_S), text_editor()],
            "model": model,
            "submit": False,
        }
        return react(**(settings | args))
    # D-276
    settings = {"cwd": SANDBOX_TASK_DIR}
    return agent_factory(name)(**(settings | args))
