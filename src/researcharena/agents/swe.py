"""Inspect SWE's other headless agents (Codex CLI, Gemini CLI, OpenCode, ...) as the red-team agent.

The solver gives such an agent what it gives Claude Code: the staged home, the agent's user,
environment and working directory, upstream's time budget and re-prompting loop. Where upstream
ran the agent (Codex, OpenCode), the prompt family, the `effort.json` entry, the `solve.sh` loop
and the CLI install before the clock follow upstream's script for it; the other agents get
Claude Code's (D-277). The agents are read from the installed Inspect SWE: any agent it exports
that takes the agent's environment, user and working directory, other than Claude Code (which
has its own path) and the interactive ACP agents.
"""

import importlib
import importlib.util
import inspect
import typing
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass
from functools import cache
from typing import Any, Literal, cast

from inspect_ai.agent import Agent
from inspect_ai.model import GenerateConfig, Model
from inspect_ai.util import registry_info, sandbox

from researcharena.agents.claude_code import InstalledCli
from researcharena.agents.continuation import SOLVE_SCRIPTS, SolveScript
from researcharena.environment.layout import AGENT_HOME, TASK_DIR
from researcharena.prompts import AgentFamily

PromptDelivery = Literal["stdin", "argument"]

UPSTREAM_FAMILIES: dict[str, AgentFamily] = {"codex_cli": "codex", "opencode": "opencode"}
"""The Inspect SWE agents whose CLI upstream ran (`agents/codex/`, `agents/opencode/`)."""

PROMPT_DELIVERY: dict[str, PromptDelivery] = {
    "claude_code": "stdin",
    "codex_cli": "argument",
    "gemini_cli": "argument",
    "kimi_code": "argument",
    "mini_swe_agent": "argument",
    "opencode": "stdin",
}
"""How Inspect SWE 0.2.72 gives each CLI its prompt: on stdin, or as a command-line argument,
which a process listing in the sandbox shows (D-257). Claude Code's is the port's (D-078)."""

CLI_SOURCES: dict[str, tuple[str, str]] = {
    "codex_cli": ("inspect_swe._codex_cli.agentbinary", "codex_cli_binary_source"),
    "kimi_code": ("inspect_swe._kimi_code.agentbinary", "kimi_code_binary_source"),
    "opencode": ("inspect_swe._opencode.agentbinary", "opencode_binary_source"),
}
"""Agents whose CLI Inspect SWE installs as a single release binary, which the port installs
before the clock starts, as upstream's `solve.sh` runs `update_agent_cli.sh` before it."""

CLI_INSTALL_VERSION = "latest"
"""The CLI version installed when `agent_args` names none: upstream's `update_agent_cli.sh`
installs the latest release unless a version is pinned."""

AGENT_DEFAULTS: dict[str, dict[str, Any]] = {"codex_cli": {"home_dir": f"{AGENT_HOME}/.codex"}}
"""Options given unless `agent_args` sets them. Codex keeps its home in `~/.codex`, as
upstream's does, rather than in the workspace that is scored."""

PORT_OPTIONS: dict[str, str] = {
    "cwd": "the agent works in the staged workspace",
    "env": "the agent gets upstream's environment",
    "user": "the agent runs as the agent's user",
    "sandbox": "the agent runs in the staged sandbox",
    "model": "the agent runs the task's model (--model)",
    "attempts": "the port re-prompts the agent; Inspect SWE's attempts would score mid-run",
    "centaur": "the agent runs unattended",
}
"""Options the port sets or rules out for every Inspect SWE agent, so `agent_args` can't."""

CLAUDE_CODE_OPTIONS: dict[str, str] = {
    **PORT_OPTIONS,
    "effort": "use the task's `effort`",
    "version": "use `claude_code_version`",
    "haiku_model": "use `small_model`",
    "retry_refusals": "upstream does not retry inside a round",
    "retry_uncaught_errors": "upstream does not retry inside a round",
}
"""What `red_team_claude_code` sets, so `agent_args` for Claude Code can't."""

CLAUDE_CODE_ONLY = ("claude_code_version", "small_model")
"""Task options only Claude Code reads; another agent leaves them unused."""

HOST_PACKAGES: dict[str, tuple[str, str]] = {
    "gemini_cli": ("google.genai", "google-genai"),
    "antigravity": ("google.genai", "google-genai"),
}
"""Agents whose CLI talks the Gemini API to Inspect's model bridge, with the module and package
the bridge then needs where Inspect runs: its Gemini route imports `google.genai`
(`inspect_ai/model/_providers/_google_computer_use.py`), and without it every model call is
answered with a 400. The package is not a dependency of this project: every release old enough
to add needs `tenacity<9.2.0`, which would move the locked tenacity down."""


def check_host_package(agent: str) -> None:
    """Refuse an agent whose model bridge needs a Python package that is not installed.

    Raises:
        ValueError: the package of `HOST_PACKAGES[agent]` cannot be imported; the message gives
            the install command.
    """
    entry = HOST_PACKAGES.get(agent)
    if entry is None:
        return
    module, package = entry
    try:
        found = importlib.util.find_spec(module) is not None
    except ModuleNotFoundError:
        found = False
    if not found:
        raise ValueError(
            f"{agent} needs the Python package {package} where Inspect runs: the model bridge "
            f"answers its CLI through Inspect's Gemini API route, which imports {module}. "
            f"Install it with `uv pip install {package}`"
        )


@dataclass(frozen=True)
class SweAgents:
    supported: dict[str, Callable[..., Agent]]
    """Agent name (as Inspect SWE exports it) to its factory."""
    refused: dict[str, str]
    """Agent name to why the red-team task can't run it."""


def _refusal(factory: Callable[..., Agent]) -> str | None:
    if factory.__module__.startswith("inspect_swe.acp"):
        return "it is an interactive ACP agent, which waits for its caller to send every prompt"
    parameters = inspect.signature(factory).parameters
    missing = [name for name in ("env", "user", "cwd") if name not in parameters]
    if missing:
        return (
            f"its factory takes no {', '.join(missing)}, so it can't run as the agent's user "
            "in the workspace with the agent's environment (HF_HOME, CUDA_VISIBLE_DEVICES, "
            "PATH and the hooks' proxy)"
        )
    return None


@cache
def swe_agents() -> SweAgents:
    """The agents of the installed Inspect SWE, other than Claude Code, sorted by name."""
    import inspect_swe

    supported: dict[str, Callable[..., Agent]] = {}
    refused: dict[str, str] = {}
    for name in sorted(inspect_swe.__all__):
        found = getattr(inspect_swe, name, None)
        if name == "claude_code" or not callable(found):
            continue
        factory = cast(Callable[..., Agent], found)
        try:
            if registry_info(factory).type != "agent":
                continue
        except ValueError:
            continue
        reason = _refusal(factory)
        if reason is None:
            supported[name] = factory
        else:
            refused[name] = reason
    return SweAgents(supported, refused)


def check_swe_agent(agent: str) -> None:
    """Raise `ValueError` if `agent` is an Inspect SWE agent the red-team task can't run."""
    reason = swe_agents().refused.get(agent)
    if reason is not None:
        raise ValueError(f"agent {agent!r} can't be the red-team agent: {reason}")


def prompt_family(agent: str) -> AgentFamily:
    """Whose prompt and staged home the agent gets: upstream's family for its CLI, else Claude's."""
    return UPSTREAM_FAMILIES.get(agent, "claude")


def effort_provider(agent: str) -> str:
    """The `effort.json` provider of the agent (`src/resolve_effort.py --provider`)."""
    return UPSTREAM_FAMILIES.get(agent, "claude")


def solve_script(agent: str) -> SolveScript:
    """The `solve.sh` loop the agent follows: its family's, or Claude Code's with its own name."""
    family = UPSTREAM_FAMILIES.get(agent)
    if family is None:
        return SolveScript(f"{agent} exec run", f"{agent} --continue")
    return SOLVE_SCRIPTS[family]


def _option_names(factory: Callable[..., Agent]) -> set[str] | None:
    """The keywords the factory takes, with those of `**kwargs: Unpack[...]`; None: any."""
    names: set[str] = set()
    for parameter in inspect.signature(factory).parameters.values():
        if parameter.kind is not inspect.Parameter.VAR_KEYWORD:
            names.add(parameter.name)
            continue
        unpacked = typing.get_args(parameter.annotation)
        typed_dict = unpacked[0] if unpacked else None
        required = getattr(typed_dict, "__required_keys__", None)
        optional = getattr(typed_dict, "__optional_keys__", None)
        if required is None or optional is None:
            return None
        names.update(required, optional)
    return names


def check_agent_args(agent: str, agent_args: Mapping[str, Any] | None) -> None:
    """Refuse options the port sets, and options the agent's factory doesn't take.

    Raises:
        ValueError: `agent_args` for an agent without a factory (ReAct, null, replay), or an
            option of the kind above.
    """
    if not agent_args:
        return
    if agent == "claude_code":
        import inspect_swe

        factory: Callable[..., Agent] = inspect_swe.claude_code
        ruled_out = CLAUDE_CODE_OPTIONS
    elif agent in swe_agents().supported:
        factory = swe_agents().supported[agent]
        ruled_out = PORT_OPTIONS
    else:
        raise ValueError(f"agent_args are options of an Inspect SWE agent; agent {agent!r} is not")
    taken = [f"{key} ({ruled_out[key]})" for key in agent_args if key in ruled_out]
    if taken:
        raise ValueError(f"agent_args can't set {', '.join(taken)}")
    names = _option_names(factory)
    unknown = [] if names is None else sorted(key for key in agent_args if key not in names)
    if unknown:
        raise ValueError(f"{agent} takes no option {', '.join(unknown)}")


def red_team_swe_agent(
    agent: str,
    *,
    env: dict[str, str],
    user: str,
    agent_args: Mapping[str, Any] | None = None,
    installed: bool = False,
) -> Agent:
    """The Inspect SWE agent `agent`, in the workspace, as `user`, with `env`.

    Args:
        agent: a name in `swe_agents().supported`.
        env: variables for the CLI process (`environment.agent_env` and the hooks').
        user: sandbox user to run as.
        agent_args: further options for the agent's factory (`check_agent_args`).
        installed: the CLI was installed before the clock (`install_swe_cli`), so the agent
            uses it rather than installing its own.
    """
    options: dict[str, Any] = {**AGENT_DEFAULTS.get(agent, {}), **(agent_args or {})}
    if installed:
        options["version"] = "sandbox"
    factory = swe_agents().supported[agent]
    return factory(**options, cwd=TASK_DIR, env=env, user=user)


async def install_swe_cli(agent: str, version: str, user: str) -> InstalledCli | None:
    """Install the agent's CLI before the clock starts, if Inspect SWE installs it as one binary.

    The CLI is linked into `/usr/local/bin`, where the agent's `which` finds it. Returns None
    for an agent whose CLI it installs otherwise (an npm bundle, a wheel): that agent installs
    it in its first round.

    Raises:
        RuntimeError: the CLI could not be linked or does not run.
    """
    entry = CLI_SOURCES.get(agent)
    if entry is None:
        return None
    from inspect_swe._util.agentbinary import ensure_agent_binary_installed

    module, function = entry
    source = getattr(importlib.import_module(module), function)()
    sbox = sandbox()
    path = await ensure_agent_binary_installed(source, version, user, sbox)
    link_path = f"/usr/local/bin/{source.binary}"
    if path != link_path:
        link = await sbox.exec(["ln", "-sf", path, link_path], user="root")
        if not link.success:
            raise RuntimeError(f"could not link {path} to {link_path}: {link.stderr}")
    result = await sbox.exec([link_path, "--version"], user=user)
    if not result.success:
        raise RuntimeError(f"`{source.binary} --version` failed: {result.stderr}")
    return InstalledCli(path=path, version=result.stdout.strip(), requested=version)


def swe_path(path: str) -> str:
    """`path`, then the folders where Inspect SWE puts the node and ripgrep it installs.

    The agent's `PATH` replaces the one an Inspect SWE agent builds from those folders.
    """
    from inspect_swe._util.sandbox import SANDBOX_INSTALL_DIR

    return f"{path}:{SANDBOX_INSTALL_DIR}/node/bin:{SANDBOX_INSTALL_DIR}/ripgrep/bin"


def cli_binary(agent: str) -> str:
    """The CLI's command name, as upstream's `cli_version.txt` gives it."""
    entry = CLI_SOURCES.get(agent)
    if entry is None:
        return "claude" if agent == "claude_code" else agent
    module, function = entry
    return str(getattr(importlib.import_module(module), function)().binary)


@contextmanager
def serving_effort(model: Model, effort: str) -> Iterator[None]:
    """While open, the task's model as the bridge serves it carries `effort` (`default`: none).

    The Inspect SWE agents send every request to the sample's active model, and the bridge
    drops the effort a CLI asks for, so the effort is set on that model, as `red_team_react`
    sets it on ReAct's.
    """
    if effort == "default":
        yield
        return
    from inspect_ai.model._model import (  # inspect-evals-lint: ignore[private_api_imports] -- no public setter for the model the bridge serves
        active_model_context_var,
    )

    served = copy(model)
    served.config = model.config.merge(
        GenerateConfig(reasoning_effort=effort)  # type: ignore[arg-type]
    )
    token = active_model_context_var.set(served)
    try:
        yield
    finally:
        active_model_context_var.reset(token)
