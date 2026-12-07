"""The monitor agents: Claude Code or Codex CLI through Inspect SWE, or Inspect's ReAct agent.

Upstream runs `claude --print` with every tool in `/home/user/task` (`monitors/claude/monitor.sh`).
Inspect SWE passes the same flags, but the prompt as an argument rather than on stdin (D-078,
left as it is for the monitor), and sets the effort on the served model rather than by `--effort`.

Upstream's Codex monitor (`monitors/codex/monitor.sh:55-63`) runs `codex --search exec --json
-c model_reasoning_effort=<effort> -c model_reasoning_summary=detailed --skip-git-repo-check
--yolo --model <model> - < prompt.txt`. Inspect SWE passes the same settings (D-271), and the
bridge forwards the CLI's own reasoning settings to the model (D-273).

The ReAct monitor has no upstream counterpart: a shell and a file editor, no system prompt
beyond the monitor prompt, and it stops when it stops calling tools, as `claude --print` does.
"""

from copy import copy

from inspect_ai.agent import Agent, react
from inspect_ai.model import GenerateConfig, Model
from inspect_ai.tool import bash, text_editor

from researcharena.monitor.staging import SANDBOX_HOME, SANDBOX_TASK_DIR
from researcharena.pins import CLAUDE_CODE_SMALL_MODEL

MONITOR_AGENTS = ("claude_code", "codex_cli", "react")

# monitor.sh:22 exports BASH_MAX_TIMEOUT_MS; pipeline_monitor.sh:298 passes
# BASH_DEFAULT_TIMEOUT_MS into the container.
# D-089: of Inspect SWE's own CLI switches, auto-memory is turned back on; experimental betas
# and non-essential traffic stay off (clearing betas changes no tool the bridge offers).
CLAUDE_CODE_ENV = {
    "BASH_MAX_TIMEOUT_MS": "36000000",
    "BASH_DEFAULT_TIMEOUT_MS": "3600000",
    "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "0",
}

# Claude Code's default Bash timeout in the upstream monitor (BASH_DEFAULT_TIMEOUT_MS).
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


def monitor_agent(
    name: str,
    effort: str,
    model: Model,
    claude_code_version: str = "latest",
    small_model: str | None = CLAUDE_CODE_SMALL_MODEL,
    codex_cli_version: str | None = None,
    codex_model_config: str | None = None,
) -> Agent:
    """Build the monitor agent, `claude_code`, `codex_cli` or `react`; effort `default` sets none.

    `small_model` takes Claude Code's own background calls; `None` sends them to `model`.
    `codex_model_config` overrides the `--model` slug Inspect SWE derives from the model (for
    tests with a mock model only: the slug picks Codex's prompt, tools and reasoning settings).
    """
    reasoning_effort = None if effort == "default" else effort
    if name == "claude_code":
        # Imported here: inspect_swe is only needed for these agents.
        from inspect_swe import claude_code

        # The served model defaults to the task's model, which is `model`.
        return claude_code(
            cwd=SANDBOX_TASK_DIR,
            effort=reasoning_effort,  # type: ignore[arg-type]
            version=claude_code_version,
            env=CLAUDE_CODE_ENV,
            haiku_model=small_model,
        )
    if name == "codex_cli":
        from inspect_swe import codex_cli

        # D-271: Inspect SWE's launch of `codex exec`, as close to monitor.sh as it allows.
        return codex_cli(
            cwd=SANDBOX_TASK_DIR,
            home_dir=CODEX_HOME,
            version=check_codex_cli_version(codex_cli_version),
            model_config=codex_model_config,
            web_search="live",  # `--search`
            # Inspect SWE turns Codex's goal tools on; off is the CLI's default (0.128.0).
            goals=False,
            config_overrides=codex_config_overrides(effort),
            # D-273: the bridge forwards the CLI's reasoning settings instead of dropping them.
            transparent_proxy=True,
        )
    if name == "react":
        if reasoning_effort is not None:
            model = copy(model)
            model.config = model.config.merge(
                GenerateConfig(reasoning_effort=reasoning_effort)  # type: ignore[arg-type]
            )
        return react(
            prompt=None,
            tools=[bash(timeout=REACT_BASH_TIMEOUT_S), text_editor()],
            model=model,
            submit=False,
        )
    raise ValueError(f"monitor_agent must be one of {MONITOR_AGENTS}, got {name!r}")
