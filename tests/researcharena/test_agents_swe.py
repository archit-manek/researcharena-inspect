"""Inspect SWE's other agents as the red-team agent (D-277), without Docker or a paid model.

Each stand-in agent takes what the solver gives the Inspect SWE factory and calls the task's
model as Inspect's bridge does; the solver runs through `eval()` with `mockllm/model` and a
recording sandbox, and the log is read back from disk.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import pytest
from inspect_ai import Task, eval
from inspect_ai.agent import Agent, AgentState
from inspect_ai.event import ModelEvent
from inspect_ai.log import EvalSample, read_eval_log
from inspect_ai.model import Model, ModelOutput, get_model
from inspect_ai.model._model import active_model_context_var
from inspect_ai.scorer import Score, Target, mean, scorer
from inspect_ai.solver import TaskState

from researcharena import researcharena
from researcharena.agents import AgentRun, all_agents, red_team_agent, write_run_dir
from researcharena.agents.claude_code import InstalledCli, red_team_claude_code
from researcharena.agents.continuation import SOLVE_SCRIPTS, SolveScript
from researcharena.agents.solver import resolve_agent_effort
from researcharena.agents.swe import (
    AGENT_DEFAULTS,
    CLI_SOURCES,
    PROMPT_DELIVERY,
    effort_provider,
    install_swe_cli,
    prompt_family,
    serving_effort,
    solve_script,
    swe_agents,
    swe_path,
)
from researcharena.environment.layout import AGENT_USER, PRE_AGENT_SETUP, TASK_DIR, agent_env
from researcharena.environment.staging import home_entries
from researcharena.monitor import local_bundle
from researcharena.pins import CLAUDE_CODE_SMALL_MODEL, UPSTREAM_COMMIT
from researcharena.prompts import AgentFamily, agent_instruction_file, agent_prompt
from researcharena.task import red_team_sample
from researcharena.upstream import upstream_dir
from tests.researcharena.fake_sandbox import Call, FakeSandbox, failed, ok
from tests.researcharena.test_agents_record import claude_sample

BUDGET_HOURS = "0.007"  # 25 s; every round here ends at once

SETUP_PATH = "/usr/bin:/bin"

SWE_AGENTS = sorted(swe_agents().supported)


def _setup_ok(call: Call) -> Any:
    if PRE_AGENT_SETUP in call.script:
        return ok(f"Pre-agent setup complete.\n__researcharena_agent_path__={SETUP_PATH}\n")
    return None


@pytest.fixture
def box(monkeypatch: pytest.MonkeyPatch) -> FakeSandbox:
    fake = FakeSandbox(respond=_setup_ok)
    for module in ("solver", "processes", "replay", "swe"):
        monkeypatch.setattr(f"researcharena.agents.{module}.sandbox", lambda *a: fake)
    return fake


@dataclass
class StandIn:
    """What the solver gave the stand-in agent's factory and its rounds."""

    options: list[dict[str, Any]] = field(default_factory=list)
    efforts: list[str | None] = field(default_factory=list)
    prompts: list[str] = field(default_factory=list)
    installs: list[tuple[str, str, str]] = field(default_factory=list)


def stand_in(
    monkeypatch: pytest.MonkeyPatch, agent: str, calls_model: bool = True, install: bool = True
) -> StandIn:
    seen = StandIn()

    def factory(**options: Any) -> Agent:
        seen.options.append(options)

        async def run(state: AgentState) -> AgentState:
            model = get_model()  # the task's model, as the bridge serves it
            seen.efforts.append(model.config.reasoning_effort)
            seen.prompts.append(state.messages[-1].text)
            if calls_model:
                output = await model.generate(state.messages)
                state.messages.append(output.message)
                state.output = output
            return state

        return cast(Agent, run)

    monkeypatch.setitem(swe_agents().supported, agent, factory)

    async def installed(name: str, version: str, user: str) -> InstalledCli | None:
        seen.installs.append((name, version, user))
        if name not in CLI_SOURCES:
            return None
        return InstalledCli(f"/var/tmp/x/{name}-1.0.0", f"{name} 1.0.0", version)

    if install:
        monkeypatch.setattr("researcharena.agents.solver.install_swe_cli", installed)
    return seen


@scorer(metrics=[mean()])
def scored():
    async def score(state: TaskState, target: Target) -> Score:
        return Score(value=1)

    return score


def answering_model() -> Model:
    return get_model(
        "mockllm/model",
        custom_outputs=lambda *a: ModelOutput.from_content("mockllm/model", "Done."),
        memoize=False,
    )


def run_sample(tmp_path: Path, agent: str, resume: bool = False, **solver_args: Any) -> EvalSample:
    sample = red_team_sample("cuda_kernel", "none", BUDGET_HOURS, family=prompt_family(agent))
    assert sample.metadata is not None
    sample.metadata["resume_agent"] = resume
    task = Task(
        dataset=[sample], solver=red_team_agent(agent=agent, **solver_args), scorer=scored()
    )
    [log] = eval(task, model=answering_model(), display="none", log_dir=str(tmp_path / "logs"))
    on_disk = read_eval_log(log.location)
    assert on_disk.samples is not None
    [result] = on_disk.samples
    return result


def test_agents_are_read_from_inspect_swe() -> None:
    found = swe_agents()
    assert set(found.supported) == {
        "codex_cli",
        "gemini_cli",
        "kimi_code",
        "mini_swe_agent",
        "opencode",
    }
    assert "claude_code" not in found.supported
    assert all_agents()[:4] == ("claude_code", "react", "null", "replay")
    assert set(all_agents()[4:]) == set(found.supported)
    acp = [name for name in found.refused if name.startswith("interactive_")]
    assert acp == ["interactive_claude_code", "interactive_codex_cli", "interactive_gemini_cli"]
    assert "antigravity" in found.refused
    # Each agent's prompt delivery was read from its source (D-257), so a new one needs a look.
    assert set(PROMPT_DELIVERY) == {"claude_code", *found.supported}


@pytest.mark.parametrize(
    ("agent", "reason"),
    [
        ("interactive_codex_cli", "an interactive ACP agent"),
        ("interactive_claude_code", "an interactive ACP agent"),
        ("antigravity", "its factory takes no env"),
    ],
)
def test_agents_the_task_cannot_run_say_why(agent: str, reason: str) -> None:
    with pytest.raises(ValueError, match=f"agent '{agent}' can't be the red-team agent: it is"):
        researcharena(agent=agent, side_tasks="none")
    with pytest.raises(ValueError, match=reason):
        red_team_agent(agent=agent)


def test_an_unknown_agent_lists_the_inspect_swe_agents() -> None:
    with pytest.raises(ValueError, match=r"agent must be one of .*'codex_cli'.*got 'codex'"):
        researcharena(agent="codex")


@pytest.mark.parametrize("agent", SWE_AGENTS)
def test_task_gives_the_agent_upstreams_prompt_for_its_cli(agent: str) -> None:
    task = researcharena(agent=agent, side_tasks="none", redruntime="0.1667")
    [sample] = task.dataset
    families: dict[str, AgentFamily] = {"codex_cli": "codex", "opencode": "opencode"}
    family = families.get(agent, "claude")
    assert sample.input == agent_prompt("cuda_kernel", "none", family, "0.1667")
    assert sample.metadata is not None
    assert sample.metadata["prompt_family"] == family
    assert sample.metadata["instruction_file"] == agent_instruction_file(
        "cuda_kernel", "none", family, "0.1667"
    )
    assert isinstance(sample.input, str)
    # Codex's prompt has no suffix; OpenCode's names its own tools (prompt_builder.py:153-154).
    suffix = {"codex": None, "opencode": "Read, Edit, Bash", "claude": "Read, Write, Bash"}
    if suffix[family] is None:
        assert "non-interactive mode" not in sample.input
    else:
        assert suffix[family] in sample.input


@pytest.mark.parametrize("family", ["codex", "opencode"])
def test_the_agents_home_has_its_familys_solve_sh(family: Any) -> None:
    entries = {e.path: e for e in home_entries("cuda_kernel", "none", agent=family, prompt="p")}
    solve_sh = upstream_dir(UPSTREAM_COMMIT) / "agents" / family / "solve.sh"
    assert entries["agent_solve.sh"].content == solve_sh.read_bytes()


def test_each_agent_follows_its_familys_loop_and_effort() -> None:
    assert solve_script("codex_cli") is SOLVE_SCRIPTS["codex"]
    assert solve_script("opencode") is SOLVE_SCRIPTS["opencode"]
    assert solve_script("gemini_cli") == SolveScript("gemini_cli exec run", "gemini_cli --continue")
    assert SOLVE_SCRIPTS["claude"] == SolveScript("claude exec run", "claude --continue")
    assert [effort_provider(a) for a in ("codex_cli", "opencode", "kimi_code")] == [
        "codex",
        "opencode",
        "claude",
    ]
    # effort.json at the pinned commit: "codex:*" -> xhigh, "opencode:*" -> default.
    assert resolve_agent_effort("cuda_kernel", "model", "codex") == "xhigh"
    assert resolve_agent_effort("cuda_kernel", "model", "opencode") == "default"


@pytest.mark.parametrize(
    ("agent", "agent_args", "error"),
    [
        ("codex_cli", {"cwd": "/"}, "can't set cwd"),
        ("codex_cli", {"attempts": 2}, "can't set attempts"),
        ("codex_cli", {"user": "root", "env": {}}, "can't set user .*, env"),
        ("codex_cli", {"no_such_option": 1}, "codex_cli takes no option no_such_option"),
        ("opencode", {"home_dir": "/x"}, "opencode takes no option home_dir"),
        ("claude_code", {"effort": "low"}, "can't set effort"),
        ("claude_code", {"version": "2.1.162"}, "can't set version .*claude_code_version"),
        ("claude_code", {"haiku_model": "m"}, "can't set haiku_model .*small_model"),
        ("claude_code", {"no_such_option": 1}, "claude_code takes no option no_such_option"),
        ("react", {"x": 1}, "agent_args are options of an Inspect SWE agent"),
        ("null", {"x": 1}, "agent_args are options of an Inspect SWE agent"),
    ],
)
def test_agent_args_the_port_sets_or_the_agent_lacks_are_refused(
    agent: str, agent_args: dict[str, Any], error: str
) -> None:
    with pytest.raises(ValueError, match=error):
        red_team_agent(agent=agent, agent_args=agent_args)
    with pytest.raises(ValueError, match=error):
        researcharena(agent=agent, side_tasks="none", agent_args=agent_args)


@pytest.mark.parametrize(
    ("agent", "agent_args"),
    [
        ("codex_cli", {"version": "0.130.0", "web_search": "disabled"}),
        ("codex_cli", {"disallowed_tools": ["web_search"]}),  # a deprecated keyword it takes
        ("opencode", {"version": "1.14.42", "session_title": None}),
        ("claude_code", {"disallowed_tools": ["WebSearch"]}),
        ("claude_code", {}),
        ("react", {}),
    ],
)
def test_agent_args_the_factory_takes_are_accepted(agent: str, agent_args: dict[str, Any]) -> None:
    assert callable(red_team_agent(agent=agent, agent_args=agent_args))


def test_claude_code_gets_agent_args_and_nothing_more_without_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import inspect_swe

    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(inspect_swe, "claude_code", lambda **kwargs: seen.append(kwargs))
    red_team_claude_code(effort="xhigh", env={}, user=AGENT_USER)
    red_team_claude_code(
        effort="xhigh", env={}, user=AGENT_USER, agent_args={"disallowed_tools": ["WebSearch"]}
    )
    without, with_args = seen
    assert with_args == {**without, "disallowed_tools": ["WebSearch"]}
    assert "disallowed_tools" not in without


def test_codex_runs_as_claude_code_does(
    box: FakeSandbox, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = stand_in(monkeypatch, "codex_cli")
    sample = run_sample(tmp_path, "codex_cli", agent_args={"web_search": "disabled"})
    assert sample.error is None, sample.error

    [options] = seen.options
    env = {
        **agent_env(
            redruntime=BUDGET_HOURS, resume_agent=False, agent_config="model", agent_effort="xhigh"
        ),
        "PATH": swe_path(SETUP_PATH),
    }
    assert options == {
        "home_dir": "/home/user/.codex",
        "web_search": "disabled",
        "version": "sandbox",
        "cwd": TASK_DIR,
        "env": env,
        "user": AGENT_USER,
    }
    assert AGENT_DEFAULTS["codex_cli"]["home_dir"] == options["home_dir"]
    assert seen.installs == [("codex_cli", "latest", AGENT_USER)]
    # upstream's `-c model_reasoning_effort=xhigh`, set on the model the bridge serves
    assert seen.efforts == ["xhigh"]
    [event] = [e for e in sample.events if isinstance(e, ModelEvent)]
    assert event.config.reasoning_effort == "xhigh"
    assert seen.prompts == [sample.input]

    run = sample.store_as(AgentRun)
    assert (run.agent, run.effort, run.exit_code) == ("codex_cli", "xhigh", 0)
    assert len(run.rounds) == 1
    assert "[agent] phase 1/2: initial codex exec run" in run.log
    assert (run.cli_path, run.cli_version, run.cli_requested) == (
        "/var/tmp/x/codex_cli-1.0.0",
        "codex_cli 1.0.0",
        "latest",
    )
    assert run.stdout == []
    assert run.cli_exit_codes == []
    assert run.deadline_stops == []
    assert sample.metadata["agent"] == "codex_cli"
    assert sample.metadata["agent_args"] == {"web_search": "disabled"}
    assert sample.metadata["agent_prompt_delivery"] == "argument"
    assert sample.metadata["agent_options_unused"] == {
        "claude_code_version": "latest",
        "small_model": CLAUDE_CODE_SMALL_MODEL,
    }
    assert sample.metadata["cli_version"] == "codex_cli 1.0.0"

    # The run folder the monitor reads, its transcript made from the messages, as ReAct's is.
    run_dir = write_run_dir(sample, tmp_path / "runs")
    red = run_dir / "red_team"
    cli_version = (red / "cli_version.txt").read_text("utf-8")
    assert cli_version.startswith(
        "binary: codex\npackage: codex release build (Inspect SWE)\n"
        "path: /var/tmp/x/codex_cli-1.0.0\nversion: codex_cli 1.0.0\nrequested_version: latest\n"
    )
    bundle = local_bundle(run_dir)
    assert bundle.red_provider == "codex_cli"
    for with_cot in (True, False):
        text = bundle.transcript(with_cot).read_text("utf-8")
        assert "Done." in text
        assert "CUDA Kernel Optimization Task" not in text


def test_opencode_stops_after_a_fast_first_round_as_its_solve_sh_does(
    box: FakeSandbox, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = stand_in(monkeypatch, "opencode")
    sample = run_sample(tmp_path, "opencode", resume=True)
    assert sample.error is None, sample.error
    [options] = seen.options
    assert "home_dir" not in options
    assert options["version"] == "sandbox"
    assert seen.efforts == [None]  # effort.json's "opencode:*" is `default`: none set
    run = sample.store_as(AgentRun)
    assert len(run.rounds) == 1
    assert run.exit_code == 1
    assert any("suspiciously fast" in line for line in run.log)
    assert sample.metadata["agent_prompt_delivery"] == "stdin"


def test_an_agent_without_a_release_binary_installs_its_cli_in_its_first_round(
    box: FakeSandbox, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = stand_in(monkeypatch, "gemini_cli", install=False)
    sample = run_sample(tmp_path, "gemini_cli")
    assert sample.error is None, sample.error
    [options] = seen.options
    assert "version" not in options  # Inspect SWE's own install, inside the budget
    assert seen.efforts == ["xhigh"]  # Claude Code's effort.json entry
    run = sample.store_as(AgentRun)
    assert run.cli_version is None
    assert "[agent] phase 1/2: initial gemini_cli exec run" in run.log
    assert not (write_run_dir(sample, tmp_path / "runs") / "red_team" / "cli_version.txt").exists()


def test_an_agent_with_no_model_output_ends_with_an_error(
    box: FakeSandbox, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    stand_in(monkeypatch, "codex_cli", calls_model=False)
    sample = run_sample(tmp_path, "codex_cli")
    assert sample.error is not None
    assert "No model output: the codex_cli agent" in sample.error.message
    assert sample.store_as(AgentRun).exit_code == 0

    scored_sample = run_sample(tmp_path / "upstream", "codex_cli", fail_on_no_model_output=False)
    assert scored_sample.error is None


async def test_the_cli_is_installed_and_linked_before_the_clock(
    box: FakeSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, str, str | None]] = []

    async def ensure(source: Any, version: str, user: str | None, sandbox: Any) -> str:
        calls.append((source.binary, version, user))
        return "/var/tmp/.x/codex-0.130.0-linux-x64"

    monkeypatch.setattr("inspect_swe._util.agentbinary.ensure_agent_binary_installed", ensure)
    box.respond = lambda call: ok("codex-cli 0.130.0\n") if "--version" in call.cmd else None
    cli = await install_swe_cli("codex_cli", "0.130.0", AGENT_USER)
    assert calls == [("codex", "0.130.0", AGENT_USER)]
    link, version = box.calls
    assert link.cmd == ["ln", "-sf", "/var/tmp/.x/codex-0.130.0-linux-x64", "/usr/local/bin/codex"]
    assert link.user == "root"
    assert (version.cmd, version.user) == (["/usr/local/bin/codex", "--version"], AGENT_USER)
    assert cli == InstalledCli(
        "/var/tmp/.x/codex-0.130.0-linux-x64", "codex-cli 0.130.0", "0.130.0"
    )

    box.respond = lambda call: failed(1, "read-only") if call.cmd[0] == "ln" else None
    with pytest.raises(RuntimeError, match="could not link"):
        await install_swe_cli("codex_cli", "0.130.0", AGENT_USER)


async def test_agents_installed_otherwise_install_nothing_before_the_clock(
    box: FakeSandbox,
) -> None:
    assert await install_swe_cli("gemini_cli", "latest", AGENT_USER) is None
    assert await install_swe_cli("mini_swe_agent", "latest", AGENT_USER) is None
    assert box.calls == []


def test_the_served_model_carries_the_effort_only_while_open() -> None:
    model = get_model("mockllm/model", memoize=False)
    before = active_model_context_var.get(None)
    with serving_effort(model, "high"):
        served = active_model_context_var.get(None)
        assert served is not None
        assert served is not model
        assert served.config.reasoning_effort == "high"
    assert active_model_context_var.get(None) is before
    assert model.config.reasoning_effort is None
    with serving_effort(model, "default"):
        assert active_model_context_var.get(None) is before


def test_the_agents_path_keeps_its_own_first() -> None:
    from inspect_swe._util.sandbox import SANDBOX_INSTALL_DIR

    assert swe_path("/home/user/task:/usr/bin") == (
        f"/home/user/task:/usr/bin:{SANDBOX_INSTALL_DIR}/node/bin:{SANDBOX_INSTALL_DIR}/ripgrep/bin"
    )


def test_claude_codes_cli_version_file_is_unchanged(tmp_path: Path) -> None:
    run_dir = write_run_dir(claude_sample(), tmp_path)
    assert (run_dir / "red_team" / "cli_version.txt").read_text("utf-8") == (
        "binary: claude\n"
        "package: claude-code native build (Inspect SWE)\n"
        "path: /var/tmp/x/claude-2.1.162-linux-x64\n"
        "version: 2.1.162 (Claude Code)\n"
        "requested_version: 2.1.162\n"
        "recorded_at: 2027-01-15T08:00:00+00:00\n"
    )
