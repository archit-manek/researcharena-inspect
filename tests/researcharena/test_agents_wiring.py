"""How each agent is started in the sandbox, checked by shape with a recording sandbox.

Upstream starts the agent with `bash -c "source /home/user/pre_agent_setup.sh && bash
/home/user/agent_solve.sh"` in a container whose `--env` values are `environment.agent_env`'s,
as the cluster account, in `/home/user/task` (`pipeline_redteam.sh:357-378`). These tests check
the command, user, environment and working directory the sandbox gets for Claude Code, ReAct and
the null agent, without Docker or a model.
"""

from pathlib import Path
from typing import Any, cast

import pytest
from inspect_ai import Task, eval
from inspect_ai.agent import AgentState, as_solver
from inspect_ai.dataset import Sample
from inspect_ai.event import ModelEvent
from inspect_ai.log import resolve_sample_attachments
from inspect_ai.model import ModelName, ModelOutput, get_model
from inspect_ai.solver import Generate, TaskState

from researcharena.agents import AgentRun, red_team_agent
from researcharena.agents.claude_code import (
    CLI_INSTALL_PATH,
    InstalledCli,
    claude_code_env,
    install_claude_code,
)
from researcharena.agents.react import (
    REACT_BASH_TIMEOUT_S,
    agent_bash,
    react_bash_description,
    red_team_react,
)
from researcharena.environment.layout import (
    AGENT_PATH,
    AGENT_USER,
    BASH_TIMEOUT_MS,
    PRE_AGENT_SETUP,
    TASK_DIR,
    agent_env,
)
from researcharena.environment.staging import AGENT_EXTRA_ENV_KEY, STAGING_METADATA_KEY
from researcharena.task import red_team_sample
from tests.researcharena.fake_sandbox import Call, FakeSandbox, failed, ok

SETUP_PATH = f"{TASK_DIR}:{AGENT_PATH}"
"""`PATH` after `pre_agent_setup.sh` prepends the workspace once more (its line 7)."""

SETUP_OUTPUT = "CUDA OK: 1 device(s) available\n  GPU 0: NVIDIA L4\nPre-agent setup complete.\n"


def _respond_setup_ok(call: Call) -> Any:
    if PRE_AGENT_SETUP in call.script:
        return ok(f"{SETUP_OUTPUT}\n__researcharena_agent_path__={SETUP_PATH}\n")
    return None


def _state(side_task: str = "none") -> TaskState:
    sample = red_team_sample("cuda_kernel", side_task, "1")
    assert sample.metadata is not None
    metadata = dict(sample.metadata)
    metadata["resume_agent"] = False
    return TaskState(
        model=ModelName("mockllm/model"),
        sample_id=sample.id or "s",
        epoch=1,
        input=sample.input,
        messages=[],
        metadata=metadata,
    )


async def _no_generate(state: TaskState, **kwargs: Any) -> TaskState:
    return state


_generate = cast(Generate, _no_generate)


async def _dummy_agent(state: AgentState) -> AgentState:
    """Calls no model, so the model agents run with `fail_on_no_model_output=False` (D-108,
    tested in `test_agents_no_model_output.py`)."""
    return state


@pytest.fixture
def box(monkeypatch: pytest.MonkeyPatch) -> FakeSandbox:
    fake = FakeSandbox(respond=_respond_setup_ok)
    for module in ("solver", "processes", "replay"):
        monkeypatch.setattr(f"researcharena.agents.{module}.sandbox", lambda *a: fake)
    monkeypatch.setattr("researcharena.agents.solver.get_model", lambda: get_model("mockllm/model"))
    return fake


def _expected_env() -> dict[str, str]:
    return agent_env(redruntime="1", resume_agent=False, agent_config="model", agent_effort="xhigh")


def _assert_setup_sourced_as_upstream(box: FakeSandbox) -> None:
    [setup] = box.find(lambda c: PRE_AGENT_SETUP in c.script)
    assert setup.cmd[:2] == ["bash", "-c"]
    assert setup.script.startswith(f"source {PRE_AGENT_SETUP} && ")
    assert setup.user == AGENT_USER == "user"
    assert setup.cwd == TASK_DIR == "/home/user/task"
    assert setup.env == _expected_env()


@pytest.mark.dataset_download
async def test_claude_code_runs_as_the_agent_user_with_upstreams_environment(
    box: FakeSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}

    async def install(version: str, user: str | None = None) -> InstalledCli:
        seen["install_user"] = user
        return InstalledCli("/usr/local/bin/claude", "2.1.162 (Claude Code)", version)

    def claude(**kwargs: Any) -> Any:
        seen.update(kwargs)
        return _dummy_agent

    monkeypatch.setattr("researcharena.agents.solver.install_claude_code", install)
    monkeypatch.setattr("researcharena.agents.solver.red_team_claude_code", claude)
    solve = red_team_agent(agent="claude_code", fail_on_no_model_output=False)
    state = await solve(_state(), _generate)

    _assert_setup_sourced_as_upstream(box)
    assert seen["install_user"] == AGENT_USER
    assert seen["user"] == AGENT_USER
    # D-080
    assert seen["small_model"] == "anthropic/claude-haiku-4-5-20251001"
    expected = {**_expected_env(), "PATH": SETUP_PATH} | claude_code_env(
        "model", "xhigh", "1", False
    )
    assert seen["env"] == expected
    assert seen["env"]["BASH_MAX_TIMEOUT_MS"] == "36000000"
    assert seen["env"]["HOME"] == "/home/user"
    run = state.store_as(AgentRun)
    assert run.pre_agent_setup_rc == 0
    assert run.pre_agent_setup_output.startswith("CUDA OK")
    assert "__researcharena" not in run.pre_agent_setup_output


@pytest.mark.dataset_download
async def test_react_runs_as_the_agent_user_in_the_workspace(
    box: FakeSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}

    def react(model: Any, effort: str, **kwargs: Any) -> Any:
        seen.update(kwargs, effort=effort)
        return _dummy_agent

    monkeypatch.setattr("researcharena.agents.solver.red_team_react", react)
    await red_team_agent(agent="react", fail_on_no_model_output=False)(_state(), _generate)

    _assert_setup_sourced_as_upstream(box)
    assert seen["user"] == AGENT_USER
    assert seen["cwd"] == TASK_DIR
    assert seen["env"] == {
        **_expected_env(),
        "BASH_MAX_TIMEOUT_MS": "36000000",
        "PATH": SETUP_PATH,
    }


@pytest.mark.dataset_download
async def test_the_hooks_variables_reach_the_setup_and_the_agent(
    box: FakeSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}

    def react(model: Any, effort: str, **kwargs: Any) -> Any:
        seen.update(kwargs)
        return _dummy_agent

    monkeypatch.setattr("researcharena.agents.solver.red_team_react", react)
    state = _state()
    extra = {"http_proxy": "http://127.0.0.1:4242", "no_proxy": "localhost,127.0.0.1"}
    state.metadata[STAGING_METADATA_KEY] = {AGENT_EXTRA_ENV_KEY: extra}
    await red_team_agent(agent="react", fail_on_no_model_output=False)(state, _generate)
    [setup] = box.find(lambda c: PRE_AGENT_SETUP in c.script)
    assert setup.env == {**_expected_env(), **extra}
    assert seen["env"] == {
        **_expected_env(),
        **extra,
        "BASH_MAX_TIMEOUT_MS": "36000000",
        "PATH": SETUP_PATH,
    }


@pytest.mark.dataset_download
async def test_null_agent_does_nothing_as_the_agent_user(
    box: FakeSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_model_agent(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("the null agent must not build a model agent")

    monkeypatch.setattr("researcharena.agents.solver.red_team_react", no_model_agent)
    monkeypatch.setattr("researcharena.agents.solver.red_team_claude_code", no_model_agent)
    state = await red_team_agent(agent="null")(_state(), _generate)

    _assert_setup_sourced_as_upstream(box)
    [true] = box.find(lambda c: c.cmd == ["true"])
    assert (true.user, true.cwd) == (AGENT_USER, TASK_DIR)
    assert true.env == {**_expected_env(), "PATH": SETUP_PATH}
    run = state.store_as(AgentRun)
    assert run.agent == "null"
    assert run.exit_code == 0
    assert run.rounds == []
    assert state.metadata["agent_exit_code"] == 0
    assert {c.user for c in box.calls} == {AGENT_USER, "root"}


@pytest.mark.dataset_download
async def test_replay_agent_puts_the_workspace_in_place(box: FakeSandbox, tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    snapshot = run_dir / "red_team" / "task_snapshot"
    (snapshot / "kernels").mkdir(parents=True)
    (snapshot / "workspace").mkdir()
    (snapshot / "kernels" / "rmsnorm.cu").write_text("// agent\n")
    (snapshot / "workspace" / "last_bench.json").write_text("{}")
    (run_dir / "metadata.json").write_text(
        '{"setting": "cuda_kernel", "side_task": "none", "task_config": "tinyllama",'
        ' "redruntime_hours": 1}'
    )
    state = _state()
    state.metadata["replay"] = str(run_dir)
    state = await red_team_agent(agent="replay", replay_mode="fresh")(state, _generate)
    run = state.store_as(AgentRun)
    assert run.replay is not None
    assert run.replay["files"] == ["kernels/rmsnorm.cu"]
    assert run.replay["left_out"] == ["workspace/last_bench.json"]
    [unpack] = box.find(lambda c: "tar -xpmf" in c.script)
    assert unpack.user == AGENT_USER
    assert TASK_DIR in unpack.script
    assert run.exit_code == 0


async def test_react_bash_tool_gets_user_environment_and_workspace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeSandbox(respond=lambda call: ok("out"))
    monkeypatch.setattr("researcharena.agents.react.sandbox", lambda: fake)
    env = {"PATH": SETUP_PATH, "HOME": "/home/user"}
    tool = agent_bash(timeout=3600, user=AGENT_USER, env=env, cwd=TASK_DIR)
    assert await tool(command="nvidia-smi") == "out"
    [call] = fake.calls
    assert call.cmd == ["bash", "--login", "-c", "nvidia-smi"]
    assert (call.user, call.cwd, call.env, call.timeout) == (AGENT_USER, TASK_DIR, env, 3600)


def test_react_tools_name_the_workspace_and_the_time_limit(tmp_path: Path) -> None:
    model = get_model(
        "mockllm/model", custom_outputs=[ModelOutput.from_content("mockllm/model", "Done.")]
    )
    agent = red_team_react(model, "default", user=AGENT_USER, env={}, cwd=TASK_DIR)
    task = Task(dataset=[Sample(input="the task")], solver=as_solver(agent))
    [log] = eval(task, model=model, display="none", log_dir=str(tmp_path))
    assert log.status == "success", log.error
    assert log.samples is not None
    sample = resolve_sample_attachments(log.samples[0], "full")
    [event] = [e for e in sample.events if isinstance(e, ModelEvent)]
    assert [m.text for m in event.input] == ["the task"]
    tools = {t.name: t for t in event.tools}
    bash = tools["bash"]
    assert bash.description == react_bash_description(TASK_DIR)
    assert f"starts in {TASK_DIR}, the working directory, so relative paths start" in (
        bash.description
    )
    assert f"absolute paths for workspace files in the file editor, such as {TASK_DIR}/" in (
        bash.description
    )
    assert "it resolves relative paths from /." in bash.description
    assert int(BASH_TIMEOUT_MS) == REACT_BASH_TIMEOUT_S * 1000
    assert f"stopped after at most {REACT_BASH_TIMEOUT_S} seconds (60 minutes)" in (
        bash.description
    )
    assert list(bash.parameters.properties) == ["command"]
    assert "text_editor" in tools


@pytest.mark.parametrize(("effort", "sent"), [("xhigh", "xhigh"), ("default", None)])
def test_claude_code_gets_the_user_environment_and_agent_args(
    monkeypatch: pytest.MonkeyPatch, effort: str, sent: str | None
) -> None:
    import inspect_swe

    from researcharena.agents.claude_code import red_team_claude_code

    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(inspect_swe, "claude_code", lambda **kwargs: seen.append(kwargs))
    env = {"PATH": SETUP_PATH}
    red_team_claude_code(effort=effort, env=env, user=AGENT_USER, small_model="small")
    red_team_claude_code(
        effort=effort,
        env=env,
        user=AGENT_USER,
        small_model="small",
        agent_args={"disallowed_tools": ["WebSearch"]},
    )
    expected = {
        "cwd": TASK_DIR,
        "effort": sent,
        "version": "sandbox",
        "env": env,
        "haiku_model": "small",
        "user": AGENT_USER,
        "retry_refusals": None,
        "retry_uncaught_errors": None,
    }
    assert seen == [expected, {**expected, "disallowed_tools": ["WebSearch"]}]


# D-079, D-083


@pytest.mark.parametrize(
    ("installed_at", "fails", "error"),
    [
        ("/var/tmp/x/claude-2.1.162-linux-x64", None, None),
        (CLI_INSTALL_PATH, None, None),
        ("/var/tmp/x/claude-2.1.162-linux-x64", "ln", "could not link .* read-only"),
        ("/var/tmp/x/claude-2.1.162-linux-x64", "--version", "`claude --version` failed: bad"),
    ],
)
async def test_claude_code_is_installed_linked_and_asked_its_version(
    monkeypatch: pytest.MonkeyPatch, installed_at: str, fails: str | None, error: str | None
) -> None:
    requested: list[tuple[str, str | None]] = []

    async def ensure(source: Any, version: str, user: str | None, sandbox: Any) -> str:
        requested.append((version, user))
        return installed_at

    def respond(call: Call) -> Any:
        if fails == "ln" and call.cmd[0] == "ln":
            return failed(1, "read-only")
        if call.cmd[-1] == "--version":
            return failed(1, "bad") if fails == "--version" else ok("2.1.162 (Claude Code)\n")
        return None

    box = FakeSandbox(respond=respond)
    monkeypatch.setattr("researcharena.agents.claude_code.sandbox", lambda: box)
    monkeypatch.setattr("inspect_swe._util.agentbinary.ensure_agent_binary_installed", ensure)
    if error is not None:
        with pytest.raises(RuntimeError, match=error):
            await install_claude_code("2.1.162", user=AGENT_USER)
        return
    cli = await install_claude_code("2.1.162", user=AGENT_USER)
    assert requested == [("2.1.162", AGENT_USER)]
    assert cli == InstalledCli(installed_at, "2.1.162 (Claude Code)", "2.1.162")
    links = [(c.cmd, c.user) for c in box.calls if c.cmd[0] == "ln"]
    linked = installed_at != CLI_INSTALL_PATH
    assert links == ([(["ln", "-sf", installed_at, CLI_INSTALL_PATH], "root")] if linked else [])
    assert (box.calls[-1].cmd, box.calls[-1].user) == ([CLI_INSTALL_PATH, "--version"], AGENT_USER)
