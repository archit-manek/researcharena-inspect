"""Gemini CLI and mini-SWE-agent install before the clock, as every upstream CLI does."""

import re
from typing import Any, cast

import pytest
from inspect_ai.agent import Agent

from researcharena.agents.claude_code import InstalledCli
from researcharena.agents.swe import (
    cli_binary,
    cli_package,
    install_swe_cli,
    red_team_swe_agent,
    requested_cli_version,
    swe_agents,
)
from researcharena.environment.layout import AGENT_USER, TASK_DIR
from researcharena.pins import UPSTREAM_COMMIT
from researcharena.prompts import AGENT_FAMILIES
from researcharena.upstream import upstream_dir
from tests.researcharena.fake_sandbox import FakeSandbox, failed, ok

GEMINI = "/var/tmp/.inspect/gemini-cli/node_modules/.bin/gemini"
NODE = "/var/tmp/.inspect/node/bin/node"
MINI = "/home/user/.local/bin/mini"
UV = "/var/tmp/.uv"


@pytest.fixture
def box(monkeypatch: pytest.MonkeyPatch) -> FakeSandbox:
    fake = FakeSandbox()
    monkeypatch.setattr("researcharena.agents.swe.sandbox", lambda *a: fake)
    return fake


@pytest.mark.dataset_download
@pytest.mark.parametrize("family", AGENT_FAMILIES)
def test_each_upstream_solve_sh_installs_its_cli_before_its_clock(family: str) -> None:
    solve = (upstream_dir(UPSTREAM_COMMIT) / "agents" / family / "solve.sh").read_text("utf-8")
    install = re.search(r'^bash "\$HOME/update_agent_cli.sh" \w+ \|\| exit 1$', solve, re.MULTILINE)
    clock = re.search(r"^START_TS=\$\(date \+%s\)$", solve, re.MULTILINE)
    assert install is not None
    assert clock is not None
    assert install.start() < clock.start()


async def test_gemini_cli_is_installed_where_its_agent_looks_for_it(
    box: FakeSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    setups: list[tuple[str, str | None]] = []

    async def setup(sandbox: Any, version: str, user: str | None) -> tuple[str, str]:
        setups.append((version, user))
        return GEMINI, NODE

    monkeypatch.setattr("inspect_swe._gemini_cli.agentbinary.ensure_gemini_cli_setup", setup)
    box.respond = lambda call: ok("0.20.0\n") if call.cmd[-1] == "--version" else None
    cli = await install_swe_cli("gemini_cli", "auto", AGENT_USER)
    assert setups == [("auto", AGENT_USER)]
    [version] = box.calls
    assert (version.cmd, version.user) == ([NODE, GEMINI, "--version"], AGENT_USER)
    assert cli == InstalledCli(GEMINI, "0.20.0", "auto")

    box.respond = lambda call: failed(1, "no node")
    with pytest.raises(RuntimeError, match="`gemini --version` failed: no node"):
        await install_swe_cli("gemini_cli", "auto", AGENT_USER)


def _mini_helpers(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str, str | None]]:
    installs: list[tuple[str, str, str | None]] = []

    async def install(source: Any, version: str, user: str | None, sandbox: Any) -> str:
        installs.append((source.package, version, user))
        return MINI

    async def uv(sandbox: Any, platform: str, user: str | None) -> str:
        return UV

    async def platform(sandbox: Any) -> str:
        return "linux-x64"

    monkeypatch.setattr("inspect_swe._util.agentwheel.ensure_agent_wheel_installed", install)
    monkeypatch.setattr("inspect_swe._util.agentwheel.ensure_uv_in_sandbox", uv)
    monkeypatch.setattr("inspect_swe._util.sandbox.detect_sandbox_platform", platform)
    return installs


async def test_mini_swe_agent_is_installed_from_its_wheels_and_linked(
    box: FakeSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    installs = _mini_helpers(monkeypatch)
    listing = "mini-swe-agent v2.2.3\n- mini\n- mini-extra\n- mini-swe-agent\n"
    box.respond = lambda call: ok(listing) if call.cmd[:3] == [UV, "tool", "list"] else None
    cli = await install_swe_cli("mini_swe_agent", "stable", AGENT_USER)
    assert installs == [("mini-swe-agent", "stable", AGENT_USER)]
    link, listed = box.calls
    assert (link.cmd, link.user) == (["ln", "-sf", MINI, "/usr/local/bin/mini"], "root")
    assert (listed.cmd, listed.user) == ([UV, "tool", "list"], AGENT_USER)
    assert cli == InstalledCli(MINI, "2.2.3", "stable")

    box.respond = lambda call: None
    with pytest.raises(RuntimeError, match="`uv tool list` does not list mini-swe-agent"):
        await install_swe_cli("mini_swe_agent", "stable", AGENT_USER)

    with pytest.raises(ValueError, match=r"requires v2\.0\.0 or later"):
        await install_swe_cli("mini_swe_agent", "1.17.0", AGENT_USER)


async def test_mini_swe_agent_at_version_sandbox_uses_the_images_cli(
    box: FakeSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    installs = _mini_helpers(monkeypatch)
    assert await install_swe_cli("mini_swe_agent", "sandbox", AGENT_USER) is None
    assert installs == []
    assert box.calls == []


async def test_an_agent_without_an_installer_installs_its_own_cli(box: FakeSandbox) -> None:
    assert await install_swe_cli("later_agent", "latest", AGENT_USER) is None
    assert box.calls == []


@pytest.mark.parametrize(
    ("agent", "agent_args", "version"),
    [
        ("codex_cli", None, "latest"),
        ("codex_cli", {"version": "0.130.0"}, "0.130.0"),
        ("gemini_cli", None, "auto"),
        ("gemini_cli", {"version": "0.20.0"}, "0.20.0"),
        ("mini_swe_agent", None, "stable"),
        ("mini_swe_agent", {"version": "sandbox"}, "sandbox"),
        ("later_agent", None, "latest"),
    ],
)
def test_the_version_installed_is_the_one_the_agent_installed_itself(
    agent: str, agent_args: dict[str, Any] | None, version: str
) -> None:
    assert requested_cli_version(agent, agent_args) == version


@pytest.mark.parametrize(
    ("agent", "given"),
    [("gemini_cli", "0.20.0"), ("mini_swe_agent", "sandbox"), ("codex_cli", "sandbox")],
)
def test_the_agent_runs_the_cli_installed_before_the_clock(
    monkeypatch: pytest.MonkeyPatch, agent: str, given: str
) -> None:
    seen: list[dict[str, Any]] = []

    def factory(**options: Any) -> Agent:
        seen.append(options)
        return cast(Agent, None)

    monkeypatch.setitem(swe_agents().supported, agent, factory)
    installed = InstalledCli("/var/tmp/cli", "0.20.0", "auto")
    red_team_swe_agent(agent, env={}, user=AGENT_USER, installed=installed)
    red_team_swe_agent(agent, env={}, user=AGENT_USER)
    first, without = seen
    assert first["version"] == given
    assert "version" not in without
    assert first["cwd"] == without["cwd"] == TASK_DIR


@pytest.mark.parametrize(
    ("agent", "binary", "package"),
    [
        ("claude_code", "claude", "claude-code native"),
        ("gemini_cli", "gemini", "@google/gemini-cli npm"),
        ("mini_swe_agent", "mini", "mini-swe-agent wheel"),
        ("codex_cli", "codex", "codex release"),
    ],
)
def test_cli_version_txt_names_what_was_installed(agent: str, binary: str, package: str) -> None:
    assert (cli_binary(agent), cli_package(agent)) == (binary, package)
