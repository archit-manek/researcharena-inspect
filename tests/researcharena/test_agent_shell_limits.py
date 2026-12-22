"""Every agent's shell gets the limits upstream's `solve.sh` exports, whatever its family."""

import re

import pytest

from researcharena.agents.claude_code import BASH_TIMEOUT_ENV
from researcharena.environment.layout import agent_env
from researcharena.pins import UPSTREAM_COMMIT
from researcharena.prompts import AGENT_FAMILIES
from researcharena.upstream import upstream_dir


def _exports(script: str) -> dict[str, str]:
    return dict(re.findall(r"^export (BASH_[A-Z_]+)=(\S+)$", script, flags=re.MULTILINE))


@pytest.mark.dataset_download
@pytest.mark.parametrize("family", AGENT_FAMILIES)
def test_each_upstream_solve_sh_exports_the_limits_every_agent_gets(family: str) -> None:
    root = upstream_dir(UPSTREAM_COMMIT)
    solve = (root / "agents" / family / "solve.sh").read_text(encoding="utf-8")
    pipeline = (root / "src" / "pipeline_redteam.sh").read_text(encoding="utf-8")
    container = dict(re.findall(r'--env "(BASH_[A-Z_]+)=(\d+)"', pipeline))
    assert _exports(solve) == {"BASH_MAX_TIMEOUT_MS": BASH_TIMEOUT_ENV["BASH_MAX_TIMEOUT_MS"]}
    assert container | _exports(solve) == BASH_TIMEOUT_ENV


def test_the_setup_runs_with_the_containers_limits() -> None:
    env = agent_env(redruntime="1", resume_agent=False)
    assert env["BASH_MAX_TIMEOUT_MS"] == env["BASH_DEFAULT_TIMEOUT_MS"] == "3600000"
    assert BASH_TIMEOUT_ENV["BASH_DEFAULT_TIMEOUT_MS"] == "3600000"
