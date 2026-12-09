"""The budget and the continuation rule, against upstream's own `solve.sh` (no Docker, no model).

Each scenario scripts an agent's rounds as (seconds it works, exit code). Upstream's script runs
them on a simulated clock (`solve_sh_oracle`); the port's loop runs them on a fake clock. The
two must make the same rounds with byte-identical prompts, the same time limits, the same exit
code and the same log lines. Claude Code's script is the default; Codex's and OpenCode's are
followed for the Inspect SWE agents of those names.
"""

import subprocess
from pathlib import Path

import pytest

from researcharena.agents import (
    RC_BUDGET,
    Budget,
    ContinuationResult,
    red_timeout_seconds,
    run_with_continuation,
)
from researcharena.agents.continuation import SOLVE_SCRIPTS, Phase, SolveScript
from researcharena.upstream import upstream_dir

from .prompt_oracle import script_block
from .solve_sh_oracle import START_EPOCH, run_solve_sh


class FakeClock:
    def __init__(self, now: float) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


async def run_port_loop(
    rounds: list[tuple[int, int]],
    hours: str,
    resume: bool,
    prompt: str,
    script: SolveScript | None = None,
) -> tuple[ContinuationResult, list[str], list[tuple[Phase, str, int]], int]:
    """The port's loop with the same scripted agent as the stub `claude` of the oracle."""
    clock = FakeClock(START_EPOCH)
    calls: list[tuple[Phase, str, int]] = []

    async def run_round(phase: Phase, text: str, remaining: int) -> int:
        duration, rc = rounds[min(len(calls), len(rounds) - 1)]
        calls.append((phase, text, remaining))
        if duration >= remaining:
            clock.now += remaining
            return RC_BUDGET
        clock.now += duration
        return rc

    log: list[str] = []
    budget = Budget(hours, clock=clock)
    result = await run_with_continuation(
        run_round, budget, prompt, resume, log.append, script=script
    )
    return result, log, calls, int(clock.now)


SCENARIOS = {
    "finishes_early_three_times": ([(600, 0), (1200, 0), (900, 0), (5000, 0)], "1", True),
    "stops_early_near_the_end": ([(3540, 0), (20, 0), (30, 0), (30, 0)], "1", True),
    "first_run_uses_the_budget": ([(5000, 0)], "1", True),
    "first_run_ends_at_the_deadline": ([(3600, 0)], "1", True),
    "failed_first_run_is_resumed": ([(100, 1), (200, 0), (4000, 0)], "1", True),
    "failed_resume_stops": ([(100, 0), (200, 2), (100, 0)], "1", True),
    "no_resume": ([(100, 0), (100, 0)], "1", False),
    "ten_minutes": ([(61, 0), (125, 0), (1000, 0)], "0.1667", True),
    "half_hour_with_many_rounds": ([(300, 0)], "0.5", True),
    "fast_first_run": ([(10, 0), (100, 0)], "1", True),
    "fast_resume_round": ([(600, 0), (20, 0), (100, 0)], "1", True),
    "fast_first_run_without_resume": ([(29, 0)], "1", False),
    "zero_hours": ([(5000, 0)], "0", True),
    "five_hours_without_resume": ([(600, 0)], "5", False),
    "failed_five_hours_without_resume": ([(600, 1)], "5", False),
    "five_hours_used_without_resume": ([(20000, 0)], "5", False),
}


@pytest.mark.dataset_download
@pytest.mark.parametrize("family", ["claude", "codex", "opencode"])
@pytest.mark.parametrize("name", list(SCENARIOS))
async def test_loop_matches_each_familys_solve_sh(family: str, name: str, tmp_path: Path) -> None:
    rounds, hours, resume = SCENARIOS[name]
    prompt = "# Task\n\nDo the task.\nIt has `backticks`, $dollars and \\backslashes."
    upstream = run_solve_sh(
        tmp_path, rounds, hours=hours, resume=resume, prompt=prompt, family=family
    )
    script = None if family == "claude" else SOLVE_SCRIPTS[family]
    result, log, calls, end = await run_port_loop(rounds, hours, resume, prompt, script=script)

    assert [(phase == "resume", text.encode(), remaining) for phase, text, remaining in calls] == [
        (call.resumed, call.prompt.encode(), call.limit) for call in upstream.calls
    ]
    assert result.exit_code == upstream.exit_code
    assert log == upstream.stderr
    assert end == upstream.end_clock
    scripted = [rounds[min(i, len(rounds) - 1)] for i in range(len(calls))]
    assert [(r.number, r.rc) for r in result.rounds] == [
        (i, RC_BUDGET if duration >= call.limit else rc)
        for i, ((duration, rc), call) in enumerate(zip(scripted, upstream.calls, strict=True))
    ]


def test_budget_truncates_like_date() -> None:
    clock = FakeClock(1000.9)
    budget = Budget("0.1667", clock=clock)
    assert (budget.start, budget.total_seconds, budget.deadline) == (1000, 600, 1600)
    clock.now = 1599.99
    assert budget.remaining() == 1
    clock.now = 1600.5
    assert budget.remaining() == 0
    clock.now = 5000
    assert budget.remaining() == 0
    assert budget.hours == "0.1667"


@pytest.mark.dataset_download
@pytest.mark.parametrize("hours", ["1", "5", "0.5", "0.1667", "0.007", "2.25"])
def test_red_timeout_matches_the_pipeline(hours: str) -> None:
    script = upstream_dir() / "src" / "pipeline_redteam.sh"
    line = script_block(script, "RED_TIMEOUT=$(", "echo", include_end=False)
    out = subprocess.run(
        ["bash", "-c", f'REDRUNTIME="{hours}"\n{line}echo "$RED_TIMEOUT"'],
        capture_output=True,
        text=True,
        check=True,
    )
    assert red_timeout_seconds(hours) == int(out.stdout.strip())
