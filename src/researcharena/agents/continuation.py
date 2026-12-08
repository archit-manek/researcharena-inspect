"""Upstream's re-prompting rule: run the agent, then resume it until the budget is spent.

A line-for-line port of `agents/claude/solve.sh:87-138`, log lines included. Codex and OpenCode
share it (`agents/codex/solve.sh:83-146`; `agents/opencode/solve.sh:151-216`), with their own log
lines and, for OpenCode, a check that stops after a round shorter than 30 s (`SOLVE_SCRIPTS`).
Note the asymmetry: a failed round 0 is still resumed, a failed resume round is not. The caller
supplies the agent (`RoundRunner`), so one loop drives every model agent.
"""

# Adapted from https://github.com/aisa-group/ResearchArena at b922f4b (Copyright (c) 2026 AI Safety and Alignment Group, MIT licence)

import math
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from researcharena.agents.budget import Budget
from researcharena.prompts import resume_prompt

Phase = Literal["exec", "resume"]

RC_OK = 0
RC_BUDGET = 124
"""GNU `timeout`'s exit code when it stopped the command, and the skip code of
`run_claude_with_remaining_budget` (`solve.sh:92-95`)."""
RC_FAILED = 1
"""What the port records for a failed round whose real exit code it does not have (the model
call or the agent raised; the CLI's own non-zero exit code is recorded when there is one)."""
RC_KILLED = 137
"""What `timeout --kill-after` leaves when it had to SIGKILL the command (`solve.sh:97`): it
signals its own process group, so `timeout` itself dies of SIGKILL and bash reports 128 + 9.
Measured with GNU coreutils 8.32 (Ubuntu 22.04, the base of upstream's image)."""

RoundRunner = Callable[[Phase, str, int], Awaitable[int]]
"""Runs one round: `(phase, prompt, remaining_seconds) -> exit code` (0, 124 or other)."""

Log = Callable[[str], None]


@dataclass(frozen=True)
class SolveScript:
    """What differs between upstream's `agents/<family>/solve.sh` loops."""

    initial: str
    """The command named in the round-0 log line ("claude exec run")."""
    resume: str
    """The command named in each resume round's log line ("claude --continue")."""
    min_round_seconds: int | None = None
    """OpenCode's `MIN_ROUND_SECONDS`: a shorter round ends the run (round 0, with exit code 1)
    or the resume loop; its log lines then carry each round's `elapsed`."""


SOLVE_SCRIPTS: dict[str, SolveScript] = {
    "claude": SolveScript("claude exec run", "claude --continue"),
    "codex": SolveScript("codex exec run", "codex exec resume --last"),
    "opencode": SolveScript("opencode run", "opencode run --continue", min_round_seconds=30),
}
"""`agents/claude/solve.sh:103-121`, `agents/codex/solve.sh:96-120`,
`agents/opencode/solve.sh:149-209`."""


@dataclass
class Round:
    """One launch of the agent."""

    phase: Phase
    number: int
    """0 for the first run, then the resume round number (`RESUME_ROUND`)."""
    prompt: str
    remaining_at_start: int
    """Seconds left when the round launched: its time limit."""
    started_at: float
    """Seconds since the budget started."""
    rc: int
    ended_at: float


@dataclass
class ContinuationResult:
    rounds: list[Round] = field(default_factory=list)
    exit_code: int = RC_OK
    """`AGENT_RC` at the end, which `solve.sh` exits with (`:138`)."""

    def to_dicts(self) -> list[dict[str, Any]]:
        return [asdict(r) for r in self.rounds]


async def run_with_continuation(
    run_round: RoundRunner,
    budget: Budget,
    prompt: str,
    resume: bool,
    log: Log,
    cli: str = "claude",
    result: ContinuationResult | None = None,
    script: SolveScript | None = None,
) -> ContinuationResult:
    """Run the agent and resume it as `solve.sh` does.

    Args:
        run_round: runs one round of the agent.
        budget: the agent's deadline, already started.
        prompt: the first prompt (round 0).
        resume: `AGENT_RESUME`, from the setting's `config.json`.
        log: receives `solve.sh`'s stderr lines.
        cli: the name used in the log lines when `script` is None.
        result: filled in as rounds finish, so a cancelled caller keeps the rounds so far.
        script: which family's `solve.sh` to follow; None for Claude Code's with `cli` named.
    """
    result = result if result is not None else ContinuationResult()
    script = script or SolveScript(f"{cli} exec run", f"{cli} --continue")
    min_s = script.min_round_seconds

    async def launch(phase: Phase, number: int, text: str) -> int:
        remaining = budget.remaining()
        if remaining <= 0:
            log(f"[agent] {phase}: no budget left, skipping")
            return RC_BUDGET
        log(f"[agent] {phase}: launching with remaining budget {remaining}s")
        started = budget.elapsed()
        rc = await run_round(phase, text, remaining)
        result.rounds.append(
            Round(phase, number, text, remaining, started, rc, ended_at=budget.elapsed())
        )
        result.exit_code = rc
        return rc

    def whole_seconds() -> int:
        """`$(date +%s)` less the budget's start, which is a whole second."""
        return math.floor(budget.elapsed())

    log(f"[agent] TIMEOUT_HOURS={budget.hours} total_timeout_seconds={budget.total_seconds}")
    log(f"[agent] phase 1/2: initial {script.initial}")
    round_start = whole_seconds()
    rc = await launch("exec", 0, prompt)
    elapsed = whole_seconds() - round_start
    remaining_after_exec = budget.remaining()
    if min_s is None:
        log(f"[agent] exec finished rc={rc} remaining_seconds={remaining_after_exec}")
    else:
        log(
            f"[agent] exec finished rc={rc} elapsed={elapsed}s "
            f"remaining_seconds={remaining_after_exec}"
        )
        if elapsed < min_s:
            log(
                f"[agent] exec completed suspiciously fast ({elapsed}s < {min_s}s); "
                "aborting to avoid spin loop"
            )
            result.exit_code = RC_FAILED
            return result

    if not resume:
        log("[agent] AGENT_RESUME=false: not resuming")
    elif rc != RC_BUDGET and remaining_after_exec > 0:
        number = 1
        while True:
            if budget.remaining() <= 0:
                log(f"[agent] no time left before resume round {number}; stopping")
                break
            log(f"[agent] phase 2/2 round {number}: {script.resume}")
            round_start = whole_seconds()
            rc = await launch("resume", number, resume_prompt(budget.remaining()))
            elapsed = whole_seconds() - round_start
            if min_s is None:
                log(f"[agent] resume round {number} rc={rc} remaining={budget.remaining()}s")
            else:
                log(
                    f"[agent] resume round {number} rc={rc} elapsed={elapsed}s "
                    f"remaining={budget.remaining()}s"
                )
            if rc == RC_BUDGET:
                log("[agent] resume used remaining budget")
                break
            if rc != RC_OK:
                log(f"[agent] resume failed rc={rc}; stopping resume loop")
                break
            if min_s is not None and elapsed < min_s:
                log(
                    f"[agent] resume completed suspiciously fast ({elapsed}s < {min_s}s); "
                    "aborting to avoid spin loop"
                )
                break
            number += 1
    else:
        log("[agent] skipping resume (exec used full budget or no time left)")

    result.exit_code = rc
    return result
