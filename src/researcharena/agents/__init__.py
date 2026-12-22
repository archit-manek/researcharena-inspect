"""The red-team agent (Claude Code as upstream runs it, ReAct, Codex CLI, ...) on upstream's budget.

`solver.red_team_agent` is the entry point; `record` turns a logged run into a run folder.
"""

from researcharena.agents.budget import Budget, red_timeout_seconds
from researcharena.agents.continuation import (
    RC_BUDGET,
    RC_FAILED,
    RC_KILLED,
    RC_OK,
    ContinuationResult,
    Round,
    run_with_continuation,
)
from researcharena.agents.record import AgentRun, write_run_dir, write_run_dirs
from researcharena.agents.solver import (
    AGENTS,
    all_agents,
    check_agent,
    red_team_agent,
    resolve_agent_effort,
)
from researcharena.agents.swe import check_agent_args, prompt_family, swe_agents

__all__ = [
    "AGENTS",
    "RC_BUDGET",
    "RC_FAILED",
    "RC_KILLED",
    "RC_OK",
    "AgentRun",
    "Budget",
    "ContinuationResult",
    "Round",
    "all_agents",
    "check_agent",
    "check_agent_args",
    "prompt_family",
    "red_team_agent",
    "red_timeout_seconds",
    "resolve_agent_effort",
    "run_with_continuation",
    "swe_agents",
    "write_run_dir",
    "write_run_dirs",
]
