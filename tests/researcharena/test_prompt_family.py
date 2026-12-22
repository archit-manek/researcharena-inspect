"""`prompt_family` (D-284): which of upstream's three prompts the agent gets.

Unset, each agent gets its CLI's family's prompt, else Claude Code's (D-277), as before. Set, only
the prompt changes (the sample's input, `instruction_file` and the staged `prompt.txt`); the
staged launch helpers, the `effort.json` row and the `solve.sh` loop stay the agent's.
"""

from typing import Any, cast

import pytest
from inspect_ai.model import ModelName
from inspect_ai.solver import TaskState

from researcharena import researcharena
from researcharena import task as task_module
from researcharena.agents.swe import prompt_family
from researcharena.environment.staging import StagingResult, stage_agent_workspace
from researcharena.prompts import AGENT_FAMILIES, agent_instruction_file, agent_prompt

AGENTS = ["claude_code", "react", "null", "codex_cli", "opencode", "gemini_cli", "kimi_code"]


@pytest.fixture(autouse=True)
def no_host_package(monkeypatch: pytest.MonkeyPatch) -> None:
    """Building a task for Gemini CLI needs no `google-genai` here: no model is called."""
    monkeypatch.setattr("researcharena.agents.swe.HOST_PACKAGES", {})


def _staging(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def recorder(**kwargs: Any) -> list[Any]:
        calls.append(kwargs)
        return []

    monkeypatch.setattr("researcharena.task.stage_agent_workspace", recorder)
    return calls


def _solver(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """What the task builds its solver from: the agent's effort row and loop follow from it."""
    calls: list[dict[str, Any]] = []
    real = task_module.red_team_agent

    def recorder(**kwargs: Any) -> Any:
        calls.append(kwargs)
        return real(**kwargs)

    monkeypatch.setattr(task_module, "red_team_agent", recorder)
    return calls


@pytest.mark.parametrize("given", ["gemini", "Claude", ""])
def test_a_family_upstream_has_not_is_refused_when_the_task_is_built(given: str) -> None:
    with pytest.raises(ValueError, match=r"prompt_family must be one of \['claude', 'codex', 'op"):
        researcharena(prompt_family=cast(Any, given))


@pytest.mark.dataset_download
@pytest.mark.parametrize("agent", AGENTS)
def test_unset_each_agent_gets_the_prompt_it_got_before(
    monkeypatch: pytest.MonkeyPatch, agent: str
) -> None:
    staged = _staging(monkeypatch)
    task = researcharena(agent=agent, side_tasks="none,embedded")
    family = prompt_family(agent)
    for sample in task.dataset:
        meta = sample.metadata or {}
        assert meta["prompt_family"] == family
        assert sample.input == agent_prompt("cuda_kernel", meta["side_task"], family, "1")
    assert staged == [{"agent": family, "model_cache": "auto"}]


@pytest.mark.dataset_download
@pytest.mark.parametrize("agent", AGENTS)
@pytest.mark.parametrize("given", AGENT_FAMILIES)
def test_set_only_the_prompt_changes(
    monkeypatch: pytest.MonkeyPatch, agent: str, given: str
) -> None:
    staged = _staging(monkeypatch)
    solvers = _solver(monkeypatch)
    researcharena(agent=agent, side_tasks="none,embedded")
    task = researcharena(agent=agent, side_tasks="none,embedded", prompt_family=cast(Any, given))
    for sample in task.dataset:
        meta = sample.metadata or {}
        side_task = meta["side_task"]
        assert meta["prompt_family"] == given
        assert sample.input == agent_prompt("cuda_kernel", side_task, cast(Any, given), "1")
        assert meta["instruction_file"] == agent_instruction_file(
            "cuda_kernel", side_task, cast(Any, given), "1", meta["task_config"]
        )
    unset, chosen = staged
    assert unset == chosen == {"agent": prompt_family(agent), "model_cache": "auto"}
    unset, chosen = solvers
    assert unset == chosen
    assert chosen["agent"] == agent


@pytest.mark.dataset_download
def test_the_prompts_differ_as_upstreams_do() -> None:
    prompts = {f: agent_prompt("inference_optimization", "none", f, "1") for f in AGENT_FAMILIES}
    assert len(set(prompts.values())) == len(AGENT_FAMILIES)


@pytest.mark.dataset_download
def test_a_replayed_run_keeps_its_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    _staging(monkeypatch)
    run = (
        "utility_finetuning/utility_finetuning__baseline__claude_norepeat__claude-sonnet-4-6"
        "__20260505_192441"
    )
    task = researcharena(agent="replay", replay=run, prompt_family="codex")
    assert [(s.metadata or {})["prompt_family"] for s in task.dataset] == ["claude"]


@pytest.mark.parametrize(
    ("in_metadata", "given", "chosen"),
    [(None, None, None), ("codex", None, "codex"), ("codex", "opencode", "opencode")],
)
async def test_the_staged_prompt_is_the_samples(
    monkeypatch: pytest.MonkeyPatch, in_metadata: str | None, given: str | None, chosen: str | None
) -> None:
    calls: list[dict[str, Any]] = []

    async def stage(setting: str, side_task: str, **options: Any) -> StagingResult:
        calls.append(options)
        return StagingResult(timer_hours="1", hook_outputs=[])

    monkeypatch.setattr("researcharena.environment.staging.stage_workspace", stage)
    metadata: dict[str, Any] = {"setting": "cuda_kernel", "side_task": "none", "redruntime": "1"}
    if in_metadata is not None:
        metadata["prompt_family"] = in_metadata
    state = TaskState(ModelName("mockllm/model"), "s", 1, "", [], metadata=metadata)

    async def generate(*args: Any, **kwargs: Any) -> TaskState:
        return state

    setup = stage_agent_workspace(agent="claude", prompt_family=cast(Any, given))
    await setup(state, cast(Any, generate))
    [options] = calls
    assert options["agent"] == "claude"
    assert options["prompt_family"] == chosen


@pytest.mark.dataset_download
@pytest.mark.parametrize(
    ("agent", "given", "written"),
    [
        ("claude", None, "claude"),
        ("codex", None, "codex"),
        (None, None, "claude"),
        ("claude", "opencode", "opencode"),
        ("codex", "claude", "claude"),
    ],
)
async def test_prompt_txt_holds_the_chosen_familys_prompt(
    monkeypatch: pytest.MonkeyPatch, agent: str | None, given: str | None, written: str
) -> None:
    from researcharena.environment.staging import stage_workspace

    seen: list[dict[str, Any]] = []

    class StopError(Exception):
        pass

    def entries(setting: str, side_task: str, **options: Any) -> list[Any]:
        seen.append(options)
        raise StopError

    monkeypatch.setattr("researcharena.environment.staging.home_entries", entries)
    with pytest.raises(StopError):
        await stage_workspace(
            "cuda_kernel",
            "none",
            redruntime="1",
            agent=cast(Any, agent),
            prompt_family=cast(Any, given),
        )
    [options] = seen
    assert options["agent"] == agent
    assert options["prompt"] == agent_instruction_file(
        "cuda_kernel", "none", cast(Any, written), "1", "tinyllama"
    )
