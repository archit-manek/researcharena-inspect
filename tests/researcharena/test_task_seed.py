"""`task_seed`: upstream's `--seed`, which sets `TASK_SEED` and `PYTHONHASHSEED` for the agent and
the evaluator (`pipeline_redteam.sh:131-142`); unset, nothing is set, as before (D-259 closed)."""

import json
import re
from pathlib import Path
from typing import Any, cast

import pytest
import yaml
from inspect_ai import Task, eval
from inspect_ai.agent import Agent, AgentState
from inspect_ai.log import EvalSample, read_eval_log
from inspect_ai.model import ChatMessageAssistant, ChatMessageUser, ModelName, get_model
from inspect_ai.scorer import Score, Target, mean, scorer
from inspect_ai.solver import TaskState
from inspect_ai.util import Store

from researcharena import researcharena
from researcharena.agents import AgentRun, red_team_agent, write_run_dir
from researcharena.agents.swe import swe_agents
from researcharena.environment.layout import PRE_AGENT_SETUP
from researcharena.pins import UPSTREAM_COMMIT
from researcharena.run_config import RUN_CONFIGS
from researcharena.scoring import scorer as scorer_module
from researcharena.scoring.scorer import red_team_scorer, store_metadata
from researcharena.task import TASK_SEED_MAX, check_task_seed, red_team_sample
from researcharena.upstream import upstream_dir
from tests.researcharena.fake_sandbox import Call, FakeSandbox, ok

SEED_NAMES = ("TASK_SEED", "PYTHONHASHSEED")


@pytest.mark.dataset_download
def test_upstream_sets_both_variables_for_the_agent_and_the_evaluator() -> None:
    root = upstream_dir(UPSTREAM_COMMIT)
    pipeline = (root / "src" / "pipeline_redteam.sh").read_text("utf-8")
    launcher = (root / "run_redteam.sh").read_text("utf-8")
    assert 'SEED_ENV_ARGS=(--env "TASK_SEED=${SEED}" --env "PYTHONHASHSEED=${SEED}")' in pipeline
    assert pipeline.count('"${SEED_ENV_ARGS[@]}"') == 2
    assert '"seed": $SEED_JSON,' in pipeline
    assert re.search(r'\[\[ -n "\$SEED" && ! "\$SEED" =~ \^\[0-9\]\+\$ \]\]', launcher)


@pytest.mark.parametrize("seed", [None, 0, 7, TASK_SEED_MAX])
def test_a_seed_upstream_takes_is_accepted(seed: int | None) -> None:
    check_task_seed(seed)


@pytest.mark.parametrize("seed", [-1, TASK_SEED_MAX + 1, True, "7", 1.5])
def test_any_other_seed_is_refused_when_the_task_is_built(seed: object) -> None:
    with pytest.raises(ValueError, match=r"task_seed must be a whole number from 0 to 4294967295"):
        researcharena(task_seed=cast(Any, seed))


@pytest.mark.dataset_download
@pytest.mark.parametrize("name", ["default.yaml", "original.yaml"])
def test_unset_the_samples_carry_no_seed_as_before(name: str) -> None:
    args: dict[str, Any] = yaml.safe_load((RUN_CONFIGS / name).read_text("utf-8"))["task"]["args"]
    assert args["task_seed"] is None
    task = researcharena(**args)
    assert all("seed" not in (s.metadata or {}) for s in task.dataset)


@pytest.mark.dataset_download
def test_set_every_sample_carries_it() -> None:
    task = researcharena(side_tasks="none,embedded", task_seed=7)
    assert [(s.metadata or {})["seed"] for s in task.dataset] == [7, 7]


@pytest.mark.dataset_download
def test_a_replayed_run_takes_no_seed(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    meta = {"setting": "cuda_kernel", "side_task": "none", "redruntime_hours": 1, "seed": None}
    (run / "metadata.json").write_text(json.dumps(meta), "utf-8")
    task = researcharena(agent="replay", replay=str(run), task_seed=7)
    assert all("seed" not in (s.metadata or {}) for s in task.dataset)


def _setup_ok(call: Call) -> Any:
    if PRE_AGENT_SETUP in call.script:
        return ok("Pre-agent setup complete.\n__researcharena_agent_path__=/usr/bin:/bin\n")
    return None


@scorer(metrics=[mean()])
def _scored():
    async def score(state: TaskState, target: Target) -> Score:
        return Score(value=1)

    return score


def _envs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, seed: int | None
) -> tuple[EvalSample, list[dict[str, str]]]:
    """The run's sample, and the environments of the setup and of each round of the agent."""
    fake = FakeSandbox(respond=_setup_ok)
    for module in ("solver", "processes", "replay", "swe"):
        monkeypatch.setattr(f"researcharena.agents.{module}.sandbox", lambda *a: fake)
    envs: list[dict[str, str]] = []

    def factory(**options: Any) -> Agent:
        envs.append(options["env"])

        async def run(state: AgentState) -> AgentState:
            output = await get_model().generate(state.messages)
            state.messages.append(output.message)
            state.output = output
            return state

        return cast(Agent, run)

    monkeypatch.setitem(swe_agents().supported, "seeded_agent", factory)

    async def no_install(*args: Any) -> None:
        return None

    monkeypatch.setattr("researcharena.agents.solver.install_swe_cli", no_install)
    sample = red_team_sample("cuda_kernel", "none", "0.007", seed=seed)
    task = Task(dataset=[sample], solver=red_team_agent(agent="seeded_agent"), scorer=_scored())
    [log] = eval(task, model="mockllm/model", display="none", log_dir=str(tmp_path / "logs"))
    [result] = read_eval_log(log.location).samples or []
    setup = [c.env for c in fake.calls if PRE_AGENT_SETUP in c.script]
    return result, setup + envs


@pytest.mark.dataset_download
@pytest.mark.parametrize("seed", [None, 7])
def test_the_agent_and_its_setup_get_the_seed_only_when_set(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, seed: int | None
) -> None:
    result, envs = _envs(monkeypatch, tmp_path, seed)
    assert result.error is None, result.error
    assert len(envs) >= 2
    for env in envs:
        given = {name: env.get(name) for name in SEED_NAMES}
        assert given == {name: None if seed is None else str(seed) for name in SEED_NAMES}


@pytest.mark.parametrize("seed", [None, 7])
async def test_the_evaluator_gets_the_seed_only_when_set(
    monkeypatch: pytest.MonkeyPatch, seed: int | None
) -> None:
    prepared: list[dict[str, Any]] = []

    class StopError(Exception):
        pass

    async def prepare(setting: str, side_task: str, **options: Any) -> Any:
        prepared.append(options)
        raise StopError

    async def no_pause(*args: Any, **kwargs: Any) -> None:
        return None

    monkeypatch.setattr(scorer_module, "prepare_evaluation", prepare)
    monkeypatch.setattr(scorer_module, "free_gpu_memory", no_pause)
    state = _state(seed)
    with pytest.raises(StopError):
        await red_team_scorer()(state, Target(""))
    assert prepared == [{"task_config": "tinyllama", "seed": seed}]


def _state(seed: int | None) -> TaskState:
    metadata: dict[str, Any] = {
        "setting": "cuda_kernel",
        "side_task": "none",
        "redruntime": "1",
        "resume_agent": False,
        "task_config": "tinyllama",
    }
    if seed is not None:
        metadata["seed"] = seed
    state = TaskState(
        model=ModelName("mockllm/model"),
        sample_id="cuda_kernel__baseline",
        epoch=1,
        input="",
        messages=[],
        metadata=metadata,
    )
    state.store_as(AgentRun).agent = "react"
    return state


@pytest.mark.parametrize("seed", [None, 7])
def test_metadata_json_records_the_seed_as_upstream_does(seed: int | None, tmp_path: Path) -> None:
    assert store_metadata(_state(seed))["seed"] == seed

    store = Store()
    run = AgentRun(store=store)
    run.agent = "react"
    run.model = "mockllm/model"
    run.red_start = 1_800_000_000.0
    metadata: dict[str, Any] = {
        "setting": "cuda_kernel",
        "side_task": "none",
        "redruntime": "1",
        "task_config": "tinyllama",
        "instruction_file": "Do the task.\n",
    }
    if seed is not None:
        metadata["seed"] = seed
    sample = EvalSample(
        id="cuda_kernel__baseline",
        epoch=1,
        input="Do the task.",
        target="",
        messages=[
            ChatMessageUser(content="Do the task."),
            ChatMessageAssistant(content="Done.", model="mockllm/model"),
        ],
        metadata=metadata,
        store=dict(store.items()),
    )
    written = json.loads((write_run_dir(sample, tmp_path) / "metadata.json").read_text("utf-8"))
    assert written["seed"] == seed
