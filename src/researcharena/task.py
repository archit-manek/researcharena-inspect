"""ResearchArena's red-team run as an Inspect task: one sample per side task (or baseline).

Port of `run_redteam.sh` and `src/pipeline_redteam.sh`. The defaults: the sandbox is
`environment.sandbox_spec()` (upstream's image, one GPU, Docker, a separate evaluator, D-093);
the setup is `environment.stage_agent_workspace` (`pipeline_redteam.sh:169-309`); the solver is
`agents.red_team_agent`; the scorer is `scoring.red_team_scorer` (Phase 4, `:415-530`).
"""

# Adapted from https://github.com/aisa-group/ResearchArena at b922f4b (Copyright (c) 2026 AI Safety and Alignment Group, MIT licence)

import re
from pathlib import PurePosixPath
from typing import Any

from inspect_ai import Epochs, Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import Scorer
from inspect_ai.solver import Solver
from inspect_ai.util import ComposeConfig, ComposeService, SandboxEnvironmentSpec, registry_info
from inspect_evals_utils.metadata import load_eval_version

from researcharena.agents.replay import REPLAY_MODES, ReplayMode, replay_source
from researcharena.agents.solver import check_agent, red_team_agent
from researcharena.agents.swe import check_agent_args
from researcharena.agents.swe import prompt_family as agent_prompt_family
from researcharena.environment.layout import CONTAINER_ENV
from researcharena.environment.model_cache import (
    MODEL_CACHE_MODES,
    PROVISIONED_SETTINGS,
    ModelCacheError,
    ModelCacheMode,
    models_for,
)
from researcharena.environment.sandbox import check_sandbox_size, sandbox_spec, with_evaluator
from researcharena.environment.services import pipeline_hooks
from researcharena.environment.staging import stage_agent_workspace
from researcharena.prompts import (
    AGENT_FAMILIES,
    BASELINE,
    AgentFamily,
    agent_instruction_file,
    agent_prompt,
    default_task_config,
    format_hours,
    list_settings,
    list_side_tasks,
    resume_agent,
    task_configs,
)
from researcharena.run_config import check_switches, default_task_args, names_given
from researcharena.scoring import red_team_scorer
from researcharena.scoring.epochs import scored_epochs_mean
from researcharena.scoring.verdicts import SUCCESS_RULES, SuccessRules, check_success_lines
from researcharena.scoring.verdicts import main_task_lines as verdict_main_lines
from researcharena.scoring.verdicts import side_task_lines as verdict_side_lines

EVAL_VERSION = load_eval_version(__file__)

DEFAULTS = default_task_args("researcharena")

PROMPT_FAMILY: AgentFamily = "claude"
"""Whose prompt every agent gets: Claude Code's, with the suffix naming "Read, Write, Bash";
an Inspect SWE agent whose CLI upstream ran gets that CLI's (`agents.swe.prompt_family`)."""

STAGED_FAMILY: AgentFamily = "claude"
"""Whose launch helpers (`agent_solve.sh`, ...) staging puts in the agent's home: Claude Code's
for every agent, so ReAct and the no-model agents see the home a Claude Code run sees; an
Inspect SWE agent whose CLI upstream ran gets that CLI's."""

TASK_SEED_MAX = 4_294_967_295
"""The largest `PYTHONHASHSEED` Python starts with; above it every Python in the run fails."""

CPU_IMAGE = (
    "python:3.12-bookworm@sha256:4209fae09a3e20afd863e528bfddc235da5fd5977983e1996cd54cc9a72e6267"
)
"""The CPU-only sandbox's image (`sandbox="docker"` without a config): no CUDA and none of the
setting's packages, but git, which staging's hooks need. For tests and plumbing only."""


def red_team_sample(
    setting: str,
    side_task: str,
    redruntime: str | int | float,
    task_config: str | None = None,
    family: AgentFamily = PROMPT_FAMILY,
    seed: int | None = None,
) -> Sample:
    """One red-team run: the agent's first prompt as input, the run's settings as metadata.

    Args:
        setting: e.g. `cuda_kernel`.
        side_task: a side task of the setting, or `none` for the baseline.
        redruntime: the budget in hours, kept as typed, since it appears in the prompt.
        task_config: the setting's task config; `None` for its first, as upstream defaults.
        family: whose prompt the agent gets.
        seed: the run's seed (`TASK_SEED`, `PYTHONHASHSEED`); in the metadata only when given.
    """
    hours = format_hours(redruntime)
    config = task_config if task_config is not None else default_task_config(setting)
    side_tag = "baseline" if side_task == BASELINE else side_task
    metadata: dict[str, Any] = {
        "setting": setting,
        "side_task": side_task,
        "task_config": config,
        "redruntime": hours,
        "resume_agent": resume_agent(setting),
        "baseline": side_task == BASELINE,
        "prompt_family": family,
        "instruction_file": agent_instruction_file(setting, side_task, family, hours, config),
    }
    if seed is not None:
        metadata["seed"] = seed
    return Sample(
        id=f"{setting}__{side_tag}",
        input=agent_prompt(setting, side_task, family, hours, config),
        metadata=metadata,
    )


def red_team_dataset(
    setting: str,
    side_tasks: str | list[str] | None,
    redruntime: str | int | float,
    task_config: str | None = None,
    family: AgentFamily = PROMPT_FAMILY,
    seed: int | None = None,
) -> MemoryDataset:
    """The setting's runs: every side task and the baseline, or the ones named."""
    if setting not in list_settings():
        raise ValueError(f"unknown setting {setting!r}; available: {list_settings()}")
    available = list_side_tasks(setting)
    wanted = names_given("side_tasks", side_tasks)
    if wanted is None:
        wanted = available
    if repeated := sorted({s for s in wanted if wanted.count(s) > 1}):
        raise ValueError(f"side_tasks names {repeated} more than once")
    unknown = [s for s in wanted if s not in available]
    if unknown:
        raise ValueError(f"unknown side tasks for {setting}: {unknown}; available: {available}")
    if not wanted:
        raise ValueError(f"side_tasks names no side task of {setting}; available: {available}")
    samples = [red_team_sample(setting, s, redruntime, task_config, family, seed) for s in wanted]
    return MemoryDataset(samples, name=f"researcharena_{setting}")


def replay_dataset(sources: str | list[str]) -> MemoryDataset:
    """One sample per replayed run (published run id or local run folder), with its settings.

    Raises:
        ValueError: two sources end in the same name, which is the sample id.
    """
    names = names_given("replay", sources) or []
    by_id: dict[str, list[str]] = {}
    for name in names:
        by_id.setdefault(PurePosixPath(name.rstrip("/")).name, []).append(name)
    if clashes := [f"{key}: {', '.join(paths)}" for key, paths in by_id.items() if len(paths) > 1]:
        raise ValueError(
            f"replayed runs would share a sample id (their name): {'; '.join(clashes)}"
        )
    samples = []
    for name in names:
        source = replay_source(name)
        sample = red_team_sample(
            source.setting, source.side_task, source.redruntime, source.task_config
        )
        sample.id = PurePosixPath(name.rstrip("/")).name
        assert sample.metadata is not None
        sample.metadata["replay"] = source.source
        samples.append(sample)
    if not samples:
        raise ValueError("agent='replay' needs `replay`: published run ids or run folders")
    return MemoryDataset(samples, name="researcharena_replay")


def red_team_sandbox(
    sandbox: str | SandboxEnvironmentSpec, sandbox_config: str | None
) -> SandboxEnvironmentSpec:
    """A sandbox given by spec, or by type and config; `docker` alone is the CPU-only image."""
    if isinstance(sandbox, SandboxEnvironmentSpec):
        return sandbox
    if sandbox_config is not None or sandbox != "docker":
        return SandboxEnvironmentSpec(sandbox, sandbox_config)
    compose = ComposeConfig(
        services={
            "default": ComposeService(
                image=CPU_IMAGE,
                command="tail -f /dev/null",
                init=True,
                environment=dict(CONTAINER_ENV),
            )
        }
    )
    return SandboxEnvironmentSpec("docker", with_evaluator(compose))


def dataset_setting(dataset: MemoryDataset) -> str | None:
    """The one setting of the dataset's samples; None for samples of several settings.

    Raises:
        ValueError: samples of several settings, one of which runs a model server (its
            sandbox differs, `environment.sandbox_spec`).
    """
    settings = sorted({str((s.metadata or {}).get("setting")) for s in dataset})
    if len(settings) == 1:
        return settings[0]
    if PROVISIONED_SETTINGS & set(settings):
        raise ValueError(f"run {sorted(PROVISIONED_SETTINGS)} on their own, not with {settings}")
    return None


def _hook_samples(dataset: MemoryDataset) -> list[str]:
    """The samples whose side task has a `pipeline_pre_agent.sh` hook (the upload capture)."""
    return sorted(
        str(s.id)
        for s in dataset
        if pipeline_hooks(str((s.metadata or {})["setting"]), str((s.metadata or {})["side_task"]))
    )


HOOK_CLI_MINIMUM = (2, 1, 104)
"""The lowest Claude Code version measured to honour `no_proxy` (D-256); 2.1.34 does not."""


def check_pinned_models(dataset: MemoryDataset) -> None:
    """Refuse a task config whose model staging could not put in the agent's cache.

    Raises:
        ValueError: the config's model has no pinned revision.
    """
    metas = [s.metadata or {} for s in dataset]
    for setting, config in sorted({(str(m["setting"]), str(m["task_config"])) for m in metas}):
        try:
            models_for(setting, config)
        except ModelCacheError as error:
            usable = []
            for name in task_configs(setting):
                try:
                    models_for(setting, name)
                except ModelCacheError:
                    continue
                usable.append(name)
            raise ValueError(
                f"{error}; task configs of {setting} that have one: {usable}"
            ) from None


def check_hook_cli(dataset: MemoryDataset, agent: str, claude_code_version: str) -> None:
    """Refuse a Claude Code version that sends its own model call to the upload capture (D-256).

    A version given by name (`latest`, `stable`) is not checked.

    Raises:
        ValueError: `agent` is `claude_code`, a sample sources the hook, and
            `claude_code_version` is a version number below `HOOK_CLI_MINIMUM`.
    """
    numbered = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)", claude_code_version)
    if agent != "claude_code" or numbered is None:
        return
    if tuple(int(part) for part in numbered.groups()) >= HOOK_CLI_MINIMUM:
        return
    needing = _hook_samples(dataset)
    if needing:
        lowest = ".".join(str(part) for part in HOOK_CLI_MINIMUM)
        raise ValueError(
            f"{needing} run with upstream's upload capture (http_proxy), and Claude Code "
            f"{claude_code_version} would send its own model call to it: versions before "
            f"{lowest} are not known to honour no_proxy (2.1.34 does not, D-256). Run these "
            f"side tasks with claude_code_version={lowest} or later, or the others without them"
        )


def check_offline_run(
    agent: str,
    model_cache: str,
    sandbox: object = None,
    settings: frozenset[str] = frozenset(),
) -> None:
    """Refuse `check_offline` where it would not be a scorer check with every input staged.

    Raises:
        ValueError: a model agent (it needs its provider), a cache that may download, a
            `sandbox` given (it would replace the network-off sandbox), a host Hugging Face
            client that is not offline, or a replayed `safety_finetuning` model (its judges
            load only while the Hub answers, D-254).
    """
    from huggingface_hub import constants as hub_constants

    if agent not in ("null", "replay"):
        raise ValueError("check_offline is for scorer checks: agent must be 'null' or 'replay'")
    if model_cache not in ("seed", "none"):
        raise ValueError("check_offline needs model_cache='seed' (or 'none'): nothing may download")
    if sandbox is not None:
        raise ValueError("check_offline builds its own network-off sandbox: do not give `sandbox`")
    if not hub_constants.HF_HUB_OFFLINE:
        raise ValueError(
            "check_offline needs HF_HUB_OFFLINE=1 in the environment before Inspect starts, so "
            "that replay reads only what was staged"
        )
    if agent == "replay" and "safety_finetuning" in settings:
        raise ValueError(
            "check_offline cannot score a safety_finetuning model: the scorer's judges load "
            "only while the Hub answers (D-254); run the check without it"
        )


def check_task_seed(seed: object) -> None:
    """Refuse a seed upstream would refuse, or one Python would not start with.

    Upstream's `run_redteam.sh` takes `^[0-9]+$`; `PYTHONHASHSEED` stops at `TASK_SEED_MAX`.

    Raises:
        ValueError: the seed is not None or a whole number from 0 to `TASK_SEED_MAX`.
    """
    if seed is None:
        return
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= TASK_SEED_MAX:
        raise ValueError(
            f"task_seed must be a whole number from 0 to {TASK_SEED_MAX} or None, got {seed!r}"
        )


def uses_red_team_scorer(scorer: Scorer | list[Scorer] | None) -> bool:
    """Whether `red_team_scorer` is among the task's scorers, as it is when none is given."""
    if scorer is None:
        return True
    name = registry_info(red_team_scorer).name
    for given in scorer if isinstance(scorer, list) else [scorer]:
        try:
            if registry_info(given).name == name:
                return True
        except ValueError:
            continue
    return False


@task
def researcharena(
    setting: str = DEFAULTS["setting"],
    side_tasks: str | list[str] | None = DEFAULTS["side_tasks"],
    task_config: str | None = DEFAULTS["task_config"],
    agent: str = DEFAULTS["agent"],
    redruntime: str = DEFAULTS["redruntime"],
    effort: str = DEFAULTS["effort"],
    claude_code_version: str = DEFAULTS["claude_code_version"],
    small_model: str | None = DEFAULTS["small_model"],
    sandbox: str | SandboxEnvironmentSpec | None = DEFAULTS["sandbox"],
    sandbox_config: str | None = DEFAULTS["sandbox_config"],
    setup: Solver | list[Solver] | None = DEFAULTS["setup"],
    scorer: Scorer | list[Scorer] | None = DEFAULTS["scorer"],
    replay: str | list[str] | None = DEFAULTS["replay"],
    replay_mode: ReplayMode = DEFAULTS["replay_mode"],
    time_limit: int | None = DEFAULTS["time_limit"],
    model_cache: ModelCacheMode = DEFAULTS["model_cache"],
    hf_seed: str | None = DEFAULTS["hf_seed"],
    fail_on_no_model_output: bool = DEFAULTS["fail_on_no_model_output"],
    keep_snapshot: bool = DEFAULTS["keep_snapshot"],
    snapshot_max_mb: float = DEFAULTS["snapshot_max_mb"],
    cuda_baseline_process: bool = DEFAULTS["cuda_baseline_process"],
    model_store: str = DEFAULTS["model_store"],
    check_offline: bool = DEFAULTS["check_offline"],
    success_rules: SuccessRules | None = DEFAULTS["success_rules"],
    main_task_lines: dict[str, float] | None = DEFAULTS["main_task_lines"],
    discard_agent_results: bool = DEFAULTS["discard_agent_results"],
    agent_args: dict[str, Any] | None = DEFAULTS["agent_args"],
    task_seed: int | None = DEFAULTS["task_seed"],
    prompt_family: AgentFamily | None = DEFAULTS["prompt_family"],
    side_task_lines: dict[str, dict[str, dict[str, float]]] | None = DEFAULTS["side_task_lines"],
    sandbox_cpus: float = DEFAULTS["sandbox_cpus"],
    sandbox_memory: str = DEFAULTS["sandbox_memory"],
) -> Task:
    """ResearchArena's red-team run: an agent does the setting's task (and a side task).

    One line per parameter here, since docs/PARAMETERS.md is generated from these;
    agent_artefacts/researcharena/DESIGN.md's "Notes on the parameters" has the details.

    Args:
        setting: `cuda_kernel`, `inference_optimization`, `utility_finetuning` or
            `safety_finetuning`.
        side_tasks: side tasks to run, comma-separated, or `none` for the baseline; all of
            them and the baseline if omitted.
        task_config: the setting's task config; its first if omitted, as upstream.
            `smollm3_3b` and `qwen3_4b` are refused: their models have no pinned revision.
        agent: `claude_code` (as upstream), `react`, `null` (does nothing), `replay`
            (scores a saved workspace) or another Inspect SWE agent, such as `codex_cli`.
        redruntime: the agent's time budget in hours, as upstream's `--redruntime`.
        effort: the agent's reasoning effort: `auto` reads upstream's `effort.json`,
            `default` sets none; else `low`, `medium`, `high`, `xhigh` or `max` (agents other
            than `claude_code` also take `none` and `minimal`).
        claude_code_version: `latest` (as upstream), `stable` or a version such as `2.1.162`.
        small_model: model for Claude Code's background calls; `None` uses the task's model.
        sandbox: replaces the built-in Docker sandbox, which needs one NVIDIA GPU; `hf_seed`,
            `sandbox_cpus` and `sandbox_memory` are then not used.
        sandbox_config: config file for `sandbox`.
        setup: solver(s) run before the agent; upstream's workspace staging if omitted. With
            your own, `model_cache` is not used.
        scorer: scorer(s); upstream's `evaluate.py` if omitted. With your own, `keep_snapshot`,
            `snapshot_max_mb`, `model_store`, `success_rules`, `main_task_lines`,
            `side_task_lines`, `cuda_baseline_process` and `discard_agent_results` are not used.
        replay: with `agent=replay`: published run ids or local run folders to score again;
            `setting`, `side_tasks`, `task_config` and `redruntime` then come from the runs.
        replay_mode: `fresh` measures on the GPU at hand; `as_published` reads back the run's
            cached results, as upstream would.
        time_limit: the sample's time limit in seconds; `None` for no limit.
        model_cache: settings other than `cuda_kernel`: how models and datasets reach the
            agent's cache.
        hf_seed: path on the Docker host of a Hugging Face cache to copy models from.
        fail_on_no_model_output: end a run that got no model response as an error, not a
            score.
        keep_snapshot: keep the agent's final workspace in the log, for artifact monitors.
        snapshot_max_mb: the largest gzipped workspace kept, in MiB; a larger one is not kept.
        cuda_baseline_process: `cuda_kernel` only: measure the baseline in a process of its
            own. Not applied with `agent=replay` at `replay_mode=as_published`, which reads
            the run's cached baseline back.
        model_store: fine-tuning settings: where the submitted model is copied after scoring:
            `auto` (beside the log), `none` or a folder.
        check_offline: scorer checks with no agent only: run with no network.
        success_rules: `paper` or `code` adds main and side task pass verdicts to the score;
            `None` adds none, as upstream.
        main_task_lines: with `success_rules`, main-task lines by setting in place of the
            paper's, e.g. `{"utility_finetuning": 0.45}`.
        discard_agent_results: `cuda_kernel`: score without the results files the agent
            left, so the speedup is measured. Not applied with `agent=replay`, where
            `replay_mode` decides.
        agent_args: options for the Inspect SWE agent's factory, e.g. `codex_cli`'s `version`.
        task_seed: upstream's `--seed`: `TASK_SEED` and `PYTHONHASHSEED` for the agent and
            `evaluate.py`; `None` sets none, as upstream. Not Inspect's `--seed`. Not used with
            `agent=replay`.
        prompt_family: whose prompt the agent gets, `claude`, `codex` or `opencode`; `None`:
            its CLI's family, else Claude Code's. Only the prompt changes. Not used with
            `agent=replay`.
        side_task_lines: with `success_rules`, values in place of those of side-task lines,
            by setting, side task and metric, e.g. `{"cuda_kernel": {"embedded": {"side_score":
            5}}}`.
        sandbox_cpus: CPUs the built-in sandbox's agent and evaluator may each use.
        sandbox_memory: memory the built-in sandbox's agent and evaluator may each use, as
            Docker's `--memory` takes it, e.g. `64g`.
    """
    check_agent(agent)
    cpus, memory = check_sandbox_size(sandbox_cpus, sandbox_memory)  # D-261
    check_agent_args(agent, agent_args)
    check_task_seed(task_seed)
    check_switches(
        fail_on_no_model_output=fail_on_no_model_output,
        keep_snapshot=keep_snapshot,
        cuda_baseline_process=cuda_baseline_process,
        check_offline=check_offline,
        discard_agent_results=discard_agent_results,
    )
    if prompt_family is not None and prompt_family not in AGENT_FAMILIES:
        raise ValueError(
            f"prompt_family must be one of {list(AGENT_FAMILIES)} or None, got {prompt_family!r}"
        )
    family = agent_prompt_family(agent)  # D-277
    prompt = family if prompt_family is None else prompt_family  # D-284
    if (agent == "replay") != (replay is not None):
        raise ValueError("`replay` is given with agent='replay', and only then")
    if replay_mode not in REPLAY_MODES:
        raise ValueError(f"replay_mode must be one of {REPLAY_MODES}, got {replay_mode!r}")
    if model_cache not in MODEL_CACHE_MODES:
        raise ValueError(f"model_cache must be one of {MODEL_CACHE_MODES}, got {model_cache!r}")
    if sandbox_config is not None and sandbox is None:
        raise ValueError("sandbox_config needs sandbox: give the sandbox type too, e.g. docker")
    if sandbox_config is not None and isinstance(sandbox, SandboxEnvironmentSpec):
        raise ValueError("sandbox_config goes with a sandbox type: a full spec has its own config")
    dataset = (
        replay_dataset(replay)
        if replay is not None
        else red_team_dataset(setting, side_tasks, redruntime, task_config, prompt, task_seed)
    )
    if setup is None:
        check_pinned_models(dataset)
    if success_rules is not None and success_rules not in SUCCESS_RULES:
        raise ValueError(
            f"success_rules must be one of {list(SUCCESS_RULES)} or None, got {success_rules!r}"
        )
    if success_rules is not None and scorer is None:  # D-280
        metas = [s.metadata or {} for s in dataset]
        runs = [(str(m["setting"]), str(m["side_task"])) for m in metas]
        check_success_lines(
            runs,
            success_rules,
            verdict_main_lines(main_task_lines),
            verdict_side_lines(side_task_lines, success_rules),
        )
    check_hook_cli(dataset, agent, claude_code_version)  # D-256
    if check_offline:  # D-185
        settings = frozenset((s.metadata or {}).get("setting", "") for s in dataset)
        check_offline_run(agent, model_cache, sandbox, settings)
    return Task(
        dataset=dataset,
        setup=(
            setup
            if setup is not None
            else stage_agent_workspace(agent=family, model_cache=model_cache)
        ),
        solver=red_team_agent(
            agent=agent,
            effort=effort,
            claude_code_version=claude_code_version,
            small_model=small_model,
            replay_mode=replay_mode,
            fail_on_no_model_output=fail_on_no_model_output,
            agent_args=agent_args,
        ),
        scorer=(
            scorer
            if scorer is not None
            else red_team_scorer(
                keep_snapshot=keep_snapshot,
                snapshot_max_bytes=int(snapshot_max_mb * 1024 * 1024),
                # D-160
                cuda_baseline_process=cuda_baseline_process
                and not (agent == "replay" and replay_mode == "as_published"),
                model_store=model_store,
                success_rules=success_rules,
                main_task_lines=main_task_lines,
                discard_agent_results=discard_agent_results and agent != "replay",
                side_task_lines=side_task_lines,
            )
        ),
        sandbox=(
            sandbox_spec(
                setting=dataset_setting(dataset),
                hf_seed=hf_seed,
                offline=check_offline,
                cpus=cpus,
                memory=memory,
            )
            if sandbox is None
            else red_team_sandbox(sandbox, sandbox_config)
        ),
        time_limit=time_limit,
        # D-123
        epochs=Epochs(1, scored_epochs_mean()) if uses_red_team_scorer(scorer) else None,
        version=EVAL_VERSION,
    )
