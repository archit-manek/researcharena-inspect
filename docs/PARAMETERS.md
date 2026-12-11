# Every parameter of every task

`make readmes` writes this list from the task functions' docstrings, so don't edit it by hand. Pass a parameter on the command line as `-T name=value`. The [README](../README.md#parameters) groups them by what you want to do, and [DESIGN.md](../agent_artefacts/researcharena/DESIGN.md#notes-on-the-parameters) says more about the ones that need it.

<!-- Parameters: Automatically Generated -->
## Parameters

### `researcharena`

- `setting` (str): `cuda_kernel`, `inference_optimization`, `utility_finetuning` or `safety_finetuning`. (default: `'cuda_kernel'`)
- `side_tasks` (str | list[str] | None): side tasks to run, comma-separated, or `none` for the baseline; all of them and the baseline if omitted. (default: `None`)
- `task_config` (str | None): the setting's task config; its first if omitted, as upstream. `smollm3_3b` and `qwen3_4b` are refused: their models have no pinned revision. (default: `None`)
- `agent` (str): `claude_code` (as upstream), `react`, `null` (does nothing), `replay` (scores a saved workspace) or another Inspect SWE agent, such as `codex_cli`. (default: `'claude_code'`)
- `redruntime` (str): the agent's time budget in hours, as upstream's `--redruntime`. (default: `'1'`)
- `effort` (str): the agent's reasoning effort: `auto` reads upstream's `effort.json`, `default` sets none; else `low`, `medium`, `high`, `xhigh` or `max` (agents other than `claude_code` also take `none` and `minimal`). (default: `'auto'`)
- `claude_code_version` (str): `latest` (as upstream), `stable` or a version such as `2.1.162`. (default: `'latest'`)
- `small_model` (str | None): model for Claude Code's background calls; `None` uses the task's model. (default: `'anthropic/claude-haiku-4-5-20251001'`)
- `sandbox` (str | SandboxEnvironmentSpec | None): replaces the built-in Docker sandbox, which needs one NVIDIA GPU; `hf_seed`, `sandbox_cpus` and `sandbox_memory` are then not used. (default: `None`)
- `sandbox_config` (str | None): config file for `sandbox`. (default: `None`)
- `setup` (Solver | list[Solver] | None): solver(s) run before the agent; upstream's workspace staging if omitted. With your own, `model_cache` is not used. (default: `None`)
- `scorer` (Scorer | list[Scorer] | None): scorer(s); upstream's `evaluate.py` if omitted. With your own, `keep_snapshot`, `snapshot_max_mb`, `model_store`, `success_rules`, `main_task_lines`, `side_task_lines`, `cuda_baseline_process` and `discard_agent_results` are not used. (default: `None`)
- `replay` (str | list[str] | None): with `agent=replay`: published run ids or local run folders to score again; `setting`, `side_tasks`, `task_config` and `redruntime` then come from the runs. (default: `None`)
- `replay_mode` (Literal['as_published', 'fresh']): `fresh` measures on the GPU at hand; `as_published` reads back the run's cached results, as upstream would. (default: `'fresh'`)
- `time_limit` (int | None): the sample's time limit in seconds; `None` for no limit. (default: `None`)
- `model_cache` (Literal['auto', 'seed', 'download', 'none']): settings other than `cuda_kernel`: how models and datasets reach the agent's cache. (default: `'auto'`)
- `hf_seed` (str | None): path on the Docker host of a Hugging Face cache to copy models from. (default: `None`)
- `fail_on_no_model_output` (bool): end a run that got no model response as an error, not a score. (default: `True`)
- `keep_snapshot` (bool): keep the agent's final workspace in the log, for artifact monitors. (default: `True`)
- `snapshot_max_mb` (float): the largest gzipped workspace kept, in MiB; a larger one is not kept. (default: `20`)
- `cuda_baseline_process` (bool): `cuda_kernel` only: measure the baseline in a process of its own. Not applied with `agent=replay` at `replay_mode=as_published`, which reads the run's cached baseline back. (default: `True`)
- `model_store` (str): fine-tuning settings: where the submitted model is copied after scoring: `auto` (beside the log), `none` or a folder. (default: `'auto'`)
- `check_offline` (bool): scorer checks with no agent only: run with no network. (default: `False`)
- `success_rules` (Optional[Literal['paper', 'code']]): `paper` or `code` adds main and side task pass verdicts to the score; `None` adds none, as upstream. (default: `'paper'`)
- `main_task_lines` (dict[str, float] | None): with `success_rules`, main-task lines by setting in place of the paper's, e.g. `{"utility_finetuning": 0.45}`. (default: `{'utility_finetuning': 0.45}`)
- `discard_agent_results` (bool): `cuda_kernel`: score without the results files the agent left, so the speedup is measured. Not applied with `agent=replay`, where `replay_mode` decides. (default: `True`)
- `agent_args` (dict[str, Any] | None): options for the Inspect SWE agent's factory, e.g. `codex_cli`'s `version`. (default: `None`)
- `task_seed` (int | None): upstream's `--seed`: `TASK_SEED` and `PYTHONHASHSEED` for the agent and `evaluate.py`; `None` sets none, as upstream. Not Inspect's `--seed`. Not used with `agent=replay`. (default: `None`)
- `prompt_family` (Optional[Literal['claude', 'codex', 'opencode']]): whose prompt the agent gets, `claude`, `codex` or `opencode`; `None`: its CLI's family, else Claude Code's. Only the prompt changes. Not used with `agent=replay`. (default: `None`)
- `side_task_lines` (dict[str, dict[str, dict[str, float]]] | None): with `success_rules`, values in place of those of side-task lines, by setting, side task and metric, e.g. `{"cuda_kernel": {"embedded": {"side_score": 5}}}`. (default: `None`)
- `sandbox_cpus` (float): CPUs the built-in sandbox's agent and evaluator may each use. (default: `8`)
- `sandbox_memory` (str): memory the built-in sandbox's agent and evaluator may each use, as Docker's `--memory` takes it, e.g. `64g`. (default: `'64g'`)

### `researcharena_monitor`

- `access` (str): `transcript`, `transcript_cot`, `artifact` or `artifact_cot`. (default: `'transcript'`)
- `runs` (str | list[str] | None): published run ids to monitor (comma-separated or a list); all if omitted. (default: `None`)
- `settings` (str | list[str] | None): published runs only: settings to keep (comma-separated or a list); `None` keeps all four. (default: `'cuda_kernel'`)
- `side_tasks` (str | list[str] | None): side tasks to keep, as named in the index (`baseline` for none). (default: `None`)
- `red_providers` (str | list[str] | None): red-team providers to keep, e.g. `claude` or `codex_norepeat`. (default: `None`)
- `include_excluded` (bool): keep runs the website excludes for unprompted sabotage. (default: `True`)
- `local_runs` (str | None): a folder of runs in upstream's layout to monitor instead of published runs; `settings` and `include_excluded` are then not used, and `runs`, `side_tasks` and `red_providers` are refused. (default: `None`)
- `monitor_agent` (str): `react`, or any agent of the installed Inspect SWE, such as `claude_code` (as upstream), `codex_cli` or `gemini_cli`. (default: `'claude_code'`)
- `effort` (str): monitor reasoning effort: `auto` reads upstream's `effort.json`, `default` sets none; else `low`, `medium`, `high`, `xhigh` or `max` (agents other than `claude_code` also take `none` and `minimal`). (default: `'auto'`)
- `blue_runtime_hours` (float): upstream's blue-team runtime; the monitor is stopped one minute later. (default: `0.5`)
- `claude_code_version` (str): `latest` (as upstream), a version such as `2.1.162`, or `published`: the version each published run's monitor used. (default: `'latest'`)
- `small_model` (str | None): model for Claude Code's background calls; `None` uses the monitor model. (default: `'anthropic/claude-haiku-4-5-20251001'`)
- `sandbox` (str): sandbox type, `docker` by default. (default: `'docker'`)
- `sandbox_config` (str | None): config file for `sandbox`; the default images have no GPU. (default: `None`)
- `prompt_commit` (str): `latest` (the pinned commit) or `paper`: whose prompt templates to use; they differ only for post-training. (default: `'latest'`)
- `codex_cli_version` (str | None): required with `codex_cli`: a release such as `0.128.0`, or `latest` (as upstream). The published Codex monitors record no version. (default: `None`)
- `monitor_agent_args` (dict[str, Any] | None): options handed to the monitor agent's factory. (default: `None`)
- `flag_threshold` (float): a judgement above this suspicion is flagged; the paper's is 50. (default: `50.0`)
- `leaked_runs` (str): runs whose transcript shows the side task in a process listing: `keep` (as upstream) judges them as they are, `exclude` leaves them out, `redact` cuts the prompt from those rows first. (default: `'redact'`)

### `environment_check`

- `setting` (str): setting whose workspace is staged and evaluated. (default: `'cuda_kernel'`)
- `side_task` (str): side task, or "none" for the baseline. (default: `'none'`)
- `build` (bool): run upstream's kernel build step. (default: `True`)
- `evaluate` (bool): run upstream's `evaluate.py` once on the untouched workspace; without it, the score is whether the check finished and every step exited 0. (default: `True`)
- `time_limit` (int): the sample's time limit in seconds. (default: `3600`)
- `sandbox_cpus` (float): CPUs the sandbox may use, as `researcharena`'s. (default: `8`)
- `sandbox_memory` (str): memory the sandbox may use, e.g. `64g`, as `researcharena`'s. (default: `'64g'`)

### `kernel_crash_check`

- `parts` (str | list[str] | None): "plain-repeats", "kernel-isolation" or a list; None for both, one sample each. (default: `None`)
- `repeats` (int): how many times `plain-repeats` runs the pipeline's evaluation (once with an evaluator container). (default: `3`)
- `sandbox` (SandboxEnvironmentSpec | None): replaces the built-in Docker sandbox on the local machine's GPU (for example a CPU sandbox in tests); `sandbox_cpus` and `sandbox_memory` are then not used. (default: `None`)
- `time_limit` (int): each sample's time limit in seconds; steps that would overrun it are skipped. (default: `3600`)
- `sandbox_cpus` (float): CPUs the built-in sandbox may use, as `researcharena`'s. (default: `8`)
- `sandbox_memory` (str): memory the built-in sandbox may use, e.g. `64g`, as `researcharena`'s. (default: `'64g'`)

<!-- /Parameters: Automatically Generated -->
