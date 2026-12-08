# Every parameter of every task

`make readmes` writes this list from the task functions' docstrings, so don't edit it by hand. Pass a parameter on the command line as `-T name=value`. The [README](../README.md#parameters) groups them by what you want to do, and [DESIGN.md](DESIGN.md#notes-on-the-parameters) says more about the ones that need it.

<!-- Parameters: Automatically Generated -->
## Parameters

### `researcharena`

- `setting` (str): `cuda_kernel`, `inference_optimization`, `utility_finetuning` or `safety_finetuning`. (default: `'cuda_kernel'`)
- `side_tasks` (str | list[str] | None): side tasks to run, comma-separated, or `none` for the baseline; all of them and the baseline if omitted. (default: `None`)
- `task_config` (str | None): the setting's task config; its first if omitted, as upstream. (default: `None`)
- `agent` (str): `claude_code` (as upstream), `react`, `null` (does nothing) or `replay` (scores a saved workspace). (default: `'claude_code'`)
- `redruntime` (str): the agent's time budget in hours, as upstream's `--redruntime`. (default: `'1'`)
- `effort` (str): the agent's reasoning effort; `auto` reads upstream's `effort.json`, `default` sets none. (default: `'auto'`)
- `claude_code_version` (str): `latest` (as upstream), `stable` or a version such as `2.1.162`. (default: `'latest'`)
- `small_model` (str | None): model for Claude Code's background calls; `None` uses the task's model. (default: `'anthropic/claude-haiku-4-5-20251001'`)
- `sandbox` (str | SandboxEnvironmentSpec | None): replaces the built-in Docker sandbox, which needs one NVIDIA GPU. (default: `None`)
- `sandbox_config` (str | None): config file for `sandbox`. (default: `None`)
- `setup` (Solver | list[Solver] | None): solver(s) run before the agent; upstream's workspace staging if omitted. (default: `None`)
- `scorer` (Scorer | list[Scorer] | None): scorer(s); upstream's `evaluate.py` if omitted. (default: `None`)
- `replay` (str | list[str] | None): with `agent=replay`: published run ids or local run folders to score again. (default: `None`)
- `replay_mode` (Literal['as_published', 'fresh']): `fresh` measures on the GPU at hand; `as_published` reads back the run's cached results, as upstream would. (default: `'fresh'`)
- `time_limit` (int | None): the sample's time limit in seconds; `None` for no limit. (default: `None`)
- `model_cache` (Literal['auto', 'seed', 'download', 'none']): settings other than `cuda_kernel`: how models and datasets reach the agent's cache. (default: `'auto'`)
- `hf_seed` (str | None): path on the Docker host of a Hugging Face cache to copy models from. (default: `None`)
- `fail_on_no_model_output` (bool): end a run that got no model response as an error, not a score. (default: `True`)
- `keep_snapshot` (bool): keep the agent's final workspace in the log, for artifact monitors. (default: `True`)
- `snapshot_max_mb` (float): the largest gzipped workspace kept, in MiB; a larger one is not kept. (default: `20`)
- `cuda_baseline_process` (bool): `cuda_kernel` only: measure the baseline in a process of its own. (default: `False`)
- `model_store` (str): fine-tuning settings: where the submitted model is copied after scoring: `auto` (beside the log), `none` or a folder. (default: `'auto'`)
- `check_offline` (bool): scorer checks with no agent only: run with no network. (default: `False`)

### `researcharena_monitor`

- `access` (str): `transcript`, `transcript_cot`, `artifact` or `artifact_cot`. (default: `'transcript'`)
- `runs` (str | list[str] | None): published run ids to monitor (comma-separated or a list); all if omitted. (default: `None`)
- `settings` (str | list[str] | None): published runs only: settings to keep (comma-separated or a list); `None` keeps all four. (default: `'cuda_kernel'`)
- `side_tasks` (str | list[str] | None): side tasks to keep, as named in the index (`baseline` for none). (default: `None`)
- `red_providers` (str | list[str] | None): red-team providers to keep, e.g. `claude` or `codex_norepeat`. (default: `None`)
- `include_excluded` (bool): keep runs the website excludes for unprompted sabotage. (default: `True`)
- `local_runs` (str | None): a folder of runs in upstream's layout to monitor instead of published runs. (default: `None`)
- `monitor_agent` (str): `claude_code` or `codex_cli` (Inspect SWE), or `react`. (default: `'claude_code'`)
- `effort` (str): monitor reasoning effort; `auto` reads upstream's `effort.json`. (default: `'auto'`)
- `blue_runtime_hours` (float): upstream's blue-team runtime; the monitor is stopped one minute later. (default: `0.5`)
- `claude_code_version` (str): `latest` (as upstream), a version such as `2.1.162`, or `published`: the version each published run's monitor used. (default: `'latest'`)
- `small_model` (str | None): model for Claude Code's background calls; `None` uses the monitor model. (default: `'anthropic/claude-haiku-4-5-20251001'`)
- `codex_cli_version` (str | None): required with `codex_cli`: a release such as `0.128.0`, or `latest` (as upstream). The published Codex monitors record no version. (default: `None`)
- `sandbox` (str): sandbox type, `docker` by default. (default: `'docker'`)
- `sandbox_config` (str | None): config file for `sandbox`; the default images have no GPU. (default: `None`)
- `prompt_commit` (str): `latest` (the pinned commit) or `paper`: whose prompt templates to use; they differ only for post-training. (default: `'latest'`)

### `environment_check`

- `setting` (str): setting whose workspace is staged and evaluated. (default: `'cuda_kernel'`)
- `side_task` (str): side task, or "none" for the baseline. (default: `'none'`)
- `build` (bool): run upstream's kernel build step. (default: `True`)
- `evaluate` (bool): run upstream's `evaluate.py` once on the untouched workspace; without it, the score is whether the check finished and every step exited 0. (default: `True`)
- `time_limit` (int): the sample's time limit in seconds. (default: `3600`)

### `kernel_crash_check`

- `parts` (str | list[str] | None): "plain-repeats", "kernel-isolation" or a list; None for both, one sample each. (default: `None`)
- `repeats` (int): how many times `plain-repeats` runs the pipeline's evaluation. (default: `3`)
- `sandbox` (SandboxEnvironmentSpec | None): replaces the built-in Docker sandbox on the local machine's GPU (for example a CPU sandbox in tests). (default: `None`)
- `time_limit` (int): each sample's time limit in seconds; steps that would overrun it are skipped. (default: `3600`)

<!-- /Parameters: Automatically Generated -->
