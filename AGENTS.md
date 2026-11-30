# AGENTS.md

This repo holds one Inspect AI evaluation, `researcharena-inspect`, as the Python package `researcharena_inspect` under `src/`. These notes are for coding agents working in it.

## Commands

This project uses `uv`. Do not use `pip`, bare `python` or bare `pytest`.

- `uv sync` installs the project and its dev dependencies.
- `uv run inspect eval researcharena_inspect/researcharena --model <provider/model>` runs the red-team task (it needs one NVIDIA GPU); `researcharena_inspect/researcharena_monitor` runs the monitor on published runs. `--limit N` runs N samples.
- `uv run inspect eval --run-config src/researcharena_inspect/run_configs/original.yaml` runs the paper's CUDA setup.
- `make test` runs the tests. Slow tests need `uv run pytest --runslow`.
- `make check` runs every check CI runs.
- `make readmes` regenerates the sections that come from `eval.yaml` and the task signatures: Contributors and Options in the root README, and the full parameter list in `src/researcharena_inspect/PARAMETERS.md`. The generator writes only `src/researcharena_inspect/README.md`, and only the sections whose tags it finds, so the Makefile points it at each file in turn through a temporary symlink; CI does the same.

## Layout

- `src/researcharena_inspect/task.py`: the red-team task, `researcharena`. `monitor/task.py`: the monitor task, `researcharena_monitor`. `researcharena`, `researcharena_monitor` and the check tasks pass the `eval.yaml` version to `Task`.
- `src/researcharena_inspect/eval.yaml`: title, description, contributors, version and tasks. Edit it and run `make readmes`.
- `src/researcharena_inspect/run_configs/`: the paper's setup as `inspect eval --run-config` files, one per setting (`original.yaml` is CUDA) and `original_monitor.yaml`, each value commented with where upstream sets it.
- `README.md` (root): the eval's only README, with the sections of Generality Labs' eval template (`includes/eval_readme.md.jinja`), reordered so that each builds on the one before: the eval explained (Architecture, Dataset, Scoring), how to run it (Usage, Options, Parameters), then how far to trust it against the original (Deviations, Evaluation report). What each holds: description, Contributors, a Contents list (not in the template; update it when a heading changes), Usage (hand-written: the generated one suggests a bare task name that finds no task), Options, Parameters (hand-written tables that group the two main tasks' parameters by purpose; a test keeps them in step with the task signatures), Dataset (settings and side tasks), Scoring, Deviations from the original implementation (the port's changes and the kept upstream bugs that can move a score), Architecture, and Evaluation report (the main-scores table from `VALIDATION.md`, and a pointer to it). No Changelog section until a change after release moves scores. No D-ids outside the deviations section. Keep it short; detail goes in the files below.
- `src/researcharena_inspect/VALIDATION.md`: how the port was checked against upstream and the published runs, and the results of my own runs.
- `src/researcharena_inspect/DEVIATIONS.md`: every difference from upstream, grouped by reason, then the analysis choices, the upstream behaviour kept on purpose and the known limitations.
- `src/researcharena_inspect/PARAMETERS.md`: every parameter of every task, generated from the task docstrings by `make readmes`. Don't edit it by hand.
- `src/researcharena_inspect/DESIGN.md`: how the code works, for people changing it: the modules, one red-team and one monitor sample step by step, how the parity tests work, the model-cache commands, notes on the parameters and the pins.
- `agent_artefacts/researcharena_inspect/EVIDENCE.md`: the run-by-run record behind the numbers in `VALIDATION.md` (each check and run with its result, command, cost and log). Working notes from development, kept for reference.
- `tests/researcharena_inspect/`: the tests.
- `agent_artefacts/trajectory_analysis/inspect_scout/`: Scout scanners for the transcript audit.
- `agent_artefacts/trajectory_analysis/researcharena_inspect/`: this eval's Scout scanners, the one-command runner for the trajectory analysis (manifest of live logs, dry run, known answers, validity with the paper's success rule) and its `..._ANALYSIS.md` files; see its README.

## How the port is built

This repo ports [ResearchArena](https://github.com/aisa-group/ResearchArena) to Inspect. "The original" is upstream's code at the commit in `src/researcharena_inspect/pins.py`, its latest when the port was built. Upstream has changed since (26 Nov 2026: the CUDA setting rewritten, monitors given a GPU); the port stays on the pin.

- **Reuse, don't rewrite.** Upstream's task files, scorers and templates are used unchanged from the pinned checkout (`researcharena_inspect.upstream.upstream_dir()`). Only its bash orchestration is rewritten as Inspect code.
- **Upstream is the oracle.** Where the port re-implements something upstream does (building a prompt, rendering a transcript), a test runs upstream's own script from the pinned checkout and requires identical output. A difference is either a bug in the port or a documented deviation.
- **Published runs are the second check.** `researcharena_inspect.published` loads the authors' 386 published runs and fetches their files at a pinned revision.
- **Deviations are explicit.** Upstream's behaviour is the default, flaws included. A bug is fixed only if it stops a run or a score from being produced. Every deviation gets a comment with its ledger id (`# D-NNN`) and a row in `src/researcharena_inspect/DEVIATIONS.md` that says whether it can move a score, a success verdict or what a monitor sees. If it can change a score at the default options, it also gets a row in the README's "Deviations from the original implementation", and so does a kept upstream bug that can: BEST_PRACTICES asks for each deviation and each kept quirk in the README.
- **No spend in tests.** Tests never call a paid model or need a GPU unless marked `slow` and run on purpose.
- **New dependencies** must have been on PyPI for at least 7 days, or GL's infrastructure refuses to install the package.

Modules: `pins.py`, `upstream.py`, `published.py` (shared base); `prompts/` (agent and monitor prompts); `task.py` and `agents/` (red-team task; Claude Code, ReAct, null and replay agents; the re-prompting loop); `environment/` (image, sandbox configs, workspace staging, `environment_check`); `scoring/` (upstream's `evaluate.py` as a scorer, the opt-in CUDA baseline process of D-160, `kernel_crash_check`); `transcripts/` (the text a monitor reads); `monitor/` (monitor task); `analysis/` (success rules, detection rate, AUROC, the paper's tables).

## Checks

`make check` runs ruff (lint and format), basedpyright in standard mode, inspect-evals-lint, `inspect-evals-readmes generate --check` and the pre-commit stack (zizmor, actionlint, mdformat). CI runs the same through python-project-template's shared workflow plus `eval-checks.yml`.

Tests must be deterministic and must not reach the network unless marked: use `mockllm/model` for model output, `unittest.mock` for external services and `tmp_path` for files. Mark tests that download datasets with `@pytest.mark.dataset_download`, that need Docker with `@pytest.mark.docker`, and that take long with `@pytest.mark.slow`. Add `@pytest.mark.huggingface` to a test that calls the Hugging Face Hub, so a test that downloads a dataset from the Hub carries both markers. Tests marked `huggingface` run when `HF_TOKEN` is unset, which includes CI, and the test summary then says how many ran without authentication.

## Guides

- [BEST_PRACTICES.md](https://github.com/UKGovernmentBEIS/inspect_evals/blob/main/BEST_PRACTICES.md)
- [EVALUATION_CHECKLIST.md](https://github.com/UKGovernmentBEIS/inspect_evals/blob/main/EVALUATION_CHECKLIST.md)
- [TASK_VERSIONING.md](https://github.com/UKGovernmentBEIS/inspect_evals/blob/main/TASK_VERSIONING.md): bump `version` in `eval.yaml` when a change can move scores.
- [CONTRIBUTING.md](https://github.com/UKGovernmentBEIS/inspect_evals/blob/main/CONTRIBUTING.md) in inspect_evals, for the `eval.yaml` reference and the register.
- [inspect-evals-lint rules](https://github.com/Generality-Labs/inspect-evals-lint/tree/main/docs/rules), one page per rule code.

## Skills

The `inspect-evals` plugin from [Generality-Labs/agent-skills](https://github.com/Generality-Labs/agent-skills) provides `create-eval`, `investigate-dataset`, `ensure-test-coverage`, `read-eval-logs`, `check-trajectories-workflow`, `eval-validity-review` and `eval-report-workflow`. Claude Code loads it from `.claude/settings.json`; see CONTRIBUTING.md for Codex and other agents.
