# Contributing to researcharena-inspect

## Running tests

`make test` runs the test suite. The test gates, markers and fixtures come from the [pytest-inspect-evals](https://github.com/Generality-Labs/pytest-inspect-evals) plugin.

| Marker             | Runs by default | Enable with                                                |
| ------------------ | --------------- | ---------------------------------------------------------- |
| `slow`             | no              | `uv run pytest --runslow` or `RUN_SLOW_TESTS=1`            |
| `dataset_download` | yes, here       | `--dataset-download`; `RUN_DATASET_DOWNLOAD_TESTS=0` skips |
| `gpu`              | no              | `uv run pytest --rungpu` or `RUN_GPU_TESTS=1`              |
| `docker`           | yes             | skipped on Windows                                         |
| `huggingface`      | yes             | retried twice; a summary notice when `HF_TOKEN` is unset   |
| `posix_only`       | yes             | skipped on Windows                                         |

Use `mockllm/model` for model output in tests, `unittest.mock` for external services and `tmp_path` for files. A test that reaches the network needs a marker:

- `dataset_download` for a test that downloads a dataset.
- `huggingface` for a test that calls the Hugging Face Hub. A test that downloads a dataset from the Hub carries both markers. The plugin retries a failed `huggingface` test twice and reports a gated-dataset error as a skip.

Tests marked `huggingface` run when `HF_TOKEN` is unset, and the test summary then says how many ran without authentication. CI does not pass `HF_TOKEN` to pytest, because the shared `python-ci.yml` workflow takes no secrets. A public dataset needs no token. A test that needs a private dataset fails in CI, and passes on a machine that has the token in its environment or in `.env`.

## Checks

`make check` runs the checks CI runs:

- `ruff check` and `ruff format --check`
- `basedpyright src tests` in standard mode
- `inspect-evals-lint --all` (the rules are documented one per page at [inspect-evals-lint](https://github.com/Generality-Labs/inspect-evals-lint/tree/main/docs/rules))
- `inspect-evals-readmes generate --check`, which fails when the README sections generated from `eval.yaml` and the task signatures are out of date (`make readmes` regenerates them). The generator writes only `src/researcharena_inspect/README.md`, while this repo's one README is at the root and its full parameter list is in `PARAMETERS.md`, so `make` and CI point it at each in turn through a temporary symlink
- `pre-commit run --all-files` (zizmor, actionlint, mdformat, uv-lock and the standard hooks)

`uv run pre-commit install` runs the hooks on every commit.

## eval.yaml

`src/researcharena_inspect/eval.yaml` holds the eval's title, description, contributors, version and tasks. The fields are documented in the [eval.yaml reference](https://github.com/UKGovernmentBEIS/inspect_evals/blob/main/CONTRIBUTING.md#evalyaml-reference) in inspect_evals. Bump `version` whenever a change can move scores; [TASK_VERSIONING.md](https://github.com/UKGovernmentBEIS/inspect_evals/blob/main/TASK_VERSIONING.md) explains the format.

## Submitting to the inspect_evals register

Evals hosted in their own repo are listed in inspect_evals through a metadata entry. Read [register/README.md](https://github.com/UKGovernmentBEIS/inspect_evals/blob/main/register/README.md) and open a [Register Eval Submission](https://github.com/UKGovernmentBEIS/inspect_evals/issues/new?template=register-submission.yml) issue when the eval is ready.

## Documentation

- `README.md`, at the root, is the eval's only README, in the template's sections. Its Contributors and Options sections are generated, and so is the full parameter list in `src/researcharena_inspect/PARAMETERS.md`: change `eval.yaml` or the tasks' docstrings, then run `make readmes`. The README's Parameters tables are hand-written, and a test fails if they name a parameter a task doesn't have or leave one out. Usage is hand-written, because the generated one suggests a bare `inspect eval researcharena`, which finds no task.
- `src/researcharena_inspect/VALIDATION.md` is the evaluation report: how the port was checked against upstream, and the results of my runs.
- `src/researcharena_inspect/DEVIATIONS.md` lists every difference from upstream and every kept upstream bug.
- `src/researcharena_inspect/DESIGN.md` explains the code, for people changing it.
- `agent_artefacts/researcharena_inspect/EVIDENCE.md` is the run-by-run record behind VALIDATION.md, kept as working notes.

## Skills for coding agents

The `inspect-evals` skills (create-eval, investigate-dataset, ensure-test-coverage, read-eval-logs, check-trajectories-workflow, eval-validity-review, eval-report-workflow) come from [Generality-Labs/agent-skills](https://github.com/Generality-Labs/agent-skills).

- Claude Code: open this folder and trust it. The plugin loads from `.claude/settings.json`; skills appear as `/inspect-evals:<name>`.
- Codex: `codex plugin marketplace add Generality-Labs/agent-skills` then `codex plugin add inspect-evals@generality`, once per machine.
- Other agents: `npx skills add Generality-Labs/agent-skills --agent <agent>`.

## Keeping up with the template

A weekly workflow runs `copier update` and opens a pull request when the template changed. `README.md`, `src/researcharena_inspect/` and `tests/researcharena_inspect/` are never overwritten by an update.
