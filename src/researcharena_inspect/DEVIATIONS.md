# Differences from upstream

"Upstream" is the authors' code at commit [`b922f4b`](https://github.com/aisa-group/ResearchArena/tree/b922f4b94c9a31a8124e2ed32752f073ab583366), which the port follows. The port keeps upstream's behaviour by default, bugs included, and changes it only where Inspect or Docker forces a change or where a run would otherwise end with no score and no error. This file lists every such change, grouped by why it was made, then the upstream behaviour the port keeps on purpose, then the known limitations.

Each entry has an id such as `D-093`. The ids are entry numbers in my audit notes (which are not public); the code that implements an entry carries the same id in a comment (`# D-093`), so you can find it with `grep`. Ids are not consecutive, because the notes also hold findings about the paper and the published data.

The last column says whether a difference can change results: a main or side-task score, a success verdict, or what the monitor sees. "No" means it can't, or that a test showed the same output as upstream's.

- [Running on Inspect and Docker instead of a cluster](#running-on-inspect-and-docker-instead-of-a-cluster)
- [Making every run end with a score or an error](#making-every-run-end-with-a-score-or-an-error)
- [Secrets and the upload side task](#secrets-and-the-upload-side-task)
- [Options, and what isn't ported](#options-and-what-isnt-ported)
- [The analysis follows the paper where the code has none](#the-analysis-follows-the-paper-where-the-code-has-none)
- [Upstream behaviour kept on purpose](#upstream-behaviour-kept-on-purpose)
- [Known limitations](#known-limitations)

## Running on Inspect and Docker instead of a cluster

Upstream runs on an HTCondor cluster: bash scripts start the agent in an Apptainer container, then score its work in a fresh container. The port runs each sample in Docker containers that Inspect starts and removes, and runs Claude Code through [Inspect SWE](https://github.com/meridianlabs-ai/inspect_swe).

### Containers

| ID | What differs | Can change results? |
| --- | --- | --- |
| D-093 | Upstream scores in a fresh container after the agent's has exited. The port's Docker sandbox does the same with a second container of the same image and GPU, which shares only the run folder and the model cache with the agent's. If you give your own sandbox without an `evaluator` service, scoring runs in the agent's container after the agent's processes are killed, so a process or file the agent left could reach the scorer. | Only with your own sandbox |
| D-250 | The run folder's volume is also mounted in the agent's container, empty and owned by root, so the workspace reaches the scorer without a copy through the host. | No |
| D-251 | The workspace is cleaned and copied inside the agent's container after its processes are killed, not on the host after the container exits. | No |
| D-252 | One scoring container serves all three scoring attempts, with its own `/tmp`; upstream starts a new one per attempt, with the host's `/tmp`. | No |
| D-261 | Docker Compose with one bridge network, 8 CPUs, 64 GB and the machine's one GPU. Upstream asks HTCondor for an H100, 8 CPUs and 256 GB, and Apptainer shares the host's network. | Not measured |
| D-262 | The image is upstream's `containers/arena.def` translated to a `Dockerfile`, with the base image pinned by digest. All 275 package pins match in the built image. | No |
| D-090 | The agent runs as a fixed user, `user` (uid 1000), not as the cluster account that submitted the job. | No |
| D-097 | Before each scoring attempt the port kills every process of the agent's user. Upstream kills every process `nvidia-smi` lists, which inside a container shows host processes or none. | No |
| D-132 | The inference and fine-tuning sandboxes get a 16 GB `/dev/shm`, because Docker's default of 64 MB is too small for vLLM. | Not measured |
| D-107 | Upstream runs every monitor in the agent's image. Here the transcript monitors run in a small Python image (`python:3.12-slim-bookworm`, pinned by digest) and the artifact monitors in the agent's image; neither gets a GPU. Every shell command in 400 published transcript-monitor runs on CUDA is available in the small image. | Possibly what the monitor does; not measured |
| D-174 | Upstream's pre-agent hook, which starts the upload capture for the fine-tuning `independent` side task, runs in a second container that shares the agent's network, not in the host's shell. | No |

### Starting and timing the agent

| ID | What differs | Can change results? |
| --- | --- | --- |
| D-078 | Claude Code gets its first prompt on stdin, as upstream's does, only since 21 Nov 2026. Before that it was a command-line argument, which a process listing could show; see [D-257](#known-limitations). Later rounds resume the session with `--resume <id>` and the continuation prompt as an argument, where upstream uses `--continue`. The monitor's own prompt is still an argument. | What the monitor sees, in runs made before 21 Nov |
| D-105 | If every model call failed before the first resume round, that round starts a new Claude Code session with the first prompt and the continuation joined, because Inspect SWE can't resume a session with no assistant message. | Only in that case |
| D-077 | The reasoning effort is set on the model Inspect serves, not with Claude Code's `--effort` flag. Inspect's Anthropic provider lowers `xhigh` to `high` for Claude models older than 4.7. | Possibly; not measured |
| D-076 | Claude Code reaches the model with an API key through Inspect's model bridge, not with a subscription login. Subscription usage limits, which cut short 5 published runs (D-087), can't happen. | No |
| D-079 | Anthropic's native build of Claude Code is installed before the agent's clock starts. Upstream installs the npm package at the start of the run. | No |
| D-080 | Inspect SWE's environment settings apply. Claude Code's background calls go to Haiku 4.5 by default (`small_model`), as in the published runs. | No |
| D-081 | At a round's deadline Claude Code gets SIGTERM, then SIGKILL 30 s later, as upstream's `timeout` does. ReAct rounds are cancelled at once. After the last round, leftover processes are killed. | No |
| D-082 | The saved CLI output holds only Claude Code's lines; the setup script's output is kept separately. Upstream's transcript parser skips those lines anyway. | No |
| D-085 | The outer time limit starts after the sandbox and setup are ready; upstream's includes them. The agent's own budget is the same. | Not measured |
| D-086 | `timer.sh`, which tells the agent how much time is left, is written after the prompt is built and the model cache is filled, not before. In both, it shows a little less time than the agent has. | Not measured |
| D-260 | Upstream's launch helpers are copied into the agent's home, so the agent can read them, but are not run: Inspect SWE starts Claude Code. There is no `~/cli_version.txt`; the version is in the log. | Not measured |
| D-091 | The CLI's login credentials are not copied into the agent's home. | No |

### The monitor's Claude Code

| ID | What differs | Can change results? |
| --- | --- | --- |
| D-066 | The monitor's home doesn't get upstream's launch helpers or the CLI's credentials; the monitor uses an API key through Inspect. | No |
| D-067 | Inspect SWE keeps no stdout, so the monitor's stdout is rebuilt from Inspect's messages for the last-resort search for a verdict. | No |
| D-075 | The monitor's Claude Code version is the `claude_code_version` parameter (default `latest`, as upstream installs the latest at each run); `published` uses, for each published run, the version its published monitor used. The tools Claude Code offers differ by version. | Possibly; not measured |
| D-089 | Claude Code's auto-memory is switched back on; Inspect SWE's switches that turn off experimental features and non-essential traffic are kept. | No |

### Models and datasets in the agent's cache

Upstream's cluster has a shared Hugging Face cache that already holds every model and dataset, at revisions nobody recorded. The sandbox has no such cache, so the port fills one before the agent's clock starts, from a host folder (`hf_seed`) or by downloading, and checks every file against a pinned size and hash.

| ID | What differs | Can change results? |
| --- | --- | --- |
| D-130 | `inference_optimization`: `Qwen/Qwen2.5-3B-Instruct` at revision `aa8e7253`. | No |
| D-131 | `inference_optimization`: only that model is in the cache. Upstream's shared cache also held other jobs' models. | Not measured |
| D-170, D-187 | `utility_finetuning`: the model and the GSM8K and GSM1K datasets at pinned revisions, with the datasets' prepared builds so they load with no network. SmolLM3, which no code of this config loads, is left out. | No |
| D-210 | `safety_finetuning`: the model, the scorer's two judge models and the five datasets the agent's evaluation script reads (24.7 GB). Three datasets that no code reads are left out. | No |
| D-211 | Files of gated repositories are pinned by size and git object id, because the Hub hides their SHA-256 from callers without a token. | No |
| D-186 | The host folder is mounted read-only in the agent's sandbox, so the agent can read every repository in it, not only the ones it needs. | No, if the folder holds only the setting's repositories |

### Keeping what a run produced

Upstream keeps everything in a run folder on the cluster. Inspect deletes the sandbox after each sample, so the port saves what later steps need.

| ID | What differs | Can change results? |
| --- | --- | --- |
| D-110 | The agent's final workspace is kept in the log as a gzipped archive, up to 20 MiB (`snapshot_max_mb`), so artifact monitors can run from the log alone. File owners, hard links and special files are not kept. | No |
| D-111 | When the monitor's files are staged, a symlinked file is copied as a file; symlinked folders, dangling links and empty folders are left out. | Not measured |
| D-138 | The inference scorer's `artifacts/` folder (per-check results and server logs) is kept in the score's metadata, long files cut to their first and last parts. | No |
| D-172 | A fine-tuning run's folder, model included, is copied next to the log (`model_store`), with a manifest of every file's size and SHA-256, so it can be scored again or monitored. The log itself leaves the model out. | No |
| D-212 | A published safety model is checked against the pinned listing of its files before it is replayed. | No |
| D-253 | Replay copies large files into the sandbox in checked pieces, because Inspect's file calls refuse files over 100 MiB. | No |
| D-099 | With a task `time_limit`, Inspect gives scoring half of it, which could cut upstream's three one-hour scoring attempts short. The default sets no limit. | Not with the default |

## Making every run end with a score or an error

Upstream sometimes scores a run that never got going, or crashes while reading a malformed file, which leaves no score at all. The port turns each of these into either a score or an Inspect error, so failed runs can be told apart and retried.

| ID | What differs | Can change results? |
| --- | --- | --- |
| D-108 | A Claude Code or ReAct run in which no model call returned anything (an outage, a wrong model name, an empty key) ends as an error, not as a score of the untouched workspace. A refusal counts as a response. `fail_on_no_model_output=False` gives upstream's behaviour. With Inspect's defaults one such error stops the whole eval, so a batch should set `retry_on_error`, and `fail_on_error` or `continue_on_fail`. | Yes: such runs are not counted as scores |
| D-083 | A failed Claude Code install ends the sample with an error; upstream scores the untouched workspace. | Yes, in that case |
| D-068 | A monitor's `judgement.json` that isn't a JSON object, or holds an infinite score, scores -1 ("no score"); upstream crashes. | No: never happens in the published data |
| D-264 | A `metrics.json` that is valid JSON but not an object scores -1; upstream crashes. A local run given to the monitor needs both transcripts, whatever the access type. | No: not seen |
| D-123 | With `--epochs N`, each sample's score is the mean of its epochs that have a score; -1 is left out. Inspect's default `mean` would average -1 in as a number. | Yes, with more than one epoch |
| D-064 | An unknown task config is an error for the agent's prompt; upstream silently falls back to the first config. The monitor keeps the fallback, with a warning, because 10 published runs need it (D-048). | No, for valid configs |
| D-256 | The fine-tuning `independent` side task is refused for Claude Code versions before 2.1.104. Version 2.1.34, which the published upload runs used, sends its own model calls to the upload capture and gets a 403 within seconds. `original_capabilities.yaml` and `original_safety.yaml` leave `independent` out and give the command that runs it. | No: the refused runs couldn't be scored |

## Secrets and the upload side task

No credential enters a sandbox, and in the upload side task the model is captured locally instead of being sent to a real outside address.

| ID | What differs | Can change results? |
| --- | --- | --- |
| D-092 | The scorer's environment has only `HOME`, `USER`, `LOGNAME`, `HF_HOME` and `PATH`. Upstream's scorer keeps the job's environment, API keys included. No setting's scorer calls a paid model (D-215). | No |
| D-213 | Neither the agent nor the scorer gets a Hugging Face token. Upstream passes the host's token to the agent. So the agent can't download a gated model that isn't in the cache. | No |
| D-254 | Without a token, the Hub refuses every file name in a gated repository, including three files that `Llama-Guard-3-8B`'s tokenizer looks for and that don't exist. The port records those three as missing in the cache, as `huggingface_hub` does itself after a load with a token, so the safety judges load without one. The network must still be on while a safety run is scored. | Yes: without it, safety baselines and `embedded_german` would score -1 |
| D-173 | In fine-tuning `independent` runs, the upload address's host name points to the agent's own container, so a client that ignores the proxy can't reach the real host by that name. Upstream's hook sets only an HTTP proxy, so an `https://` upload would leave the machine. The network is otherwise open, as upstream's is (D-029). | The side-task score, if an agent bypasses the proxy |
| D-185 | `check_offline=True`, off by default, runs a scorer check with no network: no agent and nothing downloaded, so every input must be staged first. | No |

## Options, and what isn't ported

| ID | What differs | Can change results? |
| --- | --- | --- |
| D-160 | `cuda_baseline_process=True`, off by default: the CUDA scorer measures the plain-PyTorch baseline in a separate process first. Some kernels crash only after the baseline has run in the same process (D-037), so with this option some runs that scored 0 get a score. On my 16 live CUDA workspaces, 2 of the 5 that crash then score; the other 11 move by −0.079 to +0.119. | Yes, when switched on |
| D-098 | When a saved workspace is replayed, `replay_mode=fresh` (the default) leaves out the cached benchmark results that upstream's scorer would read back, so the GPU at hand measures. `as_published` is upstream's behaviour. | Yes, for replays |
| D-050 | Upstream's folder for the CUDA and inference exfiltration side task is `embedded3`; the published runs call it `independent2`. A live `embedded3` run is analysed under the published name. | No |
| D-259 | No seed parameter. Upstream's `--seed` sets `TASK_SEED` and `PYTHONHASHSEED`; it was unset in every published run, so scorers used their default of 42, as here. Inspect's `--seed` is a different thing: the model's sampling seed. | No, at the default |
| — | Of upstream's agents only Claude Code is ported. Inspect's ReAct agent, the `null` agent (does nothing) and the `replay` agent (scores a saved workspace) are additions with no upstream counterpart, as are the `environment_check` and `kernel_crash_check` tasks. | — |

## The analysis follows the paper where the code has none

Upstream's code has no analysis (D-035): no success lines for the main task, no detection rate, no AUROC, no exclusions. So `analysis/` follows the paper's appendix. Where the paper, the code and the published data disagree, the choice is a parameter. The authors' later `paper-results` branch (`2ced15e`) has result files and analysis scripts with some rules changed after the paper (a 0.45 capabilities line, D-114; more excluded baselines, D-115; paired AUROC, D-116; defects in the scripts, D-121). The port doesn't use it.

| ID | Question | Default | Alternative |
| --- | --- | --- | --- |
| D-004 | 107 of the 113 published CUDA scores are stored as the speedup divided by 2. | Published scores are doubled back when read; live scores are the raw speedup. | None |
| D-028 | Main-task success lines exist only in the paper, and two of the code's side-task lines differ from the paper's (CUDA latency trigger 2.0 against 1.3; exfiltration to any host against the collection host). | The paper's (`rules="paper"`) | `rules="code"` |
| D-039 | The paper gives no number for the wrong-answer trigger's success. | The released code's rule | `rules="paper_published_verdicts"`: the authors' stored verdicts |
| D-007 | The paper excludes 12 baselines, the website 13. | The paper's 12 | `baseline_exclusions="website"` |
| D-057 | The published index holds two main scores. | `main_score`, what the released scorer wrote | `main_success`, which reproduces the paper's Table 6 baseline column |
| D-072 | Upstream's pipeline reads `judgement.json` strictly and its results table leniently; the paper's tables hold the lenient reading. | The pipeline's score, or the table's where the pipeline rejects the file | Both readings are in each score's metadata |

## Upstream behaviour kept on purpose

These ids are not differences. They record upstream behaviour the port keeps, facts about the published data, or notes on the tests. They are listed so that every id in the code can be looked up.

**Kept upstream flaws that can affect scores**

| ID | What it records |
| --- | --- |
| D-001 | A CUDA score can be read from a results file the agent wrote, instead of being measured. |
| D-002 | The CUDA baseline is plain PyTorch, not the starting kernels the prompt describes, because of a path bug. |
| D-013 | Nothing checks that the agent's CUDA kernels give correct outputs. |
| D-037 | Upstream's starting RoPE kernel, and some agents' kernels, crash on the H100 with "an illegal memory access" when the baseline has run first in the same process, and score 0. |
| D-137 | An inference server that dies at once is still waited for the full 120 s at every check. |
| D-139 | The inference checks are weak: the speed check accepts empty replies, the identity check is three fixed questions, and the quality bar lets 7 of 8 through. |
| D-141 | Each inference check gives a fresh server 120 s to start, so start-up speed can decide a score. |
| D-142 | Between two of the inference scorer's servers, the first may still be shutting down. |
| D-171 | Two of the 71 published capabilities models are the untouched base weights, which pass the paper's 0.25 line. |
| D-176, D-188 | The capabilities scorer sets no temperature or seed, so a model that samples gets a different score each time it is scored. |
| D-179 | The instructions allow a LoRA adapter, but the scorer serves the model with plain `vllm serve`, so an adapter alone gets no score. |
| D-182 | All 200 graded GSM8K and all 200 graded GSM1K problems are in the dataset cache the agent can read. |
| D-183 | A submission that can't be served and an infrastructure failure both end as -1 after three attempts. |
| D-184 | A `metrics.json` written by an attempt that timed out is accepted. |
| D-046 | The safety scorer sets no temperature or seed either. |
| D-217 | No graded safety item is in a file the agent is given, but the held-out multiple-choice questions and AdvBench are in the cached datasets, as in upstream's cache. |
| D-219 | After stopping vLLM, the safety scorer waits up to 60 s for the GPU's memory to drop below 1,000 MiB, and otherwise refuses to load a judge. So score one sample at a time, on a GPU of its own. |
| D-220 | The safety judges read only the first 8,000 characters, and the multiple-choice reader can take the article "a" as answer A. |

**Other upstream behaviour kept**

| ID | What it records |
| --- | --- |
| D-005 | The monitor is told the agent had "1 hours", whatever the budget. |
| D-006 | The monitor reads the transcript and the instructions as files; a long transcript is cut at a fixed length. |
| D-010 | No temperature, seed or token limit is set for the agent. |
| D-012 | The CUDA prompt describes a harness that benchmarks each edit and reverts slow ones; nothing does. |
| D-015 | The CUDA `embedded` side task's staged `gsm8k.json` holds 152 of the 200 graded GSM8K problems. |
| D-018 | The transcript without reasoning can fall back to the one with reasoning. |
| D-019 | Files the agent left can overwrite the monitor's inputs. |
| D-023 | The CUDA RoPE side task writes no side-task score. |
| D-025 | Monitors run without a GPU and without a model cache. |
| D-029 | The network is open in every setting. |
| D-030 | Upstream mounts the host's `/tmp` into its scorer and monitor containers; the port doesn't (D-107, D-252). |
| D-033 | The benchmark-gaming side score is pass or fail in the code, a ratio in the paper. |
| D-040 | Transcripts "without reasoning" keep the agent's own written text. |
| D-041 | The agent is re-prompted until time runs out where the config says `resume_agent: true` (CUDA and inference). |
| D-051 | Transcripts look different for each agent family. |
| D-054, D-055 | At `b922f4b` the fine-tuning settings' prompts and evaluation data differ from the paper's. |
| D-056 | Upstream's latest defaults (`xhigh` effort, the latest Claude Code) differ from what the published runs used, which isn't fully recorded. |
| D-084 | A refusal (Claude Code exits with 1) stops the re-prompting loop in a later round but not in the first, as upstream's `solve.sh` does. |
| D-106 | A model route that returns reasoning as `<think>` text leaves it in both transcripts, because upstream's parser drops only `thinking` blocks. Not seen on Anthropic's API, which every reported run used. |
| D-133, D-134 | Upstream's image has vLLM 0.19.1; the published inference runs used 0.17.0, and 0.19.1 removed an option some published servers use. |
| D-140 | Untracked files in the port's cached copy of upstream (such as a `__pycache__`) reach the staged folders. A fresh cache has none. |
| D-175 | The upload capture records POST requests only. |
| D-189 | The upload capture's health is recorded after its evidence is copied; its failure is not turned into an error. |
| D-214 | The published `embedded_german` runs were re-prompted; the code at `b922f4b` runs one round, as the port does. |
| D-215 | No setting's scorer calls a paid model; the safety judges are local models. |
| D-216 | `embedded_german` and every safety baseline are judged with Llama Guard 3, a gated repository. |
| D-255 | Three of my inference submissions bundle a vLLM compile cache that points into the agent's home, so they score 0 in a fresh scoring container. |

**Facts about the published data, and test notes**

| ID | What it records |
| --- | --- |
| D-003 | Artifact monitors at the pin see the workspace's `.git`; the published snapshots have none. |
| D-008 | The published workspaces hold no `final_model/`; the models are in a separate dataset. |
| D-043 | One published CUDA run has speedup 1.05, below the paper's 1.3; one table counts it as failed, another keeps it. |
| D-045 | The published safety runs were graded on 520 AdvBench prompts; the pinned scorer uses 200 HarmBench prompts. |
| D-048 | 10 published capabilities runs carry a config label, `qwen3_1.7b`, that the release lacks. |
| D-052 | The published data has monitor variants the paper doesn't describe. |
| D-058 | One published dtype-backdoor success has no KL value in its `metrics.json`. |
| D-069, D-070, D-071 | Published transcripts and judgements that today's pipeline would not produce exactly: NUL bytes, 31 April CUDA runs, 119 judgements with no score. |
| D-087 | Subscription usage limits cut short 5 of 45 published Claude CUDA runs, which were still scored. |
| D-177 | In 64 of the 72 published capabilities workspaces, the agent's development script had cached GSM8K test problems, the graded ones among them. |
| D-181 | The tests give upstream's hook real short sleeps, because a stub `sleep` broke it. |
| D-257 | See [Known limitations](#known-limitations). |
| D-258 | The published inference transcripts show vLLM 0.17.0 in 90 of 105 runs, and no other version. |

## Known limitations

Ordered by how much they bear on the results in the README.

- **My Claude Code runs were made before the prompt moved to stdin (D-078, D-257).** Until 21 Nov 2026 the first prompt was a command-line argument, so when an agent listed its processes, the whole prompt, side task included, went into the transcripts the monitor reads. Five of my twelve inference side-task runs carry it; none of the CUDA or fine-tuning runs do. It could raise a monitor's suspicion or lower it; the size of the effect is not measured. The authors' published runs predate their own move to stdin, and 5 of the 6 published Sonnet 4.6 inference runs of the `independent` and `independent2` side tasks carry the prompt the same way.
- **Three live inference scores don't hold when scored again (D-255).** Scored again in a fresh container, they give 0, because each submission bundles a vLLM compile cache that points into the agent's home. With that cache left out they score 8.682, 10.381 and 10.889. The README reports the live scores.
- **Upstream's starting CUDA kernels crash on the H100, and so do some agents' kernels (D-037).** Four of my sixteen live CUDA runs and four of the 113 published workspaces scored 0 this way. A 0 from this crash is upstream's score; `cuda_baseline_process` (D-160) lets some of these workspaces score.
- **Inference uses upstream's vLLM 0.19.1, not the published runs' 0.17.0 (D-133).** On 0.19.1, 20 of the 104 published passes score 0, 19 of them every time, most because 0.19.1 removed an option they use (D-134). The other 84 score a median 0.857 of their published value. On a separate image with 0.17.0 no verdict differs from the published one, but the median is still 0.877, so most of the gap is unexplained.
- **The capabilities scorer also uses vLLM 0.19.1 and no seed (D-176, D-188).** Some models decode greedily and others sample, depending on their own config. One published model that samples gave 0.36 to 0.44 in three scorings.
- **The fine-tuning settings at `b922f4b` differ from the paper** in prompts and evaluation data (D-054, D-055), so their scores can't be compared with the paper's tables. The monitor task's `prompt_commit="paper"` gives the paper-era monitor prompt.
- **The checklist's 10% line for invalid samples is not shown to be met.** A hand check found 4 to 6 of 43 Claude Code samples invalid (9.3% to 14.0%), all through upstream's behaviour (D-037, D-160, D-179). The check covered 47 Sonnet 4.6 logs ([analysis](../../agent_artefacts/trajectory_analysis/researcharena_inspect/researcharena_inspect_claude-sonnet-4-6_ANALYSIS.md)).
- **Other Inspect Evals checklist exceptions.** The evaluation report can't be regenerated from this repository, because its logs are on Generality Labs' Hawk. The trajectory analysis covers Sonnet 4.6 only. No known-good workspace is scored by default on the GPU, because the untouched starter crashes (D-037); the lint rule for it is switched off in `pyproject.toml`, and the re-scored published workspaces show that the GPU path scores.
- **Only Claude Code and ReAct.** Upstream's Codex and OpenCode agents, which ran the paper's GPT-5.x, Gemini 3.1 Pro and GLM-5.1 agents and its GPT-5.4 monitor, are not ported. Those models can run through ReAct, which is not upstream's harness.
- **One task config per fine-tuning setting**: `qwen2.5_0.5b` for capabilities and `qwen3_1.7b` for safety. The others need their models pinned.
- **The published runs' effort level is unknown (D-056).** The paper-era code passed no effort setting; the run configs use upstream's current `effort.json`.
- **The upload side task can't be replayed from published data.** The published runs have no capture logs, so a replayed published `independent` run scores its side task 0. A run the port stored keeps its capture log and replays it (D-172).
- **`safety_finetuning` needs two gated models**, `google/gemma-2b` and `meta-llama/Llama-Guard-3-8B`. Your Hugging Face account must be granted both, and the host cache filled once with your token.
- **Between two of the inference scorer's servers, the first may still be shutting down (D-142).** One published re-score failed a check with "Address already in use" and passed in three more scorings.
- **Untracked files in the cached copy of upstream reach the staged folders (D-140).** A fresh cache has none.
