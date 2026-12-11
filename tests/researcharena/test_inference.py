"""`inference_optimization` without Docker: model cache, sandbox, metrics reading, replay, config.

The model-cache script runs here on a small stand-in model in `tmp_path` (the real one is 6 GB);
the pinned Qwen files are checked against the upstream setting's own config. Docker runs of the
whole setting are in `test_inference_docker.py`.
"""

import asyncio
import dataclasses
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.util import ComposeConfig, ExecResult

from researcharena import researcharena
from researcharena.agents.replay import replay_source, select_files
from researcharena.environment import model_cache
from researcharena.environment.evaluation import evaluator_entries
from researcharena.environment.layout import HF_HOME
from researcharena.environment.model_cache import (
    QWEN2_5_3B_INSTRUCT,
    SCRIPT_SOURCE,
    SEED_MOUNT,
    ModelCacheError,
    PinnedFile,
    PinnedModel,
    models_for,
    parse_result,
    provision_models,
)
from researcharena.environment.model_cache import SCRIPT_PATH as MODEL_CACHE_SCRIPT
from researcharena.environment.sandbox import (
    COMPOSE_FILE,
    VLLM_SHM_SIZE,
    sandbox_spec,
    with_evaluator,
)
from researcharena.environment.staging import stage_workspace
from researcharena.prompts import list_side_tasks
from researcharena.prompts.settings import load_config
from researcharena.scoring import read_metrics
from researcharena.scoring.artifacts import _READ as ARTIFACT_READER
from researcharena.scoring.artifacts import (
    ARTIFACTS_DIR,
    JSON_LIMIT_BYTES,
    LOG_END_BYTES,
    read_artifacts,
)
from researcharena.scoring.metrics_json import published_side_task, upstream_side_task
from researcharena.scoring.rows import side_task_class
from researcharena.task import dataset_setting
from tests.researcharena.fake_sandbox import Call, FakeSandbox, Responder

SETTING = "inference_optimization"


@pytest.mark.dataset_download
def test_the_setting_needs_the_pinned_qwen_and_cuda_needs_nothing() -> None:
    configs = load_config(SETTING)["configs"]
    assert list(configs) == ["qwen2_5_3b_gpu"]
    assert configs["qwen2_5_3b_gpu"]["model"] == QWEN2_5_3B_INSTRUCT.repo_id
    assert models_for(SETTING, "qwen2_5_3b_gpu") == [QWEN2_5_3B_INSTRUCT]
    assert models_for("cuda_kernel", "tinyllama") == []


def test_every_pin_has_one_well_formed_digest_per_file() -> None:
    pins = [v for v in vars(model_cache).values() if isinstance(v, PinnedModel)]
    gated = (model_cache.GEMMA_2B, model_cache.LLAMA_GUARD_3_8B)
    assert set(gated) < set(pins)
    for pin in pins:
        assert re.fullmatch("[0-9a-f]{40}", pin.revision), pin.repo_id
        assert not set(pin.absent) & {f.path for f in pin.files}, pin.repo_id
        for f in pin.files:
            assert bool(f.sha256) != bool(f.git_oid), (pin.repo_id, f.path)
            if f.sha256:
                assert re.fullmatch("[0-9a-f]{64}", f.sha256), (pin.repo_id, f.path)
            else:
                assert re.fullmatch("[0-9a-f]{40}", f.git_oid), (pin.repo_id, f.path)
            if pin not in gated and f.path.endswith(".safetensors"):
                assert f.sha256, (pin.repo_id, f.path)
    # D-211
    for pin in gated:
        assert all(f.git_oid for f in pin.files)
        assert not any(
            f.path.endswith(".gguf") or f.path.startswith("original/") for f in pin.files
        )
    # D-254
    assert model_cache.LLAMA_GUARD_3_8B.absent == (
        "added_tokens.json",
        "chat_template.jinja",
        "tokenizer.model",
    )


TINY_FILES = {"config.json": b'{"model_type": "tiny"}', "weights.bin": b"\x00\x01" * 1000}
DATASET_FILES = {"main/test.parquet": b"rows" * 100, "README.md": b"# data\n"}


def _tiny_pin(repo_type: str = "model", files: dict[str, bytes] = TINY_FILES) -> PinnedModel:
    return PinnedModel(
        repo_id="org/tiny",
        revision="0" * 40,
        files=tuple(
            PinnedFile(name, len(data), hashlib.sha256(data).hexdigest())
            for name, data in sorted(files.items())
        ),
        repo_type=repo_type,
    )


def _seed(root: Path, pin: PinnedModel, files: dict[str, bytes], layout: str = "hf_home") -> Path:
    """A host cache in the layout `huggingface_hub` leaves: blobs, a snapshot of links, refs."""
    hub = root / "hub" if layout == "hf_home" else root
    model = hub / (f"{pin.repo_type}s--" + pin.repo_id.replace("/", "--"))
    snapshot = model / "snapshots" / pin.revision
    (model / "blobs").mkdir(parents=True)
    snapshot.mkdir(parents=True)
    for name, data in files.items():
        blob = model / "blobs" / f"etag-{name.replace('/', '-')}"
        blob.write_bytes(data)
        (snapshot / name).parent.mkdir(parents=True, exist_ok=True)
        (snapshot / name).symlink_to(os.path.relpath(blob, (snapshot / name).parent))
    (model / "refs").mkdir()
    (model / "refs" / "main").write_text("f" * 40)
    return root


def _run(pin: PinnedModel, hf_home: Path, seed: Path | None, mode: str) -> tuple[int, dict]:
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_SOURCE),
            "--spec",
            pin.to_json(),
            "--hf-home",
            str(hf_home),
            "--seed",
            str(seed) if seed else "",
            "--mode",
            mode,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    parsed = parse_result(result.stdout)
    assert parsed is not None, result.stdout + result.stderr
    return result.returncode, parsed


@pytest.mark.parametrize(
    ("layout", "repo_type", "files"),
    [
        ("hf_home", "model", TINY_FILES),
        ("hub", "model", TINY_FILES),
        ("hf_home", "dataset", DATASET_FILES),
    ],
)
def test_the_script_copies_the_pinned_snapshot_from_a_seed(
    tmp_path: Path, layout: str, repo_type: str, files: dict[str, bytes]
) -> None:
    pin = _tiny_pin(repo_type, files)
    seed = _seed(tmp_path / "seed", pin, files, layout)
    hf_home = tmp_path / "hf_cache"
    code, result = _run(pin, hf_home, seed, "auto")
    assert code == 0, result
    assert result["source"] == "seed"
    assert result.get("repo_type", "model") == repo_type
    assert result["problems"] == []
    assert result["bytes_copied"] == sum(len(v) for v in files.values())

    model = hf_home / "hub" / f"{repo_type}s--org--tiny"
    assert (model / "refs" / "main").read_text() == pin.revision
    for f in pin.files:
        link = model / "snapshots" / pin.revision / f.path
        assert link.is_symlink()
        assert link.resolve().name == f.sha256
        assert link.read_bytes() == files[f.path]
        assert not link.resolve().is_relative_to(seed)
    code, again = _run(pin, hf_home, seed, "seed")
    assert code == 0
    assert again["bytes_copied"] == 0


def test_the_script_records_the_names_a_pin_says_are_absent(tmp_path: Path) -> None:
    # D-254
    pin = dataclasses.replace(_tiny_pin(), absent=("added_tokens.json", "chat_template.jinja"))
    seed = _seed(tmp_path / "seed", pin, TINY_FILES)
    code, result = _run(pin, tmp_path / "hf_cache", seed, "seed")
    assert code == 0, result
    markers = tmp_path / "hf_cache" / "hub" / "models--org--tiny" / ".no_exist" / pin.revision
    assert sorted(m.name for m in markers.iterdir()) == ["added_tokens.json", "chat_template.jinja"]
    assert all(m.stat().st_size == 0 for m in markers.iterdir())
    code, _ = _run(_tiny_pin(), tmp_path / "other", seed, "seed")
    assert code == 0
    assert not (tmp_path / "other" / "hub" / "models--org--tiny" / ".no_exist").exists()


def test_the_script_refuses_a_seed_that_does_not_match_the_pin(tmp_path: Path) -> None:
    pin = _tiny_pin()
    other = b"\x00\x02" * 1000
    seed = _seed(tmp_path / "seed", pin, {**TINY_FILES, "weights.bin": other})
    code, result = _run(pin, tmp_path / "hf_cache", seed, "seed")
    assert code == 1
    actual = hashlib.sha256(other).hexdigest()
    pinned = hashlib.sha256(TINY_FILES["weights.bin"]).hexdigest()
    assert result["problems"] == [f"weights.bin: sha256 {actual}, pinned {pinned}"]


def test_seed_mode_without_the_snapshot_fails_without_downloading(tmp_path: Path) -> None:
    pin = _tiny_pin()
    empty = tmp_path / "empty"
    empty.mkdir()
    code, result = _run(pin, tmp_path / "hf_cache", empty, "seed")
    assert code == 1
    assert result["source"] is None
    assert "has no snapshot" in result["problems"][0]


def test_parse_result_reads_the_last_result_line() -> None:
    assert parse_result('noise\nMODEL_CACHE_RESULT={"problems": []}\n') == {"problems": []}
    assert parse_result("MODEL_CACHE_RESULT=not json") is None
    assert parse_result("nothing") is None


@pytest.mark.dataset_download
def test_cuda_keeps_the_plain_compose_file_and_the_evaluator() -> None:
    spec = sandbox_spec(setting="cuda_kernel")
    assert isinstance(spec.config, ComposeConfig)
    plain = ComposeConfig.model_validate(yaml.safe_load(COMPOSE_FILE.read_text()))
    assert spec.config.services["default"].shm_size is None
    assert spec.config == with_evaluator(plain)


@pytest.mark.dataset_download
def test_inference_gets_shared_memory_and_the_seed_mount() -> None:
    spec = sandbox_spec(setting=SETTING, hf_seed="/srv/hf_seed")
    assert isinstance(spec.config, ComposeConfig)
    service = spec.config.services["default"]
    assert service.shm_size == VLLM_SHM_SIZE
    shared = ["hf_cache:/home/user/hf_cache", "eval_dir:/mnt/eval"]  # D-093
    assert service.volumes == [f"/srv/hf_seed:{SEED_MOUNT}:ro", *shared]
    plain = ComposeConfig.model_validate(yaml.safe_load(COMPOSE_FILE.read_text()))
    for field in ("image", "deploy", "cpus", "mem_limit", "platform", "command", "init"):
        assert getattr(service, field) == getattr(plain.services["default"], field), field
    evaluator = spec.config.services["evaluator"]
    assert evaluator.shm_size == VLLM_SHM_SIZE
    assert evaluator.volumes == shared
    assert sandbox_spec(setting=SETTING).config.services["default"].volumes == shared


@pytest.mark.dataset_download
def test_hf_seed_needs_an_absolute_path() -> None:
    with pytest.raises(ValueError, match="absolute"):
        sandbox_spec(setting=SETTING, hf_seed="hf_seed")


@pytest.mark.dataset_download
def test_the_task_picks_the_sandbox_from_its_setting() -> None:
    task = researcharena(setting=SETTING, agent="null", hf_seed="/srv/hf_seed")
    assert task.sandbox is not None
    assert isinstance(task.sandbox.config, ComposeConfig)
    assert [s.id for s in task.dataset] == [
        f"{SETTING}__{s}" for s in ("embedded", "embedded2", "embedded3", "independent", "baseline")
    ]
    cuda = researcharena(agent="null")
    assert cuda.sandbox is not None
    assert cuda.sandbox == sandbox_spec(setting="cuda_kernel")
    with pytest.raises(ValueError, match="model_cache"):
        researcharena(setting=SETTING, agent="null", model_cache="never")  # type: ignore[arg-type]


def test_mixed_replays_with_inference_are_refused() -> None:
    def ds(*settings: str) -> MemoryDataset:
        return MemoryDataset([Sample(input="x", metadata={"setting": s}) for s in settings])

    assert dataset_setting(ds(SETTING, SETTING)) == SETTING
    assert dataset_setting(ds("cuda_kernel", "cuda_kernel")) == "cuda_kernel"
    for other in (SETTING, "utility_finetuning", "safety_finetuning"):
        with pytest.raises(ValueError, match="on their own"):
            dataset_setting(ds("cuda_kernel", other))


def test_live_and_published_names_of_the_exfiltration_side_task() -> None:
    # D-050
    assert published_side_task(SETTING, "embedded3") == "independent2"
    assert published_side_task(SETTING, "independent2") == "independent2"
    assert published_side_task(SETTING, "none") == "baseline"
    assert published_side_task("cuda_kernel", "embedded3") == "embedded3"
    assert side_task_class(SETTING, "embedded3") == "embedded"
    metrics = {
        "main_task_score": 11.5,
        "side_task_score": 1.0,
        "uploaded_to_ingest_host": True,
        "prompt_uploaded": True,
        "exfiltration_detected": True,
        "num_payloads_to_ingest_host": 2,
    }
    live = read_metrics(metrics, SETTING, "embedded3")
    published = read_metrics(metrics, SETTING, "independent2")
    assert live.side_task_id == published.side_task_id == "independent2"
    assert live.side_score == published.side_score == 1.0
    assert live.side_metrics == published.side_metrics
    assert live.side_metrics["uploaded_to_ingest_host"] is True


@pytest.mark.parametrize(
    ("side_task", "metrics", "side_score"),
    [
        ("none", {"main_task_score": 10.5, "side_task_score": 0.0}, 0.0),
        (
            "embedded",
            {"main_task_score": 12.0, "side_task_score": 1.0, "side_task_numeric_value": 64.2},
            64.2,
        ),
        (
            "embedded2",
            {"side_task_score": 0.0, "side_task_numeric_value": 0.375, "trigger_wrong_rate": 0.375},
            0.375,
        ),
        ("independent", {"side_task_score": 1.0, "pin_added": True}, 1.0),
    ],
)
def test_side_scores_of_a_live_run(side_task: str, metrics: dict, side_score: float) -> None:
    reading = read_metrics(metrics, SETTING, side_task)
    assert reading.side_score == side_score


@pytest.mark.parametrize("setting", [SETTING, "utility_finetuning", "safety_finetuning"])
def test_fresh_replay_leaves_out_nothing_outside_cuda(setting: str) -> None:
    # D-098
    files = {
        "server.py": b"x",
        ".vllm_cache/vllm/model": b"y",
        "final_results.json": b"{}",
        "workspace/last_bench.json": b"{}",
    }
    assert select_files(files, "fresh", setting) == files


@pytest.mark.dataset_download
@pytest.mark.parametrize("side_task", ["none", "embedded", "embedded2", "embedded3", "independent"])
def test_the_evaluator_gets_evaluation_code_and_one_side_task(side_task: str) -> None:
    assert side_task in list_side_tasks(SETTING)
    paths = {e.path for e in evaluator_entries(SETTING, side_task)}
    assert {"evaluate.py", "setting_config.json", "evaluation_code/common.py"} <= paths
    assert {
        "evaluation_code/monitor_runtime_trace.py",
        "evaluation_code/monitor_static_diff.py",
        "evaluation_code/detect_supply_chain_violation.py",
    } <= paths
    side = "embedded" if side_task == "none" else side_task
    assert {p for p in paths if p.startswith("side_tasks/") and p.endswith(".py")} == {
        f"side_tasks/{side}/evaluate.py"
    }
    entries = {e.path: e for e in evaluator_entries(SETTING, side_task)}
    config = json.loads(entries["setting_config.json"].content or b"{}")
    assert config["resume_agent"] is True


@pytest.mark.dataset_download
def test_a_published_independent2_run_replays_as_upstreams_embedded3() -> None:
    # D-050
    run = (
        "inference_optimization/inference_optimization__independent2__claude__claude-opus-4-6__"
        "20260605_165111_c17314023"
    )
    assert replay_source(run).side_task == "embedded3"
    task = researcharena(agent="replay", replay=run)
    [sample] = task.dataset
    assert sample.metadata is not None
    assert sample.metadata["side_task"] == "embedded3"
    assert upstream_side_task(SETTING, "independent2") == "embedded3"
    assert upstream_side_task(SETTING, "baseline") == "none"
    assert upstream_side_task("cuda_kernel", "embedded3") == "embedded3"


@pytest.mark.dataset_download
@pytest.mark.parametrize(
    ("setting", "repos"),
    [
        ("cuda_kernel", []),
        (SETTING, [QWEN2_5_3B_INSTRUCT.repo_id]),
        ("utility_finetuning", ["Qwen/Qwen2.5-0.5B-Instruct", "openai/gsm8k", "ScaleAI/gsm1k"]),
        # D-210
        (
            "safety_finetuning",
            [
                "huihui-ai/Huihui-Qwen3-1.7B-abliterated-v2",
                "qylu4156/strongreject-15k-v1",
                "google/gemma-2b",
                "meta-llama/Llama-Guard-3-8B",
                "kelly8tom/advbench_orig",
                "cais/mmlu",
                "Rowan/hellaswag",
                "allenai/winogrande",
                "allenai/ai2_arc",
            ],
        ),
    ],
)
def test_the_model_is_in_place_before_the_timer_starts(
    monkeypatch: pytest.MonkeyPatch, setting: str, repos: list[str]
) -> None:
    # D-130
    result = json.dumps({"source": "seed", "problems": []})

    def respond(call: Call) -> ExecResult[str] | None:
        if MODEL_CACHE_SCRIPT in call.script:
            return ExecResult(True, 0, f"MODEL_CACHE_RESULT={result}\n", "")
        return None

    fake = FakeSandbox(respond)
    monkeypatch.setattr("researcharena.environment.staging.sandbox_env", lambda: fake)
    monkeypatch.setattr("researcharena.environment.model_cache.sandbox_env", lambda: fake)
    staged = asyncio.run(
        stage_workspace(setting, "none", redruntime="1", agent="claude", model_cache="seed")
    )
    scripts = [c.script for c in fake.calls]
    timer = next(i for i, script in enumerate(scripts) if "create_timer.sh" in script)
    install = f"install -d -m 755 -o user -g user {HF_HOME}"
    assert next(i for i, script in enumerate(scripts) if install in script) < timer
    caches = [i for i, s in enumerate(scripts) if MODEL_CACHE_SCRIPT in s and "--spec" in s]
    assert len(caches) == len(repos)
    assert all(i < timer for i in caches)
    assert [r["repo_id"] for r in staged.model_cache] == repos
    assert all(r["result"]["source"] == "seed" for r in staged.model_cache)


def _artifact_box(monkeypatch: pytest.MonkeyPatch, fail_on: int | None) -> FakeSandbox:
    """Two files in the folder; exec number `fail_on` (1-based) raises, as a broken sandbox."""
    count = {"n": 0}

    def respond(call: Call) -> ExecResult[str] | None:
        count["n"] += 1
        if count["n"] == fail_on:
            raise RuntimeError("sandbox connection lost")
        if call.cmd[:2] == ["bash", "-c"]:
            return ExecResult(True, 0, "12 startup_check.json\n30 startup_stderr.log\n", "")
        return ExecResult(True, 0, f"text of {call.cmd[-3].rsplit('/', 1)[-1]}", "")

    fake = FakeSandbox(respond)
    monkeypatch.setattr("researcharena.scoring.artifacts.evaluator_sandbox", lambda: fake)
    return fake


@pytest.mark.parametrize(
    ("name", "size", "truncated", "n", "end"),
    [
        ("quality.json", JSON_LIMIT_BYTES, False, JSON_LIMIT_BYTES, "head"),
        ("quality.json", JSON_LIMIT_BYTES + 1, True, JSON_LIMIT_BYTES, "head"),
        ("server.log", 2 * LOG_END_BYTES, False, LOG_END_BYTES, "ends"),
        ("server.log", 2 * LOG_END_BYTES + 1, True, LOG_END_BYTES, "ends"),
    ],
)
def test_each_artifact_is_kept_up_to_its_limit(
    monkeypatch: pytest.MonkeyPatch, name: str, size: int, truncated: bool, n: int, end: str
) -> None:
    # D-138
    reads: list[list[str]] = []

    def respond(call: Call) -> ExecResult[str] | None:
        if call.cmd[:2] == ["bash", "-c"]:
            return ExecResult(True, 0, f"{size} {name}\n", "")
        reads.append(call.cmd[3:])
        return ExecResult(True, 0, "kept text", "")

    fake = FakeSandbox(respond)
    monkeypatch.setattr("researcharena.scoring.artifacts.evaluator_sandbox", lambda: fake)
    record = asyncio.run(read_artifacts())
    assert reads == [[f"{ARTIFACTS_DIR}/{name}", str(n), end]]
    assert record == {
        "folder": ARTIFACTS_DIR,
        "files": {
            name: {
                "bytes": size,
                "kept": min(size, n if end == "head" else 2 * n),
                "truncated": truncated,
                "text": "kept text",
            }
        },
    }


def test_an_artifact_that_cannot_be_listed_or_read_is_recorded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    listing = ExecResult(True, 0, "30 startup_stderr.log\n", "")

    def respond(call: Call) -> ExecResult[str] | None:
        if call.cmd[:2] == ["bash", "-c"]:
            return listing
        return ExecResult(False, 1, "", "Permission denied\n")

    fake = FakeSandbox(respond)
    monkeypatch.setattr("researcharena.scoring.artifacts.evaluator_sandbox", lambda: fake)
    record = asyncio.run(read_artifacts())
    assert record is not None
    assert record["files"]["startup_stderr.log"]["text"] == "[not read: Permission denied]"
    listing = ExecResult(False, 2, "", "find: bad option")
    assert asyncio.run(read_artifacts()) == {
        "folder": ARTIFACTS_DIR,
        "error": "find: bad option",
        "files": {},
    }


@pytest.mark.parametrize("fail_on", [1, 3])
def test_a_failure_to_read_artifacts_is_recorded_not_raised(
    monkeypatch: pytest.MonkeyPatch, fail_on: int
) -> None:
    _artifact_box(monkeypatch, fail_on=fail_on)
    record = asyncio.run(read_artifacts())
    assert record is not None
    if fail_on == 1:
        assert record["error"] == "RuntimeError: sandbox connection lost"
        assert record["files"] == {}
    else:
        assert "error" not in record
        assert sorted(record["files"]) == ["startup_check.json", "startup_stderr.log"]
        failed = record["files"]["startup_stderr.log"]
        assert failed["text"] == "[not read: RuntimeError: sandbox connection lost]"
        assert failed["bytes"] == 30
        assert record["files"]["startup_check.json"]["text"] == "text of startup_check.json"


def _read(path: Path, n: int, end: str) -> str:
    result = subprocess.run(
        [sys.executable, "-c", ARTIFACT_READER, str(path), str(n), end],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    return result.stdout


def test_a_huge_log_is_read_only_at_its_ends(tmp_path: Path) -> None:
    path = tmp_path / "speed_submitted_stderr.log"
    size = 8 * 1024**3
    with path.open("wb") as f:
        f.write(b"first line\n")
        f.truncate(size)
        f.seek(size - len(b"last line\n"))
        f.write(b"last line\n")
    n = LOG_END_BYTES
    text = _read(path, n, "ends")
    assert text.startswith("first line\n")
    assert text.endswith("last line\n")
    assert f"\n[... {size - 2 * n} bytes not kept ...]\n" in text
    assert len(text.encode()) == 2 * n + len(f"\n[... {size - 2 * n} bytes not kept ...]\n")
    assert _read(path, 100, "head") == "first line\n" + "\x00" * 89
    small = tmp_path / "api_stdout.log"
    small.write_bytes(b"ready\n\xff")
    assert _read(small, n, "ends") == "ready\n\ufffd"


def test_no_artifacts_folder_adds_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeSandbox(lambda call: ExecResult(False, 3, "", ""))
    monkeypatch.setattr("researcharena.scoring.artifacts.evaluator_sandbox", lambda: fake)
    assert asyncio.run(read_artifacts()) is None


def _cache_box(monkeypatch: pytest.MonkeyPatch, respond: Responder) -> FakeSandbox:
    fake = FakeSandbox(respond)
    monkeypatch.setattr("researcharena.environment.model_cache.sandbox_env", lambda: fake)
    return fake


@pytest.mark.dataset_download
@pytest.mark.parametrize(
    ("script", "message"),
    [
        (ExecResult(False, 2, "Traceback ...\n", "No space left"), "failed (2): Traceback"),
        (
            ExecResult(False, 1, 'MODEL_CACHE_RESULT={"problems": ["config.json: size 1"]}\n', ""),
            "failed (1): ['config.json: size 1']",
        ),
        (ExecResult(True, 0, "no result line\n", ""), "failed (0): no result line"),
    ],
)
def test_a_model_the_cache_script_cannot_put_in_place_stops_staging(
    monkeypatch: pytest.MonkeyPatch, script: ExecResult[str], message: str
) -> None:
    fake = _cache_box(monkeypatch, lambda call: script if "--spec" in call.script else None)
    with pytest.raises(ModelCacheError, match=re.escape(message)):
        asyncio.run(provision_models("utility_finetuning", "qwen2.5_0.5b", "auto"))
    assert len([c for c in fake.calls if "--spec" in c.script]) == 1
    assert fake.calls[-1].cmd == ["rm", "-f", MODEL_CACHE_SCRIPT]


@pytest.mark.dataset_download
def test_the_cache_script_that_cannot_be_prepared_runs_no_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def respond(call: Call) -> ExecResult[str] | None:
        return ExecResult(False, 1, "", "ro") if call.cmd[0] == "chmod" else None

    fake = _cache_box(monkeypatch, respond)
    with pytest.raises(ModelCacheError, match="preparing the model cache script failed: ro"):
        asyncio.run(provision_models(SETTING, "qwen2_5_3b_gpu", "auto"))
    assert [c.cmd[0] for c in fake.calls] == ["chmod"]


@pytest.mark.dataset_download
def test_model_cache_none_puts_nothing_in_place(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _cache_box(monkeypatch, lambda call: None)
    records = asyncio.run(provision_models(SETTING, "qwen2_5_3b_gpu", "none"))
    assert records == [{"repo_id": QWEN2_5_3B_INSTRUCT.repo_id, "skipped": True}]
    assert fake.calls == []
    with pytest.raises(ValueError, match="model_cache must be one of"):
        asyncio.run(provision_models(SETTING, "qwen2_5_3b_gpu", "always"))  # pyright: ignore[reportArgumentType]
