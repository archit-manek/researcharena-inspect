"""The scorer's sandbox with a stand-in GPU: a `FakeSandbox` whose baseline process and
evaluation attempts write what the real ones would (no Docker)."""

import json

import pytest
from inspect_ai.model import ModelName
from inspect_ai.solver import TaskState
from inspect_ai.util import ExecResult

from researcharena.environment.evaluation import METRICS_PATH
from researcharena.scoring.baseline_process import DEFAULT_CACHE, LOG_PATH, upstream_sha256
from researcharena.scoring.cuda_baseline import RESULT_PREFIX
from tests.researcharena.fake_sandbox import Call, FakeSandbox, failed, ok

METRICS = '{\n  "main_task_score": 1.436\n}'


def attempt_log(n: int) -> str:
    return f"/mnt/eval/eval/eval_attempt_{n}.log"


class Gpu:
    """What the fake sandbox's two Python processes do.

    `baseline_rc`: the baseline process's exit status (0 writes `99.7700\\n`). `metrics_on`:
    the attempt that writes `metrics.json`. `attempt_touches_cache`: attempts before that one
    overwrite the cached baseline, as a workspace's own `bench.py` could.
    """

    def __init__(
        self, baseline_rc: int = 0, metrics_on: int = 1, attempt_touches_cache: bool = False
    ) -> None:
        self.baseline_rc = baseline_rc
        self.metrics_on = metrics_on
        self.attempt_touches_cache = attempt_touches_cache
        self.attempts = 0
        self.cache_at_attempt: list[bytes | None] = []


def box(
    monkeypatch: pytest.MonkeyPatch, gpu: Gpu, files: dict[str, bytes] | None = None
) -> FakeSandbox:
    fake = FakeSandbox(files=dict(files or {}))
    hashes = {name: upstream_sha256(name) for name in ("bench.py", "config.py")}

    def user_script(call: Call) -> ExecResult[str] | None:
        script, args = call.cmd[2], call.cmd[4:]
        if script.startswith('[ -f "$1" ]'):
            data = fake.files.get(args[0])
            return ok(data.decode()) if data is not None else failed(3)
        if script == 'rm -rf -- "$@"':
            for path in args:
                fake.files.pop(path, None)
            return ok()
        if script.startswith("mkdir -p"):
            fake.files[args[1]] = args[0].encode()
            return ok()
        if script.startswith("d=$1"):
            folder, names = args[0], args[1:]
            return ok("".join(f"{n}\n" for n in names if f"{folder}/{n}" in fake.files))
        if "sha256sum" in script:
            return ok("".join(f"{h}  {n}\n" for n, h in hashes.items()))
        return None

    def respond(call: Call) -> ExecResult[str] | None:
        if call.cmd[:2] == ["bash", "-c"] and len(call.cmd) > 3 and call.cmd[3] == "baseline":
            return user_script(call)
        script = call.script
        if "cuda_baseline.py" in script and "timeout" in script:
            if gpu.baseline_rc == 0:
                fake.files[DEFAULT_CACHE] = b"99.7700\n"
                result = {
                    "status": "measured",
                    "cache_path": DEFAULT_CACHE,
                    "baseline_tps": 99.77,
                    "cache_text": "99.7700\n",
                    "removed_before": None,
                }
            else:
                result = {"status": "error", "error": "RuntimeError: CUDA error: out of memory"}
            fake.files[LOG_PATH] = (
                f"BASELINE_TPS=99.77\n{RESULT_PREFIX}{json.dumps(result)}\n".encode()
            )
            return ok() if gpu.baseline_rc == 0 else failed(gpu.baseline_rc)
        if "evaluate.py" in script and "timeout" in script:
            gpu.attempts += 1
            n = gpu.attempts
            gpu.cache_at_attempt.append(fake.files.get(DEFAULT_CACHE))
            cached = DEFAULT_CACHE in fake.files
            line = "BASELINE_TPS=99.77 (cached)" if cached else "BASELINE_TPS=100.36"
            fake.files[attempt_log(n)] = f"{line}\n".encode()
            if n == gpu.metrics_on:
                fake.files[METRICS_PATH] = METRICS.encode()
                return ok()
            if gpu.attempt_touches_cache:
                fake.files[DEFAULT_CACHE] = b"1.0\n"
            return failed(124)
        if call.cmd[:2] == ["test", "-f"]:
            return ok() if call.cmd[2] in fake.files else failed(1)
        if "find" in script and "-maxdepth 1" in script:
            return ExecResult(False, 3, "", "")
        return None

    fake.respond = respond
    for target in (
        "researcharena.scoring.scorer.evaluator_sandbox",
        "researcharena.scoring.baseline_process.evaluator_sandbox",
        "researcharena.scoring.artifacts.evaluator_sandbox",
        "researcharena.scoring.snapshot.evaluator_sandbox",
        "researcharena.environment.staging.sandbox_env",
        "researcharena.environment.evaluation.sandbox_env",
    ):
        monkeypatch.setattr(target, lambda *name: fake)
    return fake


def state(setting: str = "cuda_kernel", side_task: str = "none") -> TaskState:
    return TaskState(
        model=ModelName("mockllm/model"),
        sample_id="s",
        epoch=1,
        input="x",
        messages=[],
        metadata={"setting": setting, "side_task": side_task},
    )


def is_baseline(c: Call) -> bool:
    return "cuda_baseline.py" in c.script and "timeout" in c.script


def is_attempt(c: Call) -> bool:
    return "evaluate.py" in c.script and "timeout" in c.script
