"""D-282: the built-in sandbox's type runs one sandbox at a time, so samples take the GPU in turn."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import anyio
import pytest
from inspect_ai import Task, eval
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.util import sandbox
from inspect_ai.util._sandbox.registry import registry_find_sandboxenv

from researcharena import researcharena
from researcharena.environment.sandbox import GPU_SANDBOX, OneGpuDockerSandbox, sandbox_spec
from researcharena.task import CPU_IMAGE, red_team_sandbox
from tests.researcharena.upstream_redteam_pipeline import docker_available


@pytest.mark.dataset_download
def test_the_built_in_sandbox_is_one_at_a_time_and_a_given_one_is_not() -> None:
    assert sandbox_spec().type == sandbox_spec(evaluator=False).type == GPU_SANDBOX
    assert registry_find_sandboxenv(GPU_SANDBOX) is OneGpuDockerSandbox
    assert OneGpuDockerSandbox.default_concurrency() == 1
    assert researcharena().sandbox.type == GPU_SANDBOX  # type: ignore[union-attr]
    assert red_team_sandbox("docker", None).type == "docker"
    assert red_team_sandbox("k8s", "values.yaml").type == "k8s"


@dataclass
class Running:
    now: int = 0
    most: int = 0


@solver
def hold_the_sandbox(running: Running, seconds: float) -> Solver:
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        running.now += 1
        running.most = max(running.most, running.now)
        result = await sandbox().exec(["true"])
        assert result.success
        await anyio.sleep(seconds)
        running.now -= 1
        return state

    return solve


@pytest.mark.docker
@pytest.mark.slow
@pytest.mark.skipif(not docker_available(), reason="needs a running Docker daemon")
def test_samples_of_a_plain_run_take_the_sandbox_in_turn(tmp_path: Path) -> None:
    compose = tmp_path / "compose.yaml"
    compose.write_text(
        f'services:\n  default:\n    image: {CPU_IMAGE}\n    command: ["tail", "-f", "/dev/null"]\n'
        "    init: true\n    network_mode: none\n"
    )

    def most_at_once(sandbox_type: str, **options: Any) -> int:
        running = Running()
        task = Task(
            dataset=MemoryDataset([Sample(id=str(i), input="x") for i in range(3)]),
            solver=hold_the_sandbox(running, 4),
            sandbox=(sandbox_type, str(compose)),
        )
        [log] = eval(
            task,
            model="mockllm/model",
            log_dir=str(tmp_path / f"logs_{sandbox_type}_{len(options)}"),
            display="none",
            **options,
        )
        assert log.status == "success", log.error
        assert log.samples is not None
        assert len(log.samples) == 3
        return running.most

    assert most_at_once(GPU_SANDBOX) == 1
    assert most_at_once(GPU_SANDBOX, max_sandboxes=3) > 1
    assert most_at_once("docker") > 1
