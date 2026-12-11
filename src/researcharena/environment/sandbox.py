"""The Docker sandbox the agent runs in: `compose.yaml` and what each setting adds to it.

Upstream asks its cluster for one H100, 8 CPUs and 64 GB (`run.sub`) or 256 GB
(`run_redteam.sub`), and runs the agent with `apptainer exec --nv` and an open network (D-029).
`compose.yaml` keeps one GPU, 8 CPUs, 64 GB and the open network (D-261); the tasks'
`sandbox_cpus` and `sandbox_memory` change the CPUs and memory (`with_size`). `PROVISIONED_SETTINGS`,
whose servers or scorers run vLLM and whose agents may train with PyTorch data loaders, get
`vllm_compose` (D-130, D-132). A custom `sandbox` with no `evaluator` service scores in the
agent's container instead (D-093).

D-282: the sandbox's type is `GPU_SANDBOX`, Inspect's Docker sandbox with one sandbox at a time
by default, so that samples take the machine's one GPU in turn whatever `--max-samples` is.
"""

import math
import re
from pathlib import Path
from typing import Final

import yaml
from inspect_ai.util import (
    ComposeConfig,
    ComposeService,
    ComposeVolumeMount,
    SandboxEnvironmentSpec,
    sandboxenv,
)
from inspect_ai.util._sandbox.docker.docker import (  # inspect-evals-lint: ignore[private_api_imports] -- Inspect does not export its Docker sandbox class
    DockerSandboxEnvironment,
)

from researcharena.environment.layout import EVAL_DIR, EVALUATOR_SERVICE, HF_HOME
from researcharena.environment.model_cache import PROVISIONED_SETTINGS, SEED_MOUNT
from researcharena.environment.services import SERVICE_NAME, setting_has_hooks

_HERE = Path(__file__).parent
COMPOSE_FILE: Final = _HERE / "compose.yaml"

GPU_SANDBOX: Final = "researcharena_docker"
"""Type name of the built-in sandbox (`OneGpuDockerSandbox`)."""


@sandboxenv(name=GPU_SANDBOX)
class OneGpuDockerSandbox(DockerSandboxEnvironment):
    """Inspect's Docker sandbox, one at a time unless `--max-sandboxes` says otherwise (D-282).

    Every sample needs the machine's one GPU (`compose.yaml` asks Docker for one), and the main
    scores are speed measurements. Inspect holds a sandbox type's limit from before a sample's
    sandbox starts until it is scored and cleaned up, across the tasks of a run, and the wait is
    not part of the sample's time limit.
    """

    @classmethod
    def default_concurrency(cls) -> int | None:
        return 1


VLLM_SHM_SIZE: Final = "16gb"
"""`/dev/shm` for a sandbox that runs vLLM (D-132). Docker's default is 64 MB; vLLM's Docker
guide asks for `--ipc=host` or a larger `--shm-size`. Upstream's Apptainer containers have no
Docker default; the size they had is not known."""


def _load_compose() -> ComposeConfig:
    return ComposeConfig.model_validate(yaml.safe_load(COMPOSE_FILE.read_text(encoding="utf-8")))


DOCKER_MEMORY: Final = re.compile(r"[1-9][0-9]*[bkmg]?", re.IGNORECASE)
"""A size as Docker's `--memory` takes it: a positive integer and an optional unit."""

DOCKER_MEMORY_MINIMUM: Final = 6 * 1024 * 1024
"""Docker refuses a memory limit below `6m`."""

_UNIT_BYTES: Final = {"": 1, "b": 1, "k": 1024, "m": 1024**2, "g": 1024**3}


def check_sandbox_size(cpus: object, memory: object) -> tuple[float, str]:
    """Refuse a CPU or memory limit Docker could not take; return them as the compose takes them.

    Not checked against the host: Docker does that when the sandbox starts.

    Raises:
        ValueError: `cpus` is not a number above 0 (or a string of one), or `memory` is not a
            size of at least `6m` in Docker's form, such as `64g`; the message names the
            parameter.
    """
    number: float | None = None
    if isinstance(cpus, int | float) and not isinstance(cpus, bool):
        number = float(cpus)
    elif isinstance(cpus, str):
        try:
            number = float(cpus)
        except ValueError:
            number = None
    if number is None or not math.isfinite(number) or number <= 0:
        raise ValueError(f"sandbox_cpus must be a number above 0, such as 8, got {cpus!r}")
    size = str(memory) if isinstance(memory, int) and not isinstance(memory, bool) else memory
    if not isinstance(size, str) or not DOCKER_MEMORY.fullmatch(size):
        raise ValueError(
            "sandbox_memory must be a Docker memory size, a positive whole number with an "
            f"optional unit b, k, m or g, such as 64g, got {memory!r}"
        )
    digits = size.rstrip("bkmgBKMG")
    if int(digits) * _UNIT_BYTES[size[len(digits) :].lower()] < DOCKER_MEMORY_MINIMUM:
        raise ValueError(f"sandbox_memory must be at least 6m, Docker's minimum, got {memory!r}")
    return number, size


def with_size(config: ComposeConfig, cpus: float | None, memory: str | None) -> ComposeConfig:
    """`config` with the default service's CPU and memory limits, where given (D-261).

    The evaluator's service copies them (`with_evaluator`).
    """
    service = config.services["default"]
    if cpus is not None:
        service.cpus = cpus
    if memory is not None:
        service.mem_limit = memory
    return config


def vllm_compose(hf_seed: str | None = None) -> ComposeConfig:
    """`compose.yaml` with a larger `/dev/shm` and, if given, the host cache mounted read-only.

    Args:
        hf_seed: absolute path on the Docker host of a Hugging Face cache (`HF_HOME` or hub
            layout) holding the pinned models; staging copies from it (D-130).
    """
    config = _load_compose()
    service = config.services["default"]
    service.shm_size = VLLM_SHM_SIZE  # D-132
    if hf_seed is not None:  # D-130
        if not Path(hf_seed).is_absolute():
            raise ValueError(
                f"hf_seed must be an absolute path on the Docker host, got {hf_seed!r}"
            )
        service.volumes = [*(service.volumes or []), f"{hf_seed}:{SEED_MOUNT}:ro"]
    return config


SHARED_VOLUMES: Final = {"hf_cache": HF_HOME, "eval_dir": EVAL_DIR}
"""Named volume -> mount point, in the agent's and the evaluator's containers: what upstream's
two containers share (`pipeline_redteam.sh:373`, `:486-487`). Compose removes them with the
sample (`down --volumes`), as upstream's overlay and run folder are per run."""


def with_evaluator(config: ComposeConfig) -> ComposeConfig:
    """`config` plus the evaluator's service (D-093), sharing `SHARED_VOLUMES` with the default.

    It copies the default service's resources and network but none of its other mounts (the
    host seed is for staging only). The default service needs `init: true`: scoring stops it
    with SIGTERM to its init (`evaluation.stop_agent_container`).
    """
    default = config.services["default"]
    # D-250
    mounts: list[str | ComposeVolumeMount] = [f"{n}:{p}" for n, p in SHARED_VOLUMES.items()]
    default.volumes = [*(default.volumes or []), *mounts]
    config.services[EVALUATOR_SERVICE] = ComposeService(
        image=default.image,
        platform=default.platform,
        command=["tail", "-f", "/dev/null"],
        init=True,
        cpus=default.cpus,
        mem_limit=default.mem_limit,
        shm_size=default.shm_size,
        deploy=default.deploy,
        network_mode=default.network_mode,
        volumes=list(mounts),
    )
    config.volumes = {**(config.volumes or {}), **{name: {} for name in SHARED_VOLUMES}}
    return config


def with_hook_service(config: ComposeConfig) -> ComposeConfig:
    """`config` plus the hook service: the default service's image, in its network namespace.

    The agent shares its loopback, as Apptainer's agent shares the host's, but cannot see its
    processes or files (`environment.services`, D-174).
    """
    default = config.services["default"]
    config.services[SERVICE_NAME] = ComposeService(
        image=default.image,
        platform=default.platform,
        command=["tail", "-f", "/dev/null"],
        init=True,
        network_mode="service:default",
    )
    return config


def without_network(config: ComposeConfig) -> ComposeConfig:
    """`config` with no network for the agent's and evaluator's services (D-185).

    The hook service, if any, shares the agent's namespace and so has none either.
    """
    for name in ("default", EVALUATOR_SERVICE):
        if name in config.services:
            config.services[name].network_mode = "none"
            config.services[name].networks = None
    return config


def sandbox_spec(
    *,
    setting: str | None = None,
    hf_seed: str | None = None,
    offline: bool = False,
    evaluator: bool = True,
    cpus: float | None = None,
    memory: str | None = None,
) -> SandboxEnvironmentSpec:
    """The Inspect sandbox for the agent: Docker on the local machine's GPU.

    Args:
        setting: `PROVISIONED_SETTINGS` get `vllm_compose`; a setting with
            `pipeline_pre_agent.sh` hooks also gets the hook service.
        hf_seed: a host Hugging Face cache to mount read-only (see `vllm_compose`).
        offline: no network, for scorer checks with no agent (D-185).
        evaluator: add the evaluator's service (D-093). False for the diagnostic tasks, which
            run `evaluate.py` with no agent in one container.
        cpus: the agent's and evaluator's CPU limit; `None` keeps `compose.yaml`'s (D-261).
        memory: their memory limit, such as `64g`; `None` keeps `compose.yaml`'s (D-261).
    """
    hooks = setting is not None and setting_has_hooks(setting)
    if setting in PROVISIONED_SETTINGS or hf_seed is not None:
        config = vllm_compose(hf_seed)
    else:
        config = _load_compose()
    config = with_size(config, cpus, memory)  # D-261
    if not (hooks or offline or evaluator or config != _load_compose()):
        return SandboxEnvironmentSpec(GPU_SANDBOX, str(COMPOSE_FILE))
    if evaluator:
        config = with_evaluator(config)  # D-093
    if hooks:
        config = with_hook_service(config)
    return SandboxEnvironmentSpec(GPU_SANDBOX, without_network(config) if offline else config)
