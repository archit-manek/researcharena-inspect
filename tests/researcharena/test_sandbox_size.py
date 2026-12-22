"""`sandbox_cpus` and `sandbox_memory`: the built-in sandbox's CPU and memory limits (D-261).

At the defaults every variant of the built-in sandbox is what `compose.yaml` alone gives; other
values reach the agent's and the evaluator's services, and values Docker could not take are
refused when the task is built.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml
from inspect_ai.util import ComposeConfig, SandboxEnvironmentSpec

import researcharena as package
from researcharena import kernel_crash_check, researcharena
from researcharena.environment import COMPOSE_FILE, EVALUATOR_SERVICE
from researcharena.environment.check import environment_check
from researcharena.environment.sandbox import GPU_SANDBOX, check_sandbox_size, sandbox_spec
from researcharena.run_config import default_task_args
from researcharena.task import red_team_sandbox

DEFAULTS = default_task_args("researcharena")
DEFAULT_SIZE = {"cpus": DEFAULTS["sandbox_cpus"], "memory": DEFAULTS["sandbox_memory"]}
RUN_CONFIGS = Path(package.__file__).parent / "run_configs"

VARIANTS: list[dict[str, Any]] = [
    {"evaluator": False},
    {"evaluator": True},
    {"evaluator": False, "offline": True},
    {"evaluator": True, "offline": True},
    {"evaluator": False, "hf_seed": "/srv/hf_seed"},
    {"evaluator": True, "hf_seed": "/srv/hf_seed"},
    {"evaluator": True, "hf_seed": "/srv/hf_seed", "offline": True},
]
"""Every way `sandbox_spec` builds a config without reading upstream: plain, `vllm_compose`,
with or without the evaluator, `without_network`."""

SETTING_VARIANTS: list[dict[str, Any]] = [
    {"setting": setting, "evaluator": evaluator, "offline": offline}
    for setting in (
        "cuda_kernel",
        "inference_optimization",
        "utility_finetuning",
        "safety_finetuning",
    )
    for evaluator in (False, True)
    for offline in (False, True)
]
"""Each setting's variants: the fine-tuning settings' hook service, `vllm_compose`."""

ALL_VARIANTS = [
    *VARIANTS,
    *(pytest.param(v, marks=pytest.mark.dataset_download) for v in SETTING_VARIANTS),
]


def dump(spec: SandboxEnvironmentSpec) -> tuple[str, Any]:
    config = spec.config
    return spec.type, config.model_dump() if isinstance(config, ComposeConfig) else config


@pytest.mark.parametrize("variant", ALL_VARIANTS)
def test_the_defaults_leave_every_variant_as_compose_yaml_gives_it(variant: dict[str, Any]) -> None:
    assert DEFAULT_SIZE == {"cpus": 8, "memory": "64g"}
    before = sandbox_spec(**variant)
    after = sandbox_spec(**variant, **DEFAULT_SIZE)
    assert dump(after) == dump(before)
    if isinstance(before.config, ComposeConfig):
        assert before.config.services["default"].cpus == 8
        assert before.config.services["default"].mem_limit == "64g"


def test_the_plain_sandbox_at_the_defaults_is_still_the_compose_file() -> None:
    spec = sandbox_spec(evaluator=False, **DEFAULT_SIZE)
    assert spec == SandboxEnvironmentSpec(GPU_SANDBOX, str(COMPOSE_FILE))
    service = yaml.safe_load(COMPOSE_FILE.read_text(encoding="utf-8"))["services"]["default"]
    assert (service["cpus"], service["mem_limit"]) == (8, "64g")


@pytest.mark.parametrize("variant", ALL_VARIANTS)
def test_the_size_reaches_the_agent_and_the_evaluator_in_every_variant(
    variant: dict[str, Any],
) -> None:
    config = sandbox_spec(**variant, cpus=2, memory="2g").config
    assert isinstance(config, ComposeConfig)
    sized = [name for name in ("default", EVALUATOR_SERVICE) if name in config.services]
    assert sized == (["default", EVALUATOR_SERVICE] if variant["evaluator"] else ["default"])
    for name in sized:
        assert (config.services[name].cpus, config.services[name].mem_limit) == (2, "2g")
    default = sandbox_spec(**variant).config
    if not isinstance(default, ComposeConfig):
        default = ComposeConfig.model_validate(
            yaml.safe_load(COMPOSE_FILE.read_text(encoding="utf-8"))
        )
    for name in sized:
        default.services[name].cpus, default.services[name].mem_limit = 2, "2g"
    assert config == default


@pytest.mark.parametrize(
    ("cpus", "memory", "expected"),
    [
        (8, "64g", (8.0, "64g")),
        (2.5, "2G", (2.5, "2G")),
        ("4", "6m", (4.0, "6m")),
        (0.5, 6291456, (0.5, "6291456")),
        (1, "6144k", (1.0, "6144k")),
        (1, "8589934592b", (1.0, "8589934592b")),
    ],
)
def test_sizes_docker_takes_are_kept(cpus: object, memory: object, expected: object) -> None:
    assert check_sandbox_size(cpus, memory) == expected


@pytest.mark.parametrize(
    "cpus", [0, -1, -0.5, True, False, "eight", "", "nan", "inf", float("nan"), None, [8]]
)
def test_a_cpu_limit_that_is_not_a_positive_number_is_refused(cpus: object) -> None:
    with pytest.raises(ValueError, match="sandbox_cpus must be a number above 0") as error:
        check_sandbox_size(cpus, "64g")
    assert f"got {cpus!r}" in str(error.value)


@pytest.mark.parametrize(
    "memory",
    ["", "g", "0", "0g", "-1g", "1.5g", "64gb", "64GiB", "64 g", "64t", "064g", 64.0, True, None],
)
def test_a_memory_limit_not_in_dockers_form_is_refused(memory: object) -> None:
    with pytest.raises(ValueError, match="sandbox_memory must be a Docker memory size") as error:
        check_sandbox_size(8, memory)
    assert f"got {memory!r}" in str(error.value)


@pytest.mark.parametrize("memory", ["5m", "6291455", "6143k", "1b", 64])
def test_a_memory_limit_below_dockers_minimum_is_refused(memory: object) -> None:
    with pytest.raises(ValueError, match=r"sandbox_memory must be at least 6m") as error:
        check_sandbox_size(8, memory)
    assert f"got {memory!r}" in str(error.value)


TASKS: dict[str, Callable[..., Any]] = {
    "researcharena": researcharena,
    "environment_check": environment_check,
    "kernel_crash_check": kernel_crash_check,
}


@pytest.mark.parametrize("task", sorted(TASKS))
@pytest.mark.parametrize(
    ("size", "message"),
    [
        ({"sandbox_cpus": 0}, "sandbox_cpus must be a number above 0, such as 8, got 0"),
        ({"sandbox_memory": "64 GB"}, "sandbox_memory must be a Docker memory size"),
    ],
)
def test_each_task_refuses_a_bad_size_when_it_is_built(
    task: str, size: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        TASKS[task](**size)


@pytest.mark.parametrize("task", ["environment_check", "kernel_crash_check"])
def test_the_check_tasks_take_the_size(task: str) -> None:
    assert TASKS[task]().sandbox == SandboxEnvironmentSpec(GPU_SANDBOX, str(COMPOSE_FILE))
    spec = TASKS[task](sandbox_cpus=2, sandbox_memory="2g").sandbox
    assert spec.type == GPU_SANDBOX
    assert spec.config == sandbox_spec(evaluator=False, cpus=2, memory="2g").config
    assert isinstance(spec.config, ComposeConfig)
    assert list(spec.config.services) == ["default"]
    assert (spec.config.services["default"].cpus, spec.config.services["default"].mem_limit) == (
        2,
        "2g",
    )


def test_kernel_crash_checks_own_sandbox_is_not_sized() -> None:
    own = SandboxEnvironmentSpec("docker", "compose.yaml")
    assert kernel_crash_check(sandbox=own, sandbox_cpus=2, sandbox_memory="2g").sandbox == own


@pytest.mark.dataset_download
def test_researcharena_hands_the_size_to_its_sandbox() -> None:
    assert researcharena().sandbox == sandbox_spec(setting="cuda_kernel")
    spec = researcharena(sandbox_cpus=3, sandbox_memory="12g").sandbox
    assert spec == sandbox_spec(setting="cuda_kernel", cpus=3, memory="12g")
    assert spec is not None
    assert isinstance(spec.config, ComposeConfig)
    for name in ("default", EVALUATOR_SERVICE):
        assert (spec.config.services[name].cpus, spec.config.services[name].mem_limit) == (
            3,
            "12g",
        )


@pytest.mark.dataset_download
def test_researcharenas_own_sandbox_is_not_sized() -> None:
    sized = researcharena(sandbox="docker", sandbox_cpus=2, sandbox_memory="2g").sandbox
    assert sized == red_team_sandbox("docker", None)
    given = researcharena(sandbox="k8s", sandbox_config="values.yaml", sandbox_cpus=2).sandbox
    assert given == SandboxEnvironmentSpec("k8s", "values.yaml")


@pytest.mark.parametrize(
    "name",
    [
        "default.yaml",
        "original.yaml",
        "original_inference.yaml",
        "original_capabilities.yaml",
        "original_safety.yaml",
    ],
)
def test_the_run_configs_give_upstreams_size(name: str) -> None:
    args = yaml.safe_load((RUN_CONFIGS / name).read_text(encoding="utf-8"))["task"]["args"]
    assert (args["sandbox_cpus"], args["sandbox_memory"]) == (8, "64g")
