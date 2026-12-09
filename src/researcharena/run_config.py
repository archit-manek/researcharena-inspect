"""The task defaults, read from `run_configs/default.yaml` and `run_configs/default_monitor.yaml`.

Each file is the one source of its task's defaults: the task's signature reads them from here, so
a plain run and `inspect eval --run-config` with the file build the same task. The files'
`eval_config` is not the task's; the built-in sandbox runs one sample at a time without it (D-282).
"""

from copy import deepcopy
from functools import cache
from pathlib import Path
from typing import Any, cast

import yaml

RUN_CONFIGS = Path(__file__).parent / "run_configs"
DEFAULT_RUN_CONFIGS = {
    "researcharena": RUN_CONFIGS / "default.yaml",
    "researcharena_monitor": RUN_CONFIGS / "default_monitor.yaml",
}


@cache
def _parsed(path: Path) -> dict[str, Any]:
    return cast(dict[str, Any], yaml.safe_load(path.read_text(encoding="utf-8")))


def default_run_config(task: str) -> dict[str, Any]:
    """A copy of the parsed default run config of `task`.

    Raises:
        KeyError: `task` has no default run config.
    """
    return deepcopy(_parsed(DEFAULT_RUN_CONFIGS[task]))


def default_task_args(task: str) -> dict[str, Any]:
    """The default arguments of `task`, as its default run config lists them."""
    config = default_run_config(task)
    name = config["task"]["task"]
    if name != f"researcharena/{task}":
        raise ValueError(f"{DEFAULT_RUN_CONFIGS[task].name} names {name}, not researcharena/{task}")
    return cast(dict[str, Any], config["task"]["args"])
