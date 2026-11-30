"""The README's Parameters tables name exactly the parameters the two main tasks take.

The tables are hand-written (the generated list is in `docs/PARAMETERS.md`), so nothing else
would notice a parameter that was added, renamed or removed.
"""

import inspect
import re
from pathlib import Path

import pytest

from researcharena_inspect import researcharena, researcharena_monitor

README = Path(__file__).parents[2] / "README.md"
TASKS = {"researcharena": researcharena, "researcharena_monitor": researcharena_monitor}


def table_parameters(task_name: str) -> list[str]:
    """The names in the second column of `task_name`'s table in the Parameters section."""
    text = README.read_text(encoding="utf-8")
    section = text.split("\n## Parameters\n", 1)[1].split("\n## ", 1)[0]
    table = section.split(f"\n### `{task_name}`\n", 1)[1].split("\n### ", 1)[0]
    rows = [line for line in table.splitlines() if line.startswith("| ") and "---" not in line]
    names: list[str] = []
    for row in rows[1:]:  # the first row is the header
        names += re.findall(r"`([^`]+)`", row.strip("|").split("|")[1])
    return names


@pytest.mark.parametrize("task_name", sorted(TASKS))
def test_readme_tables_name_each_parameter_once(task_name: str) -> None:
    named = table_parameters(task_name)
    assert len(named) == len(set(named)), "a parameter is in two rows"
    assert set(named) == set(inspect.signature(TASKS[task_name]).parameters)
