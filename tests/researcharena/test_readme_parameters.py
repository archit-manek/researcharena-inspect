"""The parameters the README's Parameters section names exist on the task it names them for.

The section is hand-written (the generated list is in `docs/PARAMETERS.md`), so nothing else
would notice a parameter that was renamed or removed.
"""

import inspect
import re
from pathlib import Path

import pytest

from researcharena import researcharena, researcharena_monitor

README = Path(__file__).parents[2] / "README.md"
TASKS = {"For the agent,": researcharena, "For the monitor,": researcharena_monitor}


@pytest.mark.parametrize("opening", sorted(TASKS))
def test_readme_names_only_real_parameters(opening: str) -> None:
    text = README.read_text(encoding="utf-8")
    section = text.split("\n## Parameters\n", 1)[1].split("\n## ", 1)[0]
    bullets = section.split(opening, 1)[1].split("\nFor the ", 1)[0]
    named = re.findall(r"^- `([^`]+)`:", bullets, re.MULTILINE)
    assert named, "the list names no parameter"
    assert set(named) <= set(inspect.signature(TASKS[opening]).parameters)
