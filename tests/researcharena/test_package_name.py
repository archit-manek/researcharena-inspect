"""The package's name is the same everywhere it is declared, and Inspect finds the tasks by it.

The package was renamed once. These checks fail if a stale branch brings a second package back
under `src/`, if `pyproject.toml` or the template's answers name another package, or if
`inspect eval <package>/<task>` would no longer find a task listed in `eval.yaml`.
"""

import json
import subprocess
import sys
import tomllib
from importlib.metadata import entry_points
from importlib.util import find_spec
from pathlib import Path

import pytest
import yaml

from researcharena.environment.image import IMAGE_REPOSITORY

ROOT = Path(__file__).resolve().parents[2]
PYPROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def package_name() -> str:
    """The one package under `src/`, leaving out build metadata, caches and hidden files."""
    packages = [
        p.name
        for p in (ROOT / "src").iterdir()
        if p.is_dir()
        and not p.name.endswith(".egg-info")
        and p.name != "__pycache__"
        and not p.name.startswith(".")
    ]
    assert len(packages) == 1, f"src/ should hold one package, not {sorted(packages)}"
    return packages[0]


def eval_yaml_tasks() -> list[str]:
    eval_yaml = ROOT / "src" / package_name() / "eval.yaml"
    return [t["name"] for t in yaml.safe_load(eval_yaml.read_text(encoding="utf-8"))["tasks"]]


def test_src_holds_one_package() -> None:
    """A second folder under `src/` would be a second package in the wheel."""
    package_name()


def test_pyproject_registers_the_package_under_its_own_name() -> None:
    """The entry point's name is the prefix of `inspect eval <prefix>/<task>`, and `packages.find`
    decides what goes in the wheel; both must name the package that is there."""
    package = package_name()
    assert PYPROJECT["project"]["entry-points"]["inspect_ai"] == {package: package}
    assert PYPROJECT["tool"]["setuptools"]["packages"]["find"]["include"] == [f"{package}*"]


def test_template_answer_gives_the_package_name() -> None:
    """The template derives the package name from `eval_name`, with `-` made `_`. A wrong answer
    would render another package name into the files a template update manages."""
    answers = yaml.safe_load((ROOT / ".copier-answers.yml").read_text(encoding="utf-8"))
    assert answers["eval_name"].replace("-", "_") == package_name()


def test_repository_url_is_the_repo_that_publishes_the_image() -> None:
    """The template would derive the repository and issues URLs from `eval_name` too, which is no
    longer the repo's name; the image path names the real repo."""
    host, owner, repo, *_ = IMAGE_REPOSITORY.split("/")
    assert host == "ghcr.io"
    urls = PYPROJECT["project"]["urls"]
    assert urls["Repository"] == f"https://github.com/{owner}/{repo}"
    assert urls["Issues"] == f"{urls['Repository']}/issues"


def test_installed_entry_points_are_the_package_and_nothing_stale() -> None:
    """Inspect reads the installed entry points, not `pyproject.toml`. The package must be
    installed under its own name, and every `inspect_ai` entry point must name a module that
    exists: metadata left from before a rename (a `src/*.egg-info`) still offers the old name, and
    Inspect warns on every run that it cannot load it. Modules are looked up, not imported."""
    package = package_name()
    assert [ep.value for ep in entry_points(group="inspect_ai", name=package)] == [package]
    stale = [
        f"{ep.name} = {ep.value}"
        for ep in entry_points(group="inspect_ai")
        if find_spec(ep.module.split(".")[0]) is None
    ]
    assert not stale, (
        f"inspect_ai entry points name modules that do not exist: {stale}. Delete the stale "
        "src/*.egg-info and build/, then run `uv sync`."
    )


# `registry_lookup` is private, but it is the lookup `inspect eval <package>/<task>` runs
# (`inspect_ai._eval.loader`), and it returns the task function without building the task; no
# public API resolves a name. It loads the package through its entry point, as the CLI does.
LOOKUP = """
import json, sys
from inspect_ai._util.registry import registry_lookup
package, tasks = sys.argv[1], sys.argv[2:]
print(json.dumps({t: registry_lookup("task", f"{package}/{t}") is not None for t in tasks}))
"""


@pytest.fixture(scope="module")
def found_by_inspect() -> dict[str, bool]:
    """Whether Inspect finds each `eval.yaml` task as `<package>/<task>`, asked in a fresh
    interpreter. In this one the answer would be wrong: pytest's `pythonpath` puts `src/` first,
    so Inspect reads the package's `src/*.egg-info`, takes it for not installed and registers its
    tasks without the prefix."""
    result = subprocess.run(
        [sys.executable, "-I", "-c", LOOKUP, package_name(), *eval_yaml_tasks()],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(result.stdout.splitlines()[-1])


@pytest.mark.parametrize("task_name", eval_yaml_tasks())
def test_inspect_finds_each_task_by_package_and_name(
    task_name: str, found_by_inspect: dict[str, bool]
) -> None:
    """Each task in `eval.yaml` is found as `inspect eval <package>/<task>` would look it up."""
    assert found_by_inspect[task_name]
