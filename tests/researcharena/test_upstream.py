import subprocess
from pathlib import Path

import pytest

from researcharena_inspect import upstream
from researcharena_inspect.pins import PAPER_COMMIT, UPSTREAM_COMMIT
from researcharena_inspect.upstream import (
    CACHE_ENV_VAR,
    UpstreamCheckoutError,
    cache_root,
    upstream_dir,
)

pytestmark = pytest.mark.dataset_download


@pytest.mark.parametrize("commit", [UPSTREAM_COMMIT, PAPER_COMMIT])
def test_checkout_is_at_the_pinned_commit(commit: str) -> None:
    checkout = upstream_dir(commit)
    head = subprocess.run(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert head.stdout.strip() == commit
    assert (checkout / "src" / "prompt_builder.py").is_file()


def test_edited_checkout_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pristine = upstream_dir()
    monkeypatch.setenv(CACHE_ENV_VAR, str(tmp_path))
    assert cache_root() == tmp_path
    edited = tmp_path / UPSTREAM_COMMIT[:12]
    subprocess.run(["git", "clone", "--quiet", str(pristine), str(edited)], check=True)
    subprocess.run(
        ["git", "-C", str(edited), "checkout", "--quiet", "--detach", UPSTREAM_COMMIT], check=True
    )
    (edited / "run.sh").write_text("# edited\n", encoding="utf-8")
    with pytest.raises(UpstreamCheckoutError, match="local edits"):
        upstream_dir()


def _clone_from(pristine: Path, cache: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """First use in an empty cache, cloning from a local copy; returns the final path."""
    monkeypatch.setenv(CACHE_ENV_VAR, str(cache))
    monkeypatch.setattr(upstream, "UPSTREAM_REPO_URL", str(pristine))
    return cache / UPSTREAM_COMMIT[:12]


def test_first_use_never_leaves_an_unfinished_checkout_at_the_final_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Another process's first use, finding the final path, must find a finished checkout.
    final = _clone_from(upstream_dir(), tmp_path, monkeypatch)
    real_git = upstream._git
    steps: list[str] = []

    def git(*args: str, cwd: Path | None = None) -> str:
        if args[0] in ("clone", "checkout"):
            assert not final.exists(), f"{final} exists before its checkout is finished"
            steps.append(args[0])
        return real_git(*args, cwd=cwd)

    monkeypatch.setattr(upstream, "_git", git)
    assert upstream_dir() == final
    assert steps == ["clone", "checkout"]
    assert [p.name for p in tmp_path.iterdir()] == [final.name]  # no temporary folder left
    # The usual permissions, as a clone straight into place has: not the temporary folder's.
    direct = tmp_path / "direct"
    subprocess.run(["git", "init", "--quiet", str(direct)], check=True)
    assert final.stat().st_mode == direct.stat().st_mode


def test_a_checkout_another_process_finished_first_is_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pristine = upstream_dir()
    final = _clone_from(pristine, tmp_path, monkeypatch)
    real_git = upstream._git
    others: list[Path] = []

    def git(*args: str, cwd: Path | None = None) -> str:
        out = real_git(*args, cwd=cwd)
        if args[0] == "checkout" and not final.exists():
            # The other process renames its checkout into place while this one checks out.
            real_git("clone", "--quiet", "--no-checkout", str(pristine), str(final))
            real_git("checkout", "--quiet", "--detach", UPSTREAM_COMMIT, cwd=final)
            others.append(final)
        return out

    monkeypatch.setattr(upstream, "_git", git)
    assert upstream_dir() == final
    assert others == [final]  # the other process did get there first
    assert [p.name for p in tmp_path.iterdir()] == [final.name]
