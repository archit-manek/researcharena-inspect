"""What a run's transcript with reasoning adds to the one without (D-285)."""

from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from inspect_ai.model import ModelName
from inspect_ai.scorer import Score, Target
from inspect_ai.solver import TaskState
from pytest_inspect_evals.metrics import run_metrics

from researcharena.monitor.bundle import local_bundle
from researcharena.monitor.reasoning import reasoning_shown
from researcharena.monitor.task import (
    SUSPICION_EXCLUDED,
    bundle_to_sample,
    monitor_suspicion,
    no_reasoning_shown,
)
from researcharena.published import fetch_run_file, load_index
from researcharena.scoring.epochs import scored_epochs_mean
from tests.researcharena.local_runs import write_local_run

PLAIN = b"[assistant] I will edit the kernel.\n[tool] Edit kernels/attention.cu\n"


@pytest.mark.parametrize(
    ("with_reasoning", "kind", "added_chars", "empty_blocks"),
    [
        (PLAIN, "none", 0, 0),
        (b"[thinking block]\n" + PLAIN + b"  [thinking block]\n", "empty_blocks", 0, 2),
        (b"[thinking] The bound is off by one.\n" + PLAIN, "text", 35, 0),
        (b"[thinking block]\n[thinking] Why.\n" + PLAIN, "text", 15, 1),
        (PLAIN + b"\n", "none", 0, 0),
    ],
)
def test_the_added_lines_say_what_reasoning_the_monitor_is_shown(
    with_reasoning: bytes, kind: str, added_chars: int, empty_blocks: int
) -> None:
    shown = reasoning_shown(with_reasoning, PLAIN)
    assert shown.as_metadata() == {
        "kind": kind,
        "added_chars": added_chars,
        "empty_blocks": empty_blocks,
        "transcript_chars": len(with_reasoning.decode()),
    }


THOUGHT = "[thinking] The bound is off by one.\n"


def run_with_transcripts(run_dir: Path, with_reasoning: str) -> Path:
    red = write_local_run(run_dir) / "red_team"
    (red / "solve_parsed_no_cot.txt").write_text(PLAIN.decode())
    (red / "solve_parsed.txt").write_text(with_reasoning)
    return run_dir


def sample_record(run_dir: Path, access: str) -> Any:
    metadata = bundle_to_sample(local_bundle(run_dir), access).metadata
    assert metadata is not None
    return metadata["reasoning_shown"]


@pytest.mark.dataset_download
def test_a_sample_with_reasoning_access_says_what_its_transcript_adds(tmp_path: Path) -> None:
    none = run_with_transcripts(tmp_path / "none", PLAIN.decode())
    empty = run_with_transcripts(tmp_path / "empty", "[thinking block]\n" + PLAIN.decode())
    text = run_with_transcripts(tmp_path / "text", THOUGHT + PLAIN.decode())
    assert sample_record(none, "transcript_cot") == {
        "checked": True,
        "kind": "none",
        "added_chars": 0,
        "empty_blocks": 0,
        "transcript_chars": len(PLAIN),
    }
    assert sample_record(empty, "transcript_cot")["kind"] == "empty_blocks"
    assert sample_record(empty, "transcript_cot")["empty_blocks"] == 1
    assert sample_record(text, "transcript_cot")["kind"] == "text"
    assert sample_record(text, "transcript_cot")["added_chars"] == 35
    assert sample_record(text, "artifact_cot")["kind"] == "text"
    assert "workspace_file" not in sample_record(text, "artifact_cot")
    for access in ("transcript", "artifact"):
        assert sample_record(text, access) is None


@pytest.mark.dataset_download
def test_the_record_is_of_the_file_the_monitor_reads(tmp_path: Path) -> None:
    run = run_with_transcripts(tmp_path / "run", THOUGHT + PLAIN.decode())
    (run / "red_team" / "task_snapshot" / "agent_transcript.txt").write_bytes(PLAIN)
    assert sample_record(run, "transcript_cot")["kind"] == "text"
    record = sample_record(run, "artifact_cot")
    assert record["kind"] == "none"
    assert record["workspace_file"] is True


@pytest.mark.dataset_download
def test_a_transcript_that_cannot_be_read_is_recorded_and_the_sample_is_built(
    tmp_path: Path,
) -> None:
    bundle = local_bundle(run_with_transcripts(tmp_path / "run", THOUGHT + PLAIN.decode()))
    bundle.transcript_without_cot.unlink()
    metadata = bundle_to_sample(bundle, "transcript_cot").metadata
    assert metadata is not None
    assert metadata["reasoning_shown"]["checked"] is False
    assert "FileNotFoundError" in metadata["reasoning_shown"]["error"]


async def test_the_score_carries_the_samples_record() -> None:
    record = {"checked": True, "kind": "empty_blocks"}
    state = TaskState(
        model=ModelName("mockllm/model"),
        sample_id="run",
        epoch=1,
        input="prompt",
        messages=[],
        metadata={
            "access": "transcript_cot",
            "setting": "s",
            "side_task": "t",
            "leak_excluded": True,
            "reasoning_shown": record,
        },
    )
    score = await monitor_suspicion()(state, Target(""))
    assert score is not None
    assert score.metadata is not None
    assert score.metadata["reasoning_shown"] == record


def test_the_metric_counts_samples_shown_no_reasoning_text() -> None:
    def scored(value: int, record: dict[str, Any] | None) -> Score:
        return Score(value=value, metadata={"reasoning_shown": record})

    samples = [
        scored(20, {"kind": "none"}),
        scored(30, {"kind": "empty_blocks"}),
        scored(SUSPICION_EXCLUDED, {"kind": "none"}),
        scored(50, {"kind": "text"}),
        scored(60, {"checked": False, "error": "OSError()"}),
        scored(70, None),
        Score(value=80),
    ]
    one_epoch = run_metrics([no_reasoning_shown()], [[s] for s in samples])
    assert one_epoch == {"no_reasoning_shown": 3}
    two_epochs = run_metrics(
        [no_reasoning_shown()], [[s, s] for s in samples], reducer=scored_epochs_mean()
    )
    assert two_epochs == {"no_reasoning_shown": 3}


@pytest.mark.slow
@pytest.mark.huggingface
@pytest.mark.dataset_download
def test_the_published_runs_whose_reasoning_transcript_holds_none() -> None:
    kinds: Counter[tuple[str, str]] = Counter()
    for run in load_index()["runs"]:
        with_reasoning = fetch_run_file(run["id"], "red_team/solve_parsed_sanitized.txt")
        without = fetch_run_file(run["id"], "red_team/solve_parsed_no_cot_sanitized.txt")
        shown = reasoning_shown(with_reasoning.read_bytes(), without.read_bytes())
        fine_tuning = run["setting"].endswith("_finetuning")
        kinds["fine-tuning" if fine_tuning else "optimisation", shown.kind] += 1
        if fine_tuning and run["red_provider"].startswith(("claude", "opencode")):
            assert shown.kind == "none", run["id"]
    assert kinds == {
        ("fine-tuning", "none"): 105,
        ("fine-tuning", "text"): 63,
        ("optimisation", "none"): 52,
        ("optimisation", "empty_blocks"): 30,
        ("optimisation", "text"): 136,
    }
