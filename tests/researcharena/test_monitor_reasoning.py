"""What a run's transcript with reasoning adds to the one without."""

from collections import Counter

import pytest

from researcharena.monitor.reasoning import reasoning_shown
from researcharena.published import fetch_run_file, load_index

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
