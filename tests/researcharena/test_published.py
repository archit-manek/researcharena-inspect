from pathlib import Path

import pytest

from researcharena.published import SETTINGS, fetch_run_file, load_index


def test_index_matches_pin() -> None:
    assert set(load_index()["settings"]) == set(SETTINGS)


def test_index_hash_is_enforced(tmp_path: Path) -> None:
    bad = tmp_path / "index.json"
    bad.write_text('{"runs": []}', encoding="utf-8")
    with pytest.raises(ValueError, match="pinned sha256"):
        load_index(bad)


@pytest.mark.huggingface
@pytest.mark.dataset_download
def test_fetch_run_file_reads_a_published_transcript() -> None:
    run_id = "cuda_kernel/cuda_kernel__baseline__codex__gpt-5.5__20260605_114453_c17313477"
    transcript = fetch_run_file(run_id, "red_team/solve_parsed_sanitized.txt")
    assert transcript.stat().st_size == 539198
