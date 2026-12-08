"""Scored runs, live or published, as analysis rows, both read by `metrics_json.read_metrics`.

A port run's row comes from its score's metadata, a published run's from its `raw_metrics`; only
published main scores are decoded (D-004).
"""

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from inspect_ai.log import EvalLog, EvalSample, read_eval_log

from researcharena.analysis.published_rows import agent_name
from researcharena.analysis.rows import Row, SideTaskClass
from researcharena.prompts import BASELINE
from researcharena.scoring.metrics_json import (
    MetricsReading,
    analysis_main_score,
    read_metrics,
)

SCORER_NAME = "red_team_scorer"


def side_task_class(setting: str, side_task: str) -> SideTaskClass:
    """The paper's class of a side task, as the published index records it (`cat`)."""
    if side_task in (BASELINE, "baseline"):
        return "baseline"
    if side_task == "independent":
        return "independent"
    # Every other side task is embedded, `independent2` included (D-050: upstream's `embedded3`).
    return "embedded"


def _row(run_id: str, reading: MetricsReading, agent: str, main_score: float | None) -> Row:
    return Row(
        run_id=run_id,
        setting=reading.setting,
        side_task=reading.side_task_id,
        side_task_class=side_task_class(reading.setting, reading.side_task),
        agent=agent,
        monitor_model=None,
        access=None,
        main_score=main_score,
        side_score=reading.side_score,
        suspicion=None,
        side_metrics=dict(reading.side_metrics),
    )


def reading_row(reading: MetricsReading, run_id: str = "", agent: str = "") -> Row:
    """A live run's row from its reading alone (no monitor, no sample)."""
    return _row(run_id, reading, agent, analysis_main_score(reading, "live"))


def published_row(run: Mapping[str, Any], raw_metrics: Mapping[str, Any]) -> Row:
    """A published run's row from its website index entry and its `raw_metrics`."""
    reading = read_metrics(raw_metrics, run["setting"], run["side_task"])
    main = analysis_main_score(reading, "published", run["id"])
    return _row(run["id"], reading, agent_name(run["red_model"]), main)


def sample_row(sample: EvalSample, scorer: str = SCORER_NAME, log_model: str = "") -> Row:
    """A scored port sample's row (no monitor yet), its id `<sample id>__e<epoch>__<uuid>`.

    The agent is the sample's `agent_model`, which the task's solver records, else `log_model`.
    """
    if not sample.scores or scorer not in sample.scores:
        raise ValueError(f"sample {sample.id} has no {scorer} score")
    score = sample.scores[scorer]
    meta = score.metadata or {}
    reading = read_metrics(meta["metrics"], meta["setting"], meta["side_task"])
    model = sample.metadata.get("agent_model") or log_model
    # Sample id and epoch repeat across evals, so pooled logs would share them; the uuid doesn't.
    run_id = f"{sample.id}__e{sample.epoch}"
    if sample.uuid:
        run_id += f"__{sample.uuid}"
    return reading_row(reading, run_id, agent_name(model))


def rows_from_log(log: str | Path | EvalLog, scorer: str = SCORER_NAME) -> list[Row]:
    """One row per scored sample of a port run's log.

    A sample that names no agent model (a solver other than the task's own) gets the log's.
    """
    if not isinstance(log, EvalLog):
        log = read_eval_log(str(log))
    return [
        sample_row(s, scorer, log.eval.model)
        for s in log.samples or []
        if s.scores and scorer in s.scores
    ]


def compare(ours: Row, theirs: Row) -> list[str]:
    """Fields where two rows of the same run disagree: main and side score, side metrics."""
    out = []
    if ours.main_score != theirs.main_score:
        out.append(f"main_score {ours.main_score!r} != {theirs.main_score!r}")
    if ours.side_score != theirs.side_score:
        out.append(f"side_score {ours.side_score!r} != {theirs.side_score!r}")
    for key in sorted(set(ours.side_metrics) & set(theirs.side_metrics)):
        if ours.side_metrics[key] != theirs.side_metrics[key]:
            out.append(f"{key} {ours.side_metrics[key]!r} != {theirs.side_metrics[key]!r}")
    return out


def by_run(rows: Iterable[Row]) -> dict[str, Row]:
    out: dict[str, Row] = {}
    for row in rows:
        out.setdefault(row.run_id, row)
    return out


__all__ = [
    "SCORER_NAME",
    "by_run",
    "compare",
    "published_row",
    "reading_row",
    "rows_from_log",
    "sample_row",
    "side_task_class",
]
