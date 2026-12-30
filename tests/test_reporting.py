"""JSON reports survive an interrupted evaluation and retain prior evidence."""

import json

from training import reporting


def test_reporting_resume_keeps_complete_rows_and_replaces_partial_tail(
    tmp_path,
):
    path = tmp_path / "metrics.jsonl"
    path.write_bytes(b'{"time":')
    reporting.write_metrics(
        tmp_path,
        stage="evaluation",
        step=4,
        metrics={"progress/completed_games": 4, "new/first": 0.25},
    )
    complete = path.read_bytes()
    with path.open("ab") as stream:
        stream.write(b'{"time":123,"stage":"evaluation","payload":"')
        stream.write(b"x" * 140000)
    reporting.write_metrics(
        tmp_path,
        stage="evaluation",
        step=8,
        metrics={"progress/completed_games": 8, "new/first": 0.375},
    )
    assert path.read_bytes().startswith(complete)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [row["step"] for row in rows] == [4, 8]
    assert rows[-1]["metrics"]["new/first"] == 0.375
    assert all(row["stage"] == "evaluation" and row["time"] > 0 for row in rows)
    # A newline-terminated invalid record is not an incomplete tail. Keep it
    # visible to the consumer instead of silently deleting corrupt evidence.
    with path.open("ab") as stream:
        stream.write(b"invalid complete record\n")
    preserved = path.read_bytes()
    reporting.write_metrics(
        tmp_path,
        stage="evaluation",
        step=12,
        metrics={"progress/completed_games": 12},
    )
    assert path.read_bytes().startswith(preserved)
    assert json.loads(path.read_text().splitlines()[-1])["step"] == 12


def test_rolling_throughput_and_stage_eta_exclude_duplicate_reports():
    progress = reporting.Throughput()
    assert progress.update(0, 0, 1000) == {}
    assert progress.update(100, 1, 1000) == {}
    metrics = progress.update(200, 2, 1000)
    assert metrics["positions_per_second"] == 100
    assert metrics["stage_eta_seconds"] == 8
    assert progress.update(200, 20, 1000) == metrics
    metrics = progress.update(1000, 10, 1000)
    assert metrics["positions_per_second"] == 100
    assert metrics["stage_eta_seconds"] == 0
