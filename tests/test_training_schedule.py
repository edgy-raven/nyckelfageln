"""The supported schedule preserves checkpoint lineage and stop boundaries."""

import json
import subprocess
import sys
import types

import pytest

from training import run


def test_both_stages_use_scored_replay_and_distinct_seeds():
    args = types.SimpleNamespace(
        data="records",
        initial="accepted.weights.h5",
        replay="parent.gz",
        output="new-run",
        batch_size=5120,
        seed=941,
    )
    first, second = [
        dict(zip(cmd[3::2], cmd[4::2])) for cmd in run.stages(args)
    ]
    assert first == {
        "--stage": "unweighted",
        "--seed": "941",
        "--initial": args.initial,
        "--replay": args.replay,
        "--output": "new-run/unweighted",
        "--batch-size": "5120",
        "--data": args.data,
    }
    assert second == {
        **first,
        "--stage": "weighted",
        "--seed": "1041",
        "--initial": "new-run/unweighted/final.weights.h5",
        "--replay": "new-run/unweighted/replay-12.gz",
        "--output": "new-run/weighted",
    }


def test_failed_or_stopped_stage_never_advances(tmp_path, monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run",
            "--data",
            "records",
            "--initial",
            "accepted.weights.h5",
            "--output",
            str(tmp_path),
            "--replay",
            "parent.gz",
            "--batch-size",
            "128",
            "--seed",
            "941",
        ],
    )
    invoked = []

    def fail(command, check):
        assert check
        invoked.append(command)
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(run.subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        run.main()
    monkeypatch.setattr(
        run.subprocess, "run", lambda command, check: invoked.append(command)
    )
    run.main()
    assert len(invoked) == 2
    assert (
        json.loads((tmp_path / "schedule.json").read_text())[
            "external_policies"
        ]
        == []
    )


def test_training_rejects_conversion_sample_before_starting(tmp_path):
    from training import recorded

    (tmp_path / "dataset_summary.json").write_text(
        json.dumps({"temporal": {"sample": True}})
    )
    with pytest.raises(ValueError, match="complete dataset"):
        recorded.run(types.SimpleNamespace(data=tmp_path), None)


def test_post_match_restart_freezes_without_scan_then_awaits_replay(
    tmp_path, monkeypatch
):
    from unittest.mock import MagicMock

    from training import recorded

    (tmp_path / "dataset_summary.json").write_text(
        json.dumps(
            {
                "partition_counts": [384],
                "shard_manifest": [{"counts": [128]}] * 3,
            }
        )
    )
    root = tmp_path / "weighted"
    group = MagicMock(chief=False, replicas=1, rank=0)
    group.sum_counts.side_effect = lambda counts: counts
    monkeypatch.setattr(recorded.distributed, "LearnerGroup", lambda: group)
    monkeypatch.setattr(recorded.self_play, "initial_features", MagicMock())
    learner = MagicMock()
    monkeypatch.setattr(
        recorded, "build_learner", lambda *args: (learner, None, None)
    )
    monkeypatch.setattr(
        recorded.tf.config, "list_physical_devices", lambda name: []
    )
    events = []

    def refresh(teacher, network):
        events.append("freeze")

    def batches(**kwargs):
        events.append(("human", kwargs["exposure_budget"]))
        yield dict(global_count=128)

    def stop(group, root, path):
        events.append(("wait", path.name))
        return False

    monkeypatch.setattr(recorded, "await_replay", stop)
    monkeypatch.setattr(recorded.q_boost, "refresh", refresh)
    monkeypatch.setattr(recorded.recorded_data, "input_batches", batches)
    monkeypatch.setattr(recorded, "human_update", MagicMock())
    group.update.return_value = dict(trained_positions=128)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "recorded",
            "--stage",
            "weighted",
            "--initial",
            "teacher.weights.h5",
            "--post-match",
            "--seed",
            "1",
            "--data",
            str(tmp_path),
            "--output",
            str(root),
            "--batch-size",
            "128",
        ],
    )
    recorded.main()
    learner.optimizer.learning_rate.assign.assert_called_once_with(5e-6 / 256)
    assert events == ["freeze", ("human", 128), ("wait", "replay-1.gz")]


def test_match_fit_classifies_once_and_keeps_focused_pairs(
    tmp_path, monkeypatch
):
    from unittest.mock import MagicMock

    import numpy as np

    from training import match_learning as m

    local = [((1, 0), (2, 0)), ((3, 0),), ((4, 0),)]
    monkeypatch.setattr(m.match_trace, "prepare", lambda *a, **k: local)
    monkeypatch.setattr(m.recorded_sampling, "padding_record", lambda: None)
    monkeypatch.delenv("NYCK_LEARNER_BATCHES", raising=False)
    seen = []

    def batch(rows, paired, size, padding):
        ids = np.array([r[0] for r in rows])
        return dict(features=ids)

    def update(mode, b, root):
        ids = b["features"]
        seen.append(sorted(ids))
        assert set(b) == {"features"}
        return {"trained_positions": len(ids)}

    monkeypatch.setattr(m, "batch_rows", batch)
    group = MagicMock(rank=0, replicas=1, chief=False)
    group.sum_counts.side_effect = group.maximum.side_effect = lambda x: x
    group.control.return_value = (False, 0)
    group.update.side_effect = update
    classify = MagicMock(side_effect=lambda b: b["features"][:, None] == 2)
    monkeypatch.setattr(m.focus_categories, "classify", classify)
    learner = MagicMock()
    learner.match_optimizer.iterations.numpy.return_value = 254
    kwargs = dict(
        path=tmp_path / "replay.gz",
        group=group,
        root=tmp_path,
        predict=None,
        learner=learner,
        batch_size=4,
        seed=7,
        warmup_steps=256,
    )
    result = m.fit(**kwargs)
    assert seen == [[1, 2, 3, 4], [1, 2], [1, 2], [1, 2, 3, 4]]
    rates = learner.match_optimizer.learning_rate.assign.call_args_list
    assert [c.args[0] for c in rates] == [2.5e-6 * 255 / 256] + [2.5e-6] * 3
    classify.assert_called_once()
    assert (result["rows"], result["pairs"], result["critic"]) == (12, 4, 12)

    for budget, expected in [(12, [[1, 2, 3, 4], [1, 2]]), (6, [[1, 2, 3, 4]])]:
        seen.clear()
        fit = m.fit(**kwargs, exposure_budget=budget)
        assert seen == expected
        assert fit["rows"] == sum(map(len, expected))
    seen.clear()
    with pytest.raises(ValueError, match="exhaust"):
        m.fit(**kwargs, exposure_budget=4)
    assert not seen


def test_pipelined_replay_consumes_both_opening_archives_then_match_one(
    tmp_path,
):
    from training import recorded

    initial = tmp_path / "opening-a.gz"
    queued = tmp_path / "opening-b.gz"
    assert [
        recorded.replay_for_pass(tmp_path, initial, queued, i)
        for i in range(1, 5)
    ] == [initial, queued, tmp_path / "replay-1.gz", tmp_path / "replay-2.gz"]
