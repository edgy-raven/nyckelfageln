"""Trace boundaries, identity checks and pass schedule."""

import numpy
import pytest

from training import q_boost, recorded


def test_own_future_advantages_only_and_resampled_padding():
    m = dict(
        game_id=["g", "g", "g", "h", "g", "g"],
        kyoku_id=["a", "b", "a", "a", "a", "a"],
        actor=[0, 0, 1, 0, 0, 0],
        decision_index=[7, 7, 7, 7, 1, 4],
    )
    c = q_boost.Corrections(6)
    c.append(m, [-0.5, 1, 2, 3, 0.05, 0.1])
    c.finish()
    numpy.testing.assert_allclose(c.lookup(m, 6), [0, 0, 0, 0, 0.4, 0.5])
    sample = {k: numpy.asarray(v)[[5, 4, 4, 0]] for k, v in m.items()}
    numpy.testing.assert_allclose(c.lookup(sample, 3), [0.5, 0.4, 0.4, 0])
    sample["decision_index"][0] = 2
    with pytest.raises(ValueError, match="Missing"):
        c.lookup(sample, 3)


def test_duplicate_and_incomplete_scans_fail():
    m = dict(game_id=["g"], kyoku_id=["a"], actor=[1], decision_index=[2])
    c = q_boost.Corrections(2)
    c.append(m, [0.1])
    with pytest.raises(ValueError, match="Incomplete"):
        c.finish()
    c.append(m, [0.1])
    with pytest.raises(ValueError, match="Duplicate"):
        c.finish()


@pytest.mark.parametrize("weighted", [False, True])
def test_human_update_scores_only_the_sampled_batch(weighted):
    batch = dict(
        features={},
        head=[0, 0],
        legal=[],
        metadata={},
        local_count=2,
        chosen=[1, 2],
        focus_assignment=[0, 1],
    )

    def predict(features, head, legal, chosen):
        return numpy.array([[0.4, 1], [0.5, 1]])

    update = recorded.human_update(batch, predict if weighted else None)
    assert "metadata" not in update and "focus_assignment" not in update
    numpy.testing.assert_array_equal(update["q_adjustment"], [0, 0])
    assert ("frozen" in update) == weighted
    if weighted:
        numpy.testing.assert_allclose(update["frozen"], [[0.4, 1], [0.5, 1]])


def test_only_survival_loss_changes_and_observed_metrics_stay_fixed():
    import tensorflow as tf

    from log_dataset import scoring
    from model import critic, joint_settlement
    from tests.test_split_q import example

    layer, inputs = example()
    inputs = {k: tf.repeat(v, 2, axis=0) for k, v in inputs.items()}
    points = numpy.zeros((2, 40), numpy.int32)
    points[:, scoring.CELLS.index((0, 0, 1))] = 1000
    labels = joint_settlement.payment_labels(
        points=points,
        public=inputs,
        ending_kind=tf.zeros(2, tf.int32),
        ending_source=tf.zeros(2, tf.int32),
        ending_tenpai=tf.zeros((2, 4), tf.int32),
        boundary_event=tf.constant([1, 0]),
    )

    def metrics(adjustment):
        stats = layer.supervised_statistics(
            inputs, dict(labels, q_adjustment=tf.constant(adjustment))
        )
        return critic.metrics_from_statistics(stats)

    base = metrics([0.0, 0.0])
    immediate = metrics([10.0, 0.0])
    boosted = metrics([0.0, 10.0])
    for key in ("q_mse", "payment_nll", "survival_q_mse", "immediate_q_mse"):
        numpy.testing.assert_allclose(base[key], boosted[key])
    key = "conditional_q_mse"
    numpy.testing.assert_allclose(base[key], immediate[key])
    assert boosted[key] > base[key]


@pytest.mark.parametrize("weighted", [False, True])
def test_scan_reconciles_censored_rows_before_join(
    monkeypatch, tmp_path, weighted
):
    import tensorflow as tf

    from training import distributed, recorded_sampling

    group = distributed.LearnerGroup()
    monkeypatch.setattr(
        recorded_sampling, "layout", lambda *args, stripe: ([[0]], [2], 2, [7])
    )

    def stream(**kwargs):
        assert kwargs["with_censor_counts"]
        return [
            (tf.constant([], tf.int32), 2),
            (tf.constant([1]), 1),
            (tf.constant([4, 5]), 0),
            (tf.constant([], tf.int32), 1),
        ]

    monkeypatch.setattr(q_boost.training_data, "dataset", stream)

    def decode(raw):
        return dict(
            game_id=["g"] * 2,
            kyoku_id=["a"] * 2,
            actor=[0] * 2,
            decision_index=raw,
        ), dict(raw=raw)

    monkeypatch.setattr(q_boost, "decode", decode)
    seen = []

    def predict(raw):
        seen.append(raw.numpy().tolist())
        x = tf.cast(raw, tf.float32)
        return tf.stack([x, x, -x], 1) if weighted else x

    corrections = q_boost.scan(
        data=tmp_path,
        batch_size=2,
        group=group,
        root=tmp_path,
        predict=predict,
        weighted=weighted,
    )
    assert seen == [[1, 4], [5, 5]]
    assert corrections.size == 3
    assert corrections.censored == 4
    if weighted:
        meta = dict(
            game_id=["g"], kyoku_id=["a"], actor=[0], decision_index=[5]
        )
        _, frozen = corrections.lookup(meta, 1)
        numpy.testing.assert_array_equal(frozen, [[5, -5]])
    numpy.testing.assert_array_equal(corrections.values, [-9, -5, 0])


def test_pair_mean_ignores_the_number_of_singletons():
    import tensorflow as tf

    from log_dataset import scoring
    from model import critic, joint_settlement
    from tests.test_split_q import example

    layer, inputs = example()
    inputs = {k: tf.repeat(v, 4, axis=0) for k, v in inputs.items()}
    points = numpy.zeros((4, 40), numpy.int32)
    points[:, scoring.CELLS.index((0, 0, 1))] = 1000
    labels = joint_settlement.payment_labels(
        points=points,
        public=inputs,
        ending_kind=tf.zeros(4, tf.int32),
        ending_source=tf.zeros(4, tf.int32),
        ending_tenpai=tf.zeros((4, 4), tf.int32),
        boundary_event=tf.zeros(4, tf.int32),
    )
    labels.update(
        paired=tf.constant([True, True, False, False]),
        q_adjustment=tf.constant([1.0, 0.0, 0.0, 0.0]),
    )
    for count in (2, 4):
        stats = layer.supervised_statistics(
            inputs, labels, valid=tf.range(4) < count
        )
        metrics = critic.metrics_from_statistics(stats)
        numpy.testing.assert_allclose(metrics["paired_q_loss"], 1.0, rtol=1e-5)


def test_weighted_trace_blocks_keep_entire_seat_hands(monkeypatch):
    monkeypatch.setattr(q_boost, "TRACE_BLOCK", 2)
    m = dict(
        game_id=["g"] * 7,
        kyoku_id=["a", "b", "a", "b", "a", "c", "d"],
        actor=[0] * 7,
        decision_index=[2, 0, 1, 1, 0, 0, 2**32 - 1],
    )
    c = q_boost.Corrections(8, weighted=True)
    c.censored = 1
    values = numpy.arange(21, dtype=numpy.float32).reshape(7, 3)
    c.append(m, values)
    c.finish()
    trace, weights = c.lookup(m, 7)
    numpy.testing.assert_array_equal(trace, [0, -9, 0, 0, -6, 0, 0])
    numpy.testing.assert_array_equal(weights, values[:, 1:])


def test_gap_cache_preserves_identity_across_batches():
    table = q_boost.Corrections(3, weighted=True)
    rows = numpy.zeros((3, 3), numpy.float32)
    rows[:, 2] = 1
    rows[0, 1] = -0.125
    rows[1, 1] = 0.5
    rows[2, 1] = 0.25

    def metadata(ids):
        n = len(ids)
        return dict(
            game_id=["g"] * n,
            kyoku_id=[0] * n,
            actor=[0] * n,
            decision_index=ids,
        )

    table.append(metadata([2, 0]), rows[:2])
    table.append(metadata([1]), rows[2:])
    table.finish()
    _, frozen = table.lookup(metadata([1, 2, 1, 0]), 3)
    numpy.testing.assert_array_equal(frozen[:3], rows[[2, 0, 2], 1:])
    assert not frozen[3].any()


def test_candidate_regression_centers_legal_scores_and_detaches_teacher():
    import tensorflow as tf

    from training import imitation

    legal = tf.constant([[True, True, False], [False] * 3, [True] * 3])
    current = tf.Variable([[3.0, 5.0, 12.0], [1.0] * 3, [3.0, 4.0, 5.0]])
    teacher = tf.Variable([[1.0, 1.0, -9.0], [0.0] * 3, [1.0, 2.0, 3.0]])
    with tf.GradientTape() as tape:
        errors = imitation.candidate_regression(current, teacher, legal)
    gradient, frozen = tape.gradient(errors, [current, teacher])
    numpy.testing.assert_allclose(errors, [1, 0, 0])
    numpy.testing.assert_allclose(gradient, [[-1, 1, 0], [0] * 3, [0] * 3])
    assert frozen is None
