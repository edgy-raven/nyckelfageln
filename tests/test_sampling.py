"""Sampling predicates use public threats and actual shanten."""

import numpy

from log_dataset import call_states, focus_sampling
from training import root_selection


def test_closed_kan_does_not_count_as_an_open_threat():
    features = numpy.zeros((), call_states.ROW_DTYPE)
    features["meld_tiles"][:] = 37
    features["seat_wind"][:] = [0, 1, 2, 3]
    features["meld_type"][1, :3] = [1, 1, 4]
    features["meld_tiles"][1, :3] = [
        [0, 1, 2, 37],
        [9, 10, 11, 37],
        [18, 18, 18, 18],
    ]
    assert not focus_sampling.visible_threat(features, 1)
    features["meld_type"][1, 2] = 3
    assert focus_sampling.visible_threat(features, 1)
    features["meld_type"][1, 2] = 4
    features["opponent_discard_count"][1] = 9
    assert focus_sampling.visible_threat(features, 1)
    features["riichi_state"][2] = 1
    assert focus_sampling.visible_threat(features, 2)


def test_improving_calls_compare_unclipped_shanten_and_legal_choices():
    features = numpy.zeros((), call_states.ROW_DTYPE)
    features["self_efficiency"][0] = 4 / 8
    features["call_discard_legal"][:, :2] = 1
    features["call_discard_shanten"][:, :2] = [4, 5]
    improving, _ = focus_sampling.improving_call_choices(features)
    numpy.testing.assert_array_equal(
        numpy.flatnonzero(improving), [1, 38, 75, 112]
    )
    legal = numpy.zeros(150, bool)
    legal[[0, 1, 2]] = True
    assert root_selection.action_pair(
        features=features,
        head=2,
        legal=legal,
        policy=numpy.zeros(150),
        category="calls",
        preferred=1,
    ) == (1, 0)
    assert (
        root_selection.action_pair(
            features=features,
            head=2,
            legal=legal,
            policy=numpy.zeros(150),
            category="calls",
            preferred=2,
        )
        is None
    )


def test_late_hand_focus_requires_a_near_ready_family():
    features = {
        "live_wall_count": 16,
        "normal_self_shanten": 3,
        "chiitoitsu_self_shanten": 2,
        "kokushi_self_shanten": 5,
    }
    assert focus_sampling.late_near_tenpai(features)
    features["live_wall_count"] = 17
    assert not focus_sampling.late_near_tenpai(features)
    features.update(live_wall_count=16, chiitoitsu_self_shanten=3)
    assert not focus_sampling.late_near_tenpai(features)


def test_threat_roots_include_same_shanten_discards():
    features = numpy.zeros((), call_states.ROW_DTYPE)
    features["meld_tiles"][:] = 37
    features["live_wall_count"] = 40
    features["riichi_state"][1] = 1
    legal = numpy.zeros(37, bool)
    legal[:3] = True
    policy = numpy.zeros(37)
    policy[:3] = [0.2, 0.5, 0.3]
    assert "threat" in root_selection.CATEGORIES
    for shanten in (1, 3, 5):
        for name in (
            "normal_self_shanten",
            "chiitoitsu_self_shanten",
            "kokushi_self_shanten",
        ):
            features[name] = shanten
        features["discard_action_all_shanten"][:3] = [
            shanten,
            shanten,
            shanten + 1,
        ]
        for preferred, expected in ((0, (0, 1)), (2, (2, 1))):
            assert (
                root_selection.action_pair(
                    features=features,
                    head=0,
                    legal=legal,
                    policy=policy,
                    category="threat",
                    preferred=preferred,
                )
                == expected
            )
    features["riichi_state"][1] = 0
    assert (
        root_selection.action_pair(
            features=features,
            head=0,
            legal=legal,
            policy=policy,
            category="threat",
            preferred=0,
        )
        is None
    )
    features["riichi_state"][1] = 1
    features["discard_action_all_shanten"][:3] = 5
    assert root_selection.action_pair(
        features=features,
        head=0,
        legal=legal,
        policy=policy,
        category="threat",
        preferred=0,
    ) == (0, 1)


def test_collector_categories_select_actions_without_yaku_priorities():
    features = numpy.zeros((), call_states.ROW_DTYPE)
    features["meld_tiles"][:] = 37
    features["live_wall_count"] = 40
    for name in (
        "normal_self_shanten",
        "chiitoitsu_self_shanten",
        "kokushi_self_shanten",
    ):
        features[name] = 5
    features["discard_action_all_shanten"][:3] = [4, 4, 5]
    legal = numpy.zeros(150, bool)
    legal[:3] = True
    policy = numpy.zeros(150)
    policy[:3] = [0.6, 0.3, 0.1]
    values = numpy.zeros(150)
    arguments = dict(
        features=features,
        head=0,
        legal=legal,
        policy=policy,
        preferred=0,
        values=values,
        sakigiri_actions=(),
    )
    assert root_selection.selections(**arguments) == {}
    values[1] = root_selection.MIN_Q_GAP * 2
    assert root_selection.selections(**arguments) == {
        "disagreement": (0, 1),
    }
    features["riichi_state"][1] = 1
    assert root_selection.selections(**arguments) == {
        "disagreement": (0, 1),
        "threat": (0, 1),
    }
    values[:] = 0
    features["riichi_state"][1] = 0
    arguments["sakigiri_actions"] = (0, 2)
    assert root_selection.selections(**arguments) == {"sakigiri": (0, 2)}
    arguments["sakigiri_actions"] = ()
    features["live_wall_count"] = 16
    features["normal_self_shanten"] = 2
    assert root_selection.selections(**arguments) == {"keiten": (0, 2)}
    features["live_wall_count"] = 40
    legal[:] = False
    legal[[0, 37]] = True
    arguments["head"] = 1
    assert root_selection.selections(**arguments) == {"riichi": (0, 37)}
    legal[:] = False
    legal[[0, 1, 2]] = True
    features["self_efficiency"][0] = 4 / 8
    features["call_discard_legal"][0, :2] = 1
    features["call_discard_shanten"][0, :2] = [4, 5]
    arguments["head"] = 2
    assert root_selection.selections(**arguments) == {"calls": (0, 1)}


def test_category_balance_maximizes_gaps_and_redistributes_shortages():
    gaps = numpy.full((24, 6), -numpy.inf)
    for category in range(6):
        gaps[category * 4 : category * 4 + 4, category] = [1, 2, 3, 4]
    selected, assigned = root_selection.choose(gaps, 12, 941)
    numpy.testing.assert_array_equal(numpy.bincount(assigned), [2] * 6)
    assert len(set(selected)) == 12
    assert set(gaps[selected, assigned]) == {3, 4}
    assert len(set(assigned[:6])) == 6
    assert (gaps[selected[:6], assigned[:6]] == 4).all()

    # Reserve the only category-1 row rather than consuming it for category 0.
    overlap = numpy.full((6, 6), -numpy.inf)
    overlap[0, :2] = [100, 99]
    overlap[1, 0] = 90
    for category in range(2, 6):
        overlap[category, category] = 1
    selected, assigned = root_selection.choose(overlap, 6, 941)
    assert dict(zip(assigned, selected)) == {
        0: 1,
        1: 0,
        2: 2,
        3: 3,
        4: 4,
        5: 5,
    }

    gaps[:, 5] = -numpy.inf
    selected, assigned = root_selection.choose(gaps, 12, 941)
    assert len(selected) == len(set(selected)) == 12
    assert numpy.isfinite(gaps[selected, assigned]).all()
    assert set(numpy.bincount(assigned)) == {2, 3}
    assert root_selection.choose(gaps, 0, 941)[0].size == 0


def test_category_q_contrasts_keep_pass_and_recorded_cut():
    values = numpy.array([0.0, -3.0, 2.0])
    assert root_selection.category_pair("calls", (0, 1, 2), values) == (0, 1)
    assert root_selection.category_pair("sakigiri", (0, 1, 2), values) == (
        2,
        1,
    )
    assert root_selection.category_pair("threat", (0, 2), values) == (0, 2)
