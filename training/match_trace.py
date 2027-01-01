"""Own-hand action suffixes for duplicate-game Q targets."""

import struct
import zlib

import numpy as np

from log_dataset import boundary_outcomes, call_states, shanten

SIZE = call_states.ROW_DTYPE.itemsize
GREEDY = b"QT3"
MAGIC = b"QT4"
HEADER = struct.Struct("<3sQHBBH")


def recorded_choice(events, index, actor, head):
    """Return a visible head-local choice, skipping preempted responses."""
    i = boundary_outcomes.next_play(events, index)
    e = events[i]
    own = e.get("actor") == actor
    kind = e["type"]
    if head == 4:
        if e.get("reason") == "sanchaho":
            return 1
        while events[i]["type"] == "hora":
            if events[i]["actor"] == actor:
                return 1
            i += 1
        return 0
    if head == 3:
        if not own or kind not in ("ankan", "kakan"):
            return 0
        tile = e["consumed"][0] if kind == "ankan" else e["pai"]
        return 1 + shanten.base_id(tile)
    if head == 2:
        if not own or kind not in ("chi", "pon", "daiminkan"):
            if kind in ("hora", "chi", "pon", "daiminkan", "ryukyoku"):
                return None
            return 0
        if kind == "daiminkan":
            return 149
        cut = events[boundary_outcomes.next_play(events, i + 1)]
        assert cut["actor"] == actor and cut["type"] == "dahai"
        code = shanten.mjai_tile_code(cut["pai"])
        if kind == "pon":
            return 112 + code
        called = shanten.base_id(e["pai"])
        option = called - min(
            called, *(shanten.base_id(x) for x in e["consumed"])
        )
        return 1 + 37 * option + code
    declare = kind == "reach"
    if declare:
        e = events[boundary_outcomes.next_play(events, i + 1)]
    assert e["type"] == "dahai" and e["actor"] == actor
    return shanten.mjai_tile_code(e["pai"]) + 37 * declare


def decision(request, i, events):
    legal = request["legal"][i * 150 : (i + 1) * 150]
    if sum(legal) < 2:
        return None
    head = request["head"][i]
    action = recorded_choice(
        events, request["event"][i], request["seat"][i], head
    )
    if action is None or not legal[action]:
        return None
    raw = request["features"][i * SIZE : (i + 1) * SIZE]
    if (
        not head
        and np.frombuffer(raw, call_states.ROW_DTYPE)[0]["riichi_state"][0]
    ):
        return None
    calls = [
        j for j, owner in enumerate(request["post_call_owner"]) if owner == i
    ]
    options = bytes(request["post_call_option"][j] for j in calls)
    states = b"".join(
        request["post_call_features"][j * SIZE : (j + 1) * SIZE] for j in calls
    )
    return head, action, legal, raw, options, states


def pack(row, *, seed, hand, seat, actor, order, policy=None):
    tag = GREEDY if policy is None else MAGIC
    header = HEADER.pack(tag, seed, hand, seat, actor, order)
    if policy is None:
        return header + row
    return header + bytes([len(policy) // 5]) + policy + row


def split(payload):
    if len(payload) <= HEADER.size or payload[:3] not in (GREEDY, MAGIC):
        raise ValueError("Expected a full decision replay")
    key = HEADER.unpack_from(payload)[1:]
    if payload[:3] == GREEDY:
        return key, payload[HEADER.size :], None
    count = payload[HEADER.size]
    start = HEADER.size + 1
    end = start + 5 * count
    if not 1 <= count <= 150 or end >= len(payload):
        raise ValueError("Invalid behavior record")
    return key, payload[end:], payload[start:end]


def behavior(policies):
    dense = np.zeros((len(policies), 150), np.float32)
    for i, raw in enumerate(policies):
        n = len(raw) // 5
        dense[i, np.frombuffer(raw, np.uint8, count=n)] = np.frombuffer(
            raw, "<f4", offset=n
        )
    return dense


def boards(rows):
    _, _, _, states, options, children = zip(*rows)
    return call_states.from_request(
        dict(
            features=b"".join(states),
            post_call_features=b"".join(children),
            post_call_owner=np.repeat(
                np.arange(len(rows)), list(map(len, options))
            ),
            post_call_option=b"".join(options),
        )
    )


def prepare(path, *, group, root, predict, sizes):
    """Score every later decision once, summing within each player's hand."""
    import tensorflow as tf

    from training import forecast, match_learning, monitor, replay_mix

    size = sizes[group.rank]
    slots = np.repeat(np.arange(len(sizes)), sizes // np.gcd.reduce(sizes))
    examples = []
    policies = []
    sampled = []
    lengths = []
    hands = {}
    for unit in replay_mix.units(path):
        _, seed, hand, _, actor, _ = HEADER.unpack_from(unit[0])
        # Opponent forecasts need all four seats in the same rotation.
        if slots[(seed * 31 + hand * 7) % len(slots)] != group.rank:
            continue
        lengths.append(len(unit))
        for payload in unit:
            (s, h, seat, a, order), row, policy = split(payload)
            if (s, h, a) != (seed, hand, actor):
                raise ValueError(
                    "Matched actions span different hands or actors"
                )
            # Greedy games have a point-mass behavior policy, hence zero
            # correction. Only sampled games require an inference pass.
            if policy is not None:
                hands.setdefault((seed, seat, hand), []).append(
                    (order, actor, len(sampled))
                )
                sampled.append(len(examples))
                policies.append(policy)
            # Four seats produce millions of rows. Keep only compressed
            # observations resident while shuffling the four sweeps.
            examples.append(zlib.compress(row, 1))
    count = len(sampled)
    steps = (count + size - 1) // size
    maximum = int(group.maximum(tf.constant(steps, tf.int32)))
    gaps = np.empty((count, forecast.WIDTH), np.float32)
    stops = np.zeros((count, 4), bool)
    for start in range(0, maximum * size, size):
        if start % (128 * size) == 0 and group.control(root, 0)[0]:
            return None
        indices = sampled[start : start + size]
        if not indices:
            continue
        block = slice(start, start + len(indices))
        with tf.device("/CPU:0"):
            batch = match_learning.decode(
                tf.constant([zlib.decompress(examples[i]) for i in indices])
            )
            stops[block, 0] = forecast.ready_after(
                batch["features"], batch["chosen"]
            ).numpy()
            stops[block, 1:] = batch["labels"]["opponent_shanten"].numpy() == 0
        mu = behavior(policies[block])
        if not np.allclose(mu.sum(1), 1) or np.any(mu[~batch["legal"].numpy()]):
            raise ValueError("Invalid logged behavior distribution")
        gaps[block] = predict(
            logged=tf.constant(mu),
            **{
                k: batch[k]
                for k in ("features", "head", "legal", "chosen", "expert")
            },
        ).numpy()
        if not np.isfinite(gaps[block]).all():
            raise ValueError("Nonfinite match action gaps")
    # Store compact corrections only for sampled rows, once per fit.
    controls = np.empty((count, forecast.PACKED), np.float16)
    later = 0
    for chain in hands.values():
        chain.sort()
        later += len(chain) - len({actor for _, actor, _ in chain})
        forecast.backward(chain, gaps, stops, controls)
    adjust = np.zeros(len(examples), np.float32)
    adjust[sampled] = controls[:, 0]
    lookup = np.full(len(examples), -1, np.int32)
    lookup[sampled] = np.arange(count, dtype=np.int32)
    nonzero = {}
    for name, part in (
        ("event", forecast.EVENT),
        ("route", forecast.ROUTE),
        ("reach", forecast.REACH),
        ("yaku", forecast.YAKU),
        ("score", forecast.SCORE),
    ):
        nonzero[name] = int(np.count_nonzero(controls[:, part]))
    monitor.write_json(
        root / f"match-trace-{path.stem}-rank-{group.rank}.json",
        dict(
            rows=len(examples),
            pairs=lengths.count(2),
            critic=len(examples),
            sampled=len(policies),
            later_actions=later,
            forecast_nonzero=nonzero,
            nonzero=int(np.count_nonzero(adjust)),
            rms=float(np.sqrt(np.mean(adjust**2))),
        ),
    )
    zero = np.zeros(forecast.PACKED, np.float16)
    rows = (
        (raw, controls[i] if i >= 0 else zero)
        for raw, i in zip(examples, lookup.tolist(), strict=True)
    )
    return [tuple(next(rows) for _ in range(n)) for n in lengths]
