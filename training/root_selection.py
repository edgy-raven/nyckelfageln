"""Select counterfactual actions at human and match decisions."""

import numpy
import scipy.optimize
import tensorflow as tf

from log_dataset import call_states, focus_sampling
from model import actor as actor_layers
from model import critic, payment_scoring
from training import trainer

CATEGORIES = (
    "disagreement",
    "threat",
    "keiten",
    "calls",
    "riichi",
    "sakigiri",
)
MIN_Q_GAP = 0.25 / payment_scoring.OBJECTIVE_ST3_SCALE


def action_pair(features, head, legal, policy, category, preferred):
    """Compare the policy choice with a publicly identifiable alternative."""
    codes = numpy.flatnonzero(legal)
    if category == "calls":
        if head not in (2, 3):
            return None
        improving = focus_sampling.improving_call_choices(features)[head - 2]
        alternatives = codes[improving[codes]]
        if preferred != 0 and not improving[preferred]:
            return None
        if preferred != 0:
            return preferred, 0
    elif head not in (0, 1):
        return None
    elif category == "threat":
        if not focus_sampling.any_visible_threat(features):
            return None
        alternatives = codes[codes != preferred]
    elif category == "keiten":
        if not focus_sampling.late_near_tenpai(features):
            return None
        shanten = features["discard_action_all_shanten"][codes % 37]
        keep = shanten == shanten.min()
        alternatives = codes[keep != keep[codes == preferred][0]]
    elif category == "riichi":
        if head != 1:
            return None
        alternatives = codes[(codes >= 37) != (preferred >= 37)]
        counterpart = preferred + (37 if preferred < 37 else -37)
        if counterpart in alternatives:
            return preferred, counterpart
    else:
        raise ValueError(f"Unknown correction category: {category}")
    if not len(alternatives):
        return None
    return preferred, int(alternatives[policy[alternatives].argmax()])


def selections(
    *, features, head, legal, policy, preferred, values, sakigiri_actions
):
    """Collector eligibility shared by focused imitation and rollout roots."""
    selected = {}
    for category in CATEGORIES:
        if category == "disagreement":
            if head != 0:
                continue
            codes = numpy.flatnonzero(legal)
            best = int(codes[values[codes].argmax()])
            pair = (
                (preferred, best)
                if values[best] - values[preferred] >= MIN_Q_GAP
                else None
            )
        elif category == "sakigiri":
            pair = (
                tuple(int(action) for action in sakigiri_actions)
                if head == 0 and len(sakigiri_actions)
                else None
            )
        else:
            pair = action_pair(
                features=features,
                head=head,
                legal=legal,
                policy=policy,
                category=category,
                preferred=preferred,
            )
            if pair is not None and category == "calls":
                improving = focus_sampling.improving_call_choices(features)[
                    head - 2
                ]
                pair = (0, *numpy.flatnonzero(legal & improving))
        if pair is not None:
            assert legal[list(pair)].all()
            selected[category] = tuple(int(action) for action in pair)
    return selected


def category_pair(category, choices, values):
    """Largest valid category contrast; calls/sakigiri retain their anchor."""
    anchor = choices[-1] if category == "sakigiri" else choices[0]
    alternatives = choices[:-1] if category == "sakigiri" else choices[1:]
    return anchor, max(
        alternatives, key=lambda action: abs(values[action] - values[anchor])
    )


def choose(gaps, budget, seed):
    """Balance six category slots, maximizing gap without reusing a row."""
    generator = numpy.random.default_rng(seed)
    candidates = generator.permutation(
        numpy.flatnonzero(numpy.isfinite(gaps).any(axis=1))
    )
    count = min(budget, len(candidates))
    if not count:
        return numpy.empty(0, numpy.int32), numpy.empty(0, numpy.int32)
    order = generator.permutation(len(CATEGORIES))
    slots = numpy.resize(order, count)
    candidate_gaps = gaps[candidates][:, slots].T
    maximum = gaps[numpy.isfinite(gaps)].max()
    # A missing slot costs more than every possible real gap tradeoff.
    cost = numpy.where(
        numpy.isfinite(candidate_gaps),
        -candidate_gaps / max(1.0, maximum),
        2 * (count + 1),
    )
    cost = numpy.concatenate(
        (cost, numpy.full((count, count), count + 1.0)), axis=1
    )
    selected_slots, selected_rows = scipy.optimize.linear_sum_assignment(cost)
    assigned = {int(category): [] for category in order}
    available = numpy.ones(len(candidates), bool)
    for slot, row in zip(selected_slots, selected_rows):
        if row < len(candidates):
            assigned[int(slots[slot])].append(int(candidates[row]))
            available[row] = False
    # Redistribute impossible slots among categories still able to contribute.
    while sum(map(len, assigned.values())) < count:
        categories = [
            int(category)
            for category in order
            if numpy.isfinite(gaps[candidates[available], category]).any()
        ]
        category = min(categories, key=lambda category: len(assigned[category]))
        row = int(
            numpy.flatnonzero(available)[
                gaps[candidates[available], category].argmax()
            ]
        )
        assigned[category].append(int(candidates[row]))
        available[row] = False
    for category, rows in assigned.items():
        rows.sort(key=lambda row: gaps[row, category], reverse=True)
    selected = [
        (rows[rank], category)
        for rank in range(max(map(len, assigned.values())))
        for category, rows in assigned.items()
        if rank < len(rows)
    ]
    return tuple(
        numpy.asarray(values, numpy.int32) for values in zip(*selected)
    )


def focus_scorer(network):
    """Read current policy and all legal action Qs without training."""

    @tf.function(reduce_retracing=True)
    def predict(features, heads, legal):
        outputs = network.actor(features, training=False)
        policy = actor_layers.distribution(outputs, heads, legal)
        state = network.candidate_context(features, outputs)
        active = critic.active_candidates(features, outputs["selected"])
        active &= tf.gather(heads != 4, outputs["selected"][:, 0])
        selected = tf.boolean_mask(outputs["selected"], active)
        values = tf.cond(
            tf.shape(selected)[0] > 0,
            lambda: trainer.action_values(
                network=network,
                features=features,
                selected=selected,
                state=tf.boolean_mask(state, active),
                chunk_size=128,
            ),
            lambda: tf.zeros([tf.shape(heads)[0], 295], tf.float32),
        )
        return policy, critic.head_local_values(features, selected, values)

    def score(batch):
        features = {
            name: value.numpy() for name, value in batch["features"].items()
        }
        policies = []
        values = []
        for begin in range(0, len(batch["head"]), 64):
            indices = numpy.arange(begin, min(begin + 64, len(batch["head"])))
            policy, value = predict(
                {
                    name: tf.convert_to_tensor(value)
                    for name, value in call_states.select(
                        features, indices
                    ).items()
                },
                tf.gather(batch["head"], indices),
                tf.gather(batch["legal"], indices),
            )
            policies.append(policy.numpy())
            values.append(value.numpy())
        return numpy.concatenate(policies), numpy.concatenate(values)

    return score


def classify(batch, source, score):
    """Classify scores and witnesses into category/action masks."""
    policy, values = score(batch)
    heads = batch["head"].numpy()
    legal = batch["legal"].numpy()
    preferred = actor_layers.greedy_choices(policy, heads).numpy()
    features = {
        name: value.numpy()
        for name, value in call_states.base(batch["features"]).items()
    }
    metadata = {
        name: value.numpy() for name, value in batch["metadata"].items()
    }
    categories = numpy.zeros((len(heads), len(CATEGORIES)), bool)
    actions = numpy.zeros_like(legal, dtype=bool)
    gaps = numpy.full(categories.shape, -numpy.inf)
    for row, head in enumerate(heads):
        witness = (
            source.witness(
                game_id=metadata["game_id"][row].decode(),
                kyoku_id=metadata["kyoku_id"][row].decode(),
                decision_index=int(metadata["decision_index"][row]),
                actor=int(metadata["actor"][row]),
                phase=int(features["decision_phase"][row]),
            )
            if head == 0
            else None
        )
        selected = selections(
            features={name: value[row] for name, value in features.items()},
            head=int(head),
            legal=legal[row],
            policy=policy[row],
            preferred=int(preferred[row]),
            values=values[row],
            sakigiri_actions=witness[0] if witness is not None else (),
        )
        for category, choices in selected.items():
            categories[row, CATEGORIES.index(category)] = True
            actions[row, list(choices)] = True
            pair = category_pair(category, choices, values[row])
            gaps[row, CATEGORIES.index(category)] = abs(
                values[row, pair[0]] - values[row, pair[1]]
            )
    return categories, actions, gaps
