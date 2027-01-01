"""Sample complete legal moves with a shared draw across seat rotations."""

import numpy as np

TEMPERATURE = 1.0


def choose(request, outputs, row, *, actions, seed):
    candidates = sorted(actions.policy_candidates(request), key=lambda c: c[1])
    if not candidates:
        return None, {}, None
    name = candidates[0][0]
    ids = np.array([c[1] for c in candidates], dtype=np.uint8)
    logits = np.asarray(outputs[name][row, ids], dtype=np.float64)
    weights = np.exp((logits - logits.max()) / TEMPERATURE)
    p = weights / weights.sum()
    head = actions.TRAIN_POLICY_HEADS.index(name)
    # Keep sampling independent of RNG consumed choosing physical tile copies.
    rng = np.random.default_rng([*seed, head, 0xD09])
    index = rng.choice(len(p), p=p)
    _, code, action, meta = candidates[index]
    packed = ids.tobytes() + p.astype("<f4").tobytes()
    _, actor, event = seed
    return action, meta, [event, actor, head, int(code), packed.hex()]
