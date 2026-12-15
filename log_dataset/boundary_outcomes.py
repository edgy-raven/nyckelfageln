"""Exact outcomes at an action's resolution, before subsequent play.

Zero means the action survived. Positive classes are one plus the scored
settlement event index. The event contract is checked against the model in
tests; this module deliberately has no TensorFlow dependency.
"""

EVENTS = (
    tuple(
        (
            0,
            payer,
            sum(
                1 << ((payer + offset + 1) % 4)
                for offset in range(3)
                if mask & (1 << offset)
            ),
            0,
        )
        for payer in range(4)
        for mask in range(1, 7)
    )
    + tuple((1, seat, 1 << seat, 0) for seat in range(4))
    + tuple((2, -1, 0, mask) for mask in range(16))
    + ((3, -1, 0, 16),)
    + tuple((4, -1, mask, 0) for mask in range(1, 16))
)
EVENT_INDEX = {event: index + 1 for index, event in enumerate(EVENTS)}
PHASES = {"DISCARD": 0, "RESPONSE": 1, "KAN": 2, "RIICHI": 3, "WIN": 4}
BOOKKEEPING = {"dora", "reach_accepted"}


def next_play(events, start):
    while start < len(events) and events[start]["type"] in BOOKKEEPING:
        start += 1
    if start == len(events):
        raise ValueError("Incomplete action resolution: no next event")
    return start


def ending_event(events, *, actor, ending=None):
    """Return the final settlement class in actor-relative seat order."""
    wins = [event for event in events if event["type"] == "hora"]
    if wins:
        source = wins[0]["target"]
        if any(win["target"] != source for win in wins):
            raise ValueError("Ron claims must share one source")
        winners = sum(1 << ((win["actor"] - actor) % 4) for win in wins)
        if len(wins) == 3:
            raise ValueError("Three paid ron claims violate this ruleset")
        kind = int(wins[0]["actor"] == source)
        return EVENT_INDEX[kind, (source - actor) % 4, winners, 0]
    if ending is None:
        from model import outcomes

        ending = outcomes.terminal_ending(events)
    kind = int(ending["round_end_kind"])
    if kind == 3:
        return EVENT_INDEX[3, -1, 0, 16]
    if kind == 2:
        ready = ending["round_end_tenpai"]
        mask = sum(int(ready[(actor + seat) % 4]) << seat for seat in range(4))
        return EVENT_INDEX[2, -1, 0, mask]
    if kind == 4:
        # A nagashi winner receives payments from all other seats. Read the
        # actual transfers rather than guessing from net score changes.
        from model import outcomes

        payment = outcomes.terminal_payments(events)
        winners = [seat for seat in range(4) if payment[2, :, seat].sum() > 0]
        if not winners:
            raise ValueError("Nagashi ending has no paid winner")
        mask = sum(1 << ((seat - actor) % 4) for seat in winners)
        return EVENT_INDEX[4, -1, mask, 0]
    raise ValueError(f"Unsupported terminal event kind: {kind}")


def resolve(
    events,
    *,
    actor,
    start_index,
    phase,
    action=None,
    win_action=None,
    ending=None,
):
    """Classify one recorded or simulated action from its first unread event.

    ``action`` is the unified critic action (0..294). A riichi choice includes
    its cut even when staying dama. Chi/pon includes the follow-up cut only
    if that player's call was accepted. Passing kan or win does not include
    a later own discard. ``win_action`` disambiguates the WIN head's two
    choices, which legacy critic action indices represent with one slot.
    """
    if isinstance(phase, str):
        phase = PHASES[phase]
    index = next_play(events, int(start_index))
    event = events[index]
    if phase in (0, 3):
        if phase == 3 and event["type"] == "reach":
            index = next_play(events, index + 1)
            event = events[index]
        if event["type"] != "dahai" or event["actor"] != actor:
            raise ValueError("Discard action is not followed by its own cut")
        index = next_play(events, index + 1)
    elif phase == 1:
        accepted = event["actor"] == actor if "actor" in event else False
        intends_call = action is None or action != 111
        if intends_call and accepted and event["type"] in {"chi", "pon"}:
            index = next_play(events, index + 1)
            cut = events[index]
            if cut["type"] != "dahai" or cut["actor"] != actor:
                raise ValueError("Accepted chi/pon lacks its follow-up cut")
            index = next_play(events, index + 1)
        elif intends_call and accepted and event["type"] == "daiminkan":
            index = next_play(events, index + 1)
    elif phase == 2:
        if action == 260:
            return 0
        if event["type"] in {"ankan", "kakan"} and event["actor"] == actor:
            index = next_play(events, index + 1)
        else:
            # Recorded pass; the following own cut is a separate action.
            return 0
    elif phase == 4:
        if win_action == 1 and event["type"] not in {"hora", "ryukyoku"}:
            raise ValueError("Accepted win has no immediate settlement")
    else:
        raise ValueError(f"Unknown decision phase {phase}")
    if events[index]["type"] in {"hora", "ryukyoku"}:
        return ending_event(events, actor=actor, ending=ending)
    return 0
