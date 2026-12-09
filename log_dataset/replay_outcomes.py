"""Normalize replay endings and extract observed settlement labels."""

import numpy

from model import payment_scoring


def normalize_draw_payments(events):
    """Remove native draw deltas' already-paid riichi deposits.

    Nagashi and zero-transfer exhaustive draws can retain the per-seat
    deposit delta. MJAI reach_accepted already accounts for that payment.
    Accept only the observed, conservation-checked native defect.
    """
    for event in events:
        if event["type"] == "start_kyoku":
            deposits = [0] * 4
        elif event["type"] == "reach_accepted":
            deposits[event["actor"]] += 1000
        elif event["type"] == "ryukyoku" and sum(event["deltas"]):
            corrected = [
                delta + deposit
                for delta, deposit in zip(event["deltas"], deposits)
            ]
            if sum(corrected) or not (
                event["reason"] == "nagashimangan"
                or (
                    event["reason"] == "exhaustive_draw"
                    and corrected == [0] * 4
                )
            ):
                raise ValueError(f"Invalid native draw payment: {event}")
            event["deltas"] = corrected


def normalize_recorded_endings(events):
    """Recover omitted draw/abort deposits from next-round accounting.

    Annotate the existing terminal event, preserving every decision index.
    Declarations interrupted before payment retain their unpaid deposits.
    """
    start = None
    for index, event in enumerate(events):
        if event["type"] not in ("start_kyoku", "end_game"):
            continue
        if start is not None:
            hand = events[start:index]
            declared = {
                row["actor"]
                for row in hand
                if row["type"] in ("reach", "reach_accepted")
            }
            accepted = {
                row["actor"] for row in hand if row["type"] == "reach_accepted"
            }
            ending = next(
                row
                for row in reversed(hand)
                if row["type"] in ("hora", "ryukyoku")
            )
            if ending["type"] == "ryukyoku" and declared - accepted:
                if "scores" not in event:
                    raise ValueError("Missing riichi score evidence")
                change = numpy.array(event["scores"]) - hand[0]["scores"]
                missing = (
                    change
                    - ending["deltas"]
                    + 1000
                    * numpy.array([seat in accepted for seat in range(4)])
                )
                if not all(
                    (
                        value in (0, -1000)
                        if seat in declared - accepted
                        else value == 0
                    )
                    for seat, value in enumerate(missing)
                ):
                    raise ValueError("Inconsistent riichi accounting")
                recovered = set(numpy.flatnonzero(missing == -1000).tolist())
                if event["type"] == "start_kyoku":
                    assert event["kyotaku"] == (
                        hand[0]["kyotaku"] + len(accepted | recovered)
                    )
                ending["missing_riichi_acceptances"] = sorted(recovered)
                if len(accepted | recovered) == 4:
                    assert ending["deltas"] == [0] * 4
                    if "reason" in ending:
                        assert ending["reason"] == "suucha_riichi"
                    ending["reason"] = "suucha_riichi"
        start = index if event["type"] == "start_kyoku" else None


def terminal_payments(events):
    """Typed ron/tsumo/draw/bank transfers, without honba, including pao."""
    result = numpy.zeros(
        (len(payment_scoring.PAYMENT_TYPES), 4, 4), dtype=numpy.int32
    )
    honba = 0
    for event in events:
        if event["type"] == "start_kyoku":
            hand_start = event
            live_wall = 70
            nagashi = [True] * 4
            declarations = set()
            accepted = set()
            honba = event.get("honba", 0)
        elif event["type"] == "tsumo":
            live_wall -= 1
        elif event["type"] == "dahai":
            nagashi[event["actor"]] &= (
                len(event["pai"]) == 1 or event["pai"][0] in "19"
            )
        elif event["type"] in ("chi", "pon", "daiminkan"):
            nagashi[event["target"]] = False
        elif event["type"] == "reach":
            declarations.add(event["actor"])
        elif event["type"] == "reach_accepted":
            declarations.add(event["actor"])
            accepted.add(event["actor"])
            result[3, event["actor"], event["actor"]] -= 1000
        elif event["type"] == "hora":
            winner = event["actor"]
            delta = event["deltas"]
            payers = [seat for seat in range(4) if delta[seat] < 0]
            for payer in payers:
                if event["target"] == winner:
                    # Tenhou pao tsumo charges one seat all three shares.
                    bonus = 300 * honba // len(payers)
                else:
                    # Split pao ron charges honba only to the liable seat,
                    # which is the payer other than the discarder.
                    bonus = (
                        300
                        * honba
                        * (len(payers) == 1 or payer != event["target"])
                    )
                result[int(event["target"] == winner), payer, winner] += (
                    -delta[payer] - bonus
                )
            result[3, winner, winner] += sum(delta)
            honba = 0
        elif event["type"] == "ryukyoku":
            recovered = set(event.get("missing_riichi_acceptances", ()))
            if event.get("reason") == "suucha_riichi":
                assert len(declarations) == 4
                recovered |= declarations
            for actor in recovered - accepted:
                result[3, actor, actor] -= 1000
            delta = numpy.array(event["deltas"])
            if numpy.any(numpy.abs(delta) > 3000) and (
                event.get("reason") not in (None, "nagashimangan")
                or ("reason" not in event and live_wall != 0)
            ):
                raise ValueError(f"Invalid non-nagashi draw payment: {event}")
            if event.get("reason") == "nagashimangan" or (
                "reason" not in event
                and (
                    numpy.any(numpy.abs(delta) > 3000)
                    or (live_wall == 0 and all(nagashi))
                )
            ):
                # Native deltas net simultaneous mangan transfers. Preserve
                # their gross directed payments, including winner-to-winner
                # transfers; equal splitting corrupts dealer/nondealer wins.
                payment = (
                    ((delta > 0) | numpy.all(delta == 0))[None]
                    * (1 - numpy.eye(4, dtype=numpy.int32))
                    * numpy.where(
                        (numpy.arange(4)[:, None] == hand_start["oya"])
                        | (numpy.arange(4)[None] == hand_start["oya"]),
                        4000,
                        2000,
                    )
                )
                if not numpy.array_equal(
                    payment.sum(0) - payment.sum(1), delta
                ):
                    raise ValueError(f"Invalid nagashi payment: {event}")
                result[2] += payment
                continue
            losers = numpy.flatnonzero(delta < 0)
            winners = numpy.flatnonzero(delta > 0)
            for loser in losers:
                for winner in winners:
                    result[2, loser, winner] += -delta[loser] // len(winners)
    return result


def terminal_ending(events):
    """Observed ending kind, ron source and draw readiness for one hand.

    Kinds are ron, tsumo, exhaustive draw, abort and nagashi (0 through 4).
    Input draw deltas must already be normalized by normalize_draw_payments.
    Only final concealed tile counts are reconstructed; no decisions replay.
    """
    from log_dataset import shanten

    ending = next(
        event
        for event in reversed(events)
        if event["type"] in ("hora", "ryukyoku")
    )
    if ending["type"] == "hora":
        kind = int(ending["actor"] == ending["target"])
    elif "reason" not in ending:
        kan_actors = [
            event["actor"]
            for event in events
            if event["type"] in ("ankan", "kakan", "daiminkan")
        ]
        # Abort rules take precedence even when the fourth kan/riichi
        # coincides with the last wall draw. Archives omit the draw reason.
        if (len(kan_actors) >= 4 and len(set(kan_actors)) > 1) or sum(
            event["type"] == "reach_accepted" for event in events
        ) == 4:
            kind = 3
        elif terminal_payments(events)[2].sum() > 3000:
            kind = 4
        else:
            kind = (
                2
                if sum(event["type"] == "tsumo" for event in events) == 70
                else 3
            )
    elif ending["reason"] == "nagashimangan":
        kind = 4
    else:
        kind = 2 if ending["reason"] == "exhaustive_draw" else 3
    if kind == 0:
        assert all(
            event["target"] == ending["target"]
            and event["actor"] != event["target"]
            for event in events
            if event["type"] == "hora"
        ), "Ron winners must share the actual discarder"
    if kind in (2, 4):
        for event in events:
            if event["type"] == "start_kyoku":
                counts = numpy.array(
                    [
                        numpy.bincount(
                            [shanten.base_id(tile) for tile in hand],
                            minlength=34,
                        )
                        for hand in event["tehais"]
                    ]
                )
            elif event["type"] == "tsumo":
                counts[event["actor"], shanten.base_id(event["pai"])] += 1
            elif event["type"] == "dahai":
                counts[event["actor"], shanten.base_id(event["pai"])] -= 1
            elif event["type"] in ("chi", "pon", "daiminkan", "ankan"):
                for tile in event["consumed"]:
                    counts[event["actor"], shanten.base_id(tile)] -= 1
            elif event["type"] == "kakan":
                counts[event["actor"], shanten.base_id(event["pai"])] -= 1
        ready = numpy.array(
            [shanten.calculate_shanten(hand) == 0 for hand in counts],
            numpy.int8,
        )
    else:
        ready = numpy.zeros(4, numpy.int8)
    return {
        "round_end_kind": numpy.int8(kind),
        "round_end_source": numpy.int8(ending["target"] if kind == 0 else -1),
        "round_end_tenpai": ready,
    }


def net_payments(payments):
    payments = numpy.asarray(payments).sum(axis=0)
    diagonal = numpy.diag(payments)
    return numpy.r_[
        payments.sum(0) - payments.sum(1) + diagonal, -diagonal.sum()
    ]


def relative_payments(payments, actor, accepted_riichi):
    order = [(actor + offset) % 4 for offset in range(4)]
    result = numpy.asarray(payments)[:, order][:, :, order].copy()
    result[3] += numpy.diag(numpy.asarray(accepted_riichi)[order]) * 1000
    return result
