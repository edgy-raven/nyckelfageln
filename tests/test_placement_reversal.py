"""Placement thresholds against an independent scalar payment calculation."""

import numpy
import tensorflow as tf

from model import head_features


def test_reversal_thresholds_match_scalar_payments():
    rng = numpy.random.default_rng(21617)
    size = 48
    scores = rng.integers(-100, 800, (size, 4)) * 100
    scores[0] = 25000
    winds = numpy.array(
        [numpy.roll(numpy.arange(4), i % 4) for i in range(size)]
    )
    dealer = numpy.arange(size) % 4
    remaining = rng.integers(-3, 8, size)
    honba = rng.integers(0, 6, size)
    sticks = rng.integers(0, 5, size)
    inputs = dict(
        scores=scores,
        seat_wind=winds,
        dealer_relative_seat=dealer,
        hands_remaining=remaining,
        honba=honba,
        riichi_sticks=sticks,
    )
    actual = head_features.placement_reversal(inputs).numpy()
    compiled = tf.function(head_features.placement_reversal)(inputs).numpy()
    numpy.testing.assert_array_equal(actual, compiled)
    bases = head_features.REVERSAL_BASE_POINTS
    for b in range(size):
        points = scores[b, winds[b]]
        first = (dealer[b] - (7 - remaining[b]) % 4) % 4
        for winner in range(4):
            for offset in range(1, 4):
                opponent = (winner + offset) % 4

                # Explicit initial-seat priority for equal scores.
                def overtakes(values):
                    return values[winner] > values[opponent] or (
                        values[winner] == values[opponent]
                        and (winner - first) % 4 < (opponent - first) % 4
                    )

                for route in range(3):
                    expected = len(bases) + 1
                    if overtakes(points):
                        expected = 0
                    else:
                        for index, base in enumerate(bases, 1):
                            after = points.copy()
                            after[winner] += 1000 * sticks[b]
                            if route < 2:
                                payer = (
                                    opponent
                                    if route == 0
                                    else next(
                                        p
                                        for p in range(4)
                                        if p not in (winner, opponent)
                                    )
                                )
                                factor = 6 if winner == dealer[b] else 4
                                pay = ((base * factor + 99) // 100) * 100
                                pay += 300 * honba[b]
                                after[payer] -= pay
                                after[winner] += pay
                            else:
                                for payer in range(4):
                                    if payer == winner:
                                        continue
                                    factor = (
                                        2 if dealer[b] in (winner, payer) else 1
                                    )
                                    pay = ((base * factor + 99) // 100) * 100
                                    pay += 100 * honba[b]
                                    after[payer] -= pay
                                    after[winner] += pay
                            if overtakes(after):
                                expected = index
                                break
                    assert actual[b, winner, offset - 1, route] == expected
