"""Incremental MJAI state and ordered decision-time training observations."""

import dataclasses
import inspect

import numpy
import riichienv

from log_dataset import boundary_outcomes, records, shanten
from model import actions

CALL_TYPES = {"chi", "pon", "daiminkan"}
OBSERVATION_FIELDS = tuple(
    name
    for name in inspect.signature(riichienv.Observation).parameters
    if name not in {"legal_actions", "hands", "drawn_tile", "events"}
)

Observation = dataclasses.make_dataclass(
    "Observation",
    [
        (name, object, dataclasses.field(default=None))
        for name in (
            "game_id",
            "kyoku_id",
            "decision_index",
            "actor",
            "features",
            "reference_inputs",
            "boundary_event",
            *records.LABELS,
        )
    ],
)


def triple_ron_claims(state, index, next_index):
    """Recover claims when the recorded abort uniquely proves triple ron."""
    event = state.events[index]
    if event["type"] != "dahai":
        return ()
    next_index = boundary_outcomes.next_play(state.events, next_index)
    ending = state.events[next_index]
    if ending["type"] != "ryukyoku":
        return ()
    reason = ending.get("reason", "")
    explicit = "sancha" in reason or reason == "triple_ron"
    if reason and not explicit:
        return ()
    kans = [
        seat
        for seat, melds in enumerate(state.meld_events)
        for meld in melds
        if meld["type"] in {"ankan", "kakan", "daiminkan"}
    ]
    first_winds = (
        all(len(river) == 1 for river in state.rivers)
        and not any(state.meld_events)
        and len({river[0]["pai"] for river in state.rivers}) == 1
        and state.rivers[0][0]["pai"] in {"E", "S", "W", "N"}
    )
    if not explicit and (
        state.live_wall == 0
        or all(state.declared)
        or (len(kans) >= 4 and len(set(kans)) > 1)
        or first_winds
    ):
        return ()
    claims = tuple(
        actor
        for actor in range(4)
        if actor != event["actor"]
        and any(
            action.action_type == riichienv.ActionType.RON
            for action in state.legal_observation(actor).legal_actions()
        )
    )
    return claims if len(claims) == 3 else ()


def recorded_win_choices(state, index, next_index):
    event = state.events[index]
    if event["type"] not in {"tsumo", "dahai", "kakan", "ankan"}:
        return {}
    while next_index < len(state.events) and state.events[next_index][
        "type"
    ] in {"dora", "reach_accepted"}:
        next_index += 1
    if next_index == len(state.events):
        return {}
    triple = triple_ron_claims(state, index, next_index)
    if triple:
        return {actor: (1, next_index) for actor in triple}
    winners = {}
    end = next_index
    while end < len(state.events) and state.events[end]["type"] == "hora":
        winners[state.events[end]["actor"]] = end
        end += 1
    if (
        not winners
        and state.events[next_index]["type"]
        not in {
            "tsumo",
            "dahai",
            "reach",
            "chi",
            "pon",
            "daiminkan",
            "ankan",
            "kakan",
        }
        and not (
            state.events[next_index]["type"] == "ryukyoku"
            # Tenhou archive draws omit reason; only wall exhaustion proves
            # that such an event follows an unclaimed last discard.
            and state.events[next_index].get(
                "reason",
                "exhaustive_draw" if state.live_wall == 0 else "abortive_draw",
            )
            == "exhaustive_draw"
        )
    ):
        return {}
    choices = {}
    # A draw offers tsumo to its owner. A discard or kan offers ron only
    # to other seats; event replay may still expose the declarer's old tsumo.
    for actor in (
        (event["actor"],)
        if event["type"] == "tsumo"
        else (seat for seat in range(4) if seat != event["actor"])
    ):
        if not any(
            action.action_type
            == (
                riichienv.ActionType.TSUMO
                if event["type"] == "tsumo"
                else riichienv.ActionType.RON
            )
            for action in state.legal_observation(actor).legal_actions()
        ):
            continue
        if actor in winners:
            choices[actor] = (1, winners[actor])
        elif not winners:
            choices[actor] = (0, index)
    # A reasonless last-wall draw with three legal claims does not identify
    # whether all three declined or a triple-ron abort occurred.
    if (
        not winners
        and len(choices) == 3
        and state.events[next_index]["type"] == "ryukyoku"
        and "reason" not in state.events[next_index]
    ):
        return {}
    return choices


class Replay:
    def __init__(self, game_id, events):
        self.game_id = game_id
        self.events = events
        self.native_env = riichienv.RiichiEnv(
            rule=riichienv.GameRule.default_tenhou()
        )
        self.history = []
        self.event_index = -1
        self.decision_index = 0
        self.pending_discard = None
        self.observation_cache = {}
        self.feature_replay = None
        self.feature_cursor = 0

    @classmethod
    def from_start(cls, game_id, event):
        state = cls(game_id, [])
        state.apply(event)
        return state

    @property
    def melds(self):
        return self.native_env.melds

    def public_tiles(self):
        return (
            list(self.dora_markers)
            + [row["pai"] for river in self.rivers for row in river]
            + [
                tile
                for melds in self.meld_events
                for meld in melds
                for tile in meld["consumed"]
            ]
            + [
                meld["upgrade_tile"]
                for melds in self.meld_events
                for meld in melds
                if meld["type"] == "kakan"
            ]
        )

    def concealed_counts(self, actor):
        return numpy.bincount(
            [tile // 4 for tile in self.native_env.hands[actor] if tile < 136],
            minlength=34,
        )

    def missed_agari(self, actor):
        if self.native_env.missed_agari_doujun[actor]:
            return True
        waits = riichienv.HandEvaluator(
            self.native_env.hands[actor], self.melds[actor]
        ).get_waits()
        for index in range(len(self.history) - 1, -1, -1):
            event = self.history[index]
            if event.get("actor") == actor and (
                event["type"] == "reach_accepted"
                or (
                    not self.accepted[actor]
                    and event["type"]
                    in {"tsumo", "chi", "pon", "daiminkan", "ankan", "kakan"}
                )
            ):
                break
            if (
                event["type"] == "dahai"
                and event["actor"] != actor
                and (
                    self.pending_discard is None
                    or index != self.pending_discard["event_index"]
                )
                and shanten.base_id(event["pai"]) in waits
            ):
                return True
        return False

    def legal_observation(self, actor):
        from log_dataset import features

        if actor in self.observation_cache:
            return self.observation_cache[actor]
        original = self.native_env.get_observation(actor)
        hand = []
        for tile in original.hand:
            physical = tile // 4 * 4
            if tile not in (16, 52, 88) and physical in (16, 52, 88):
                physical += 1
            while physical in hand:
                physical += 1
            hand.append(physical)
        drawn = None
        if self.draws[actor] is not None and self.draws[actor] != "?":
            code = shanten.mjai_tile_code(self.draws[actor])
            drawn = next(
                tile
                for tile in reversed(hand)
                if features.native_tile_code(tile) == code
            )
        legal = []
        for action in original.legal_actions():
            # Event replay does not preserve passed-ron furiten in the engine.
            if (
                action.action_type == riichienv.ActionType.RON
                and self.missed_agari(actor)
            ):
                continue
            if action.action_type == riichienv.ActionType.DISCARD:
                for tile in hand:
                    if features.native_tile_code(
                        tile
                    ) == features.native_tile_code(action.tile):
                        if self.accepted[actor] and tile != drawn:
                            continue
                        if not any(
                            item.action_type == action.action_type
                            and item.tile == tile
                            for item in legal
                        ):
                            legal.append(
                                riichienv.Action(
                                    type=action.action_type,
                                    tile=tile,
                                    actor=actor,
                                )
                            )
            else:
                legal.append(action)
        values = {name: getattr(original, name) for name in OBSERVATION_FIELDS}
        values.update(
            hands=original.hands,
            legal_actions=legal,
            drawn_tile=drawn,
        )
        values["hands"][actor] = hand
        values["events"] = original.new_events()
        self.observation_cache[actor] = riichienv.Observation(**values)
        return self.observation_cache[actor]

    def apply(self, event):
        self.observation_cache.clear()
        self.event_index += 1
        self.history.append(event)
        kind = event["type"]
        if kind == "start_kyoku":
            self.start = event
            self.kyoku_id = (
                f"{event['bakaze']}{event['kyoku']}-{event['honba']}"
            )
            self.history = [event]
            self.feature_replay = None
            self.feature_cursor = 0
            self.rivers = [[] for _ in range(4)]
            self.meld_events = [[] for _ in range(4)]
            self.declared = [False] * 4
            self.accepted = [False] * 4
            self.ippatsu = [False] * 4
            self.draws = [None] * 4
            self.live_wall = 70
            self.pending_discard = None
            self.last_origin = [0] * 4
            self.rinshan_actor = None
            self.dora_markers = [event["dora_marker"]]
        elif kind == "tsumo":
            self.live_wall -= 1
            self.draws[event["actor"]] = event["pai"]
            self.last_origin[event["actor"]] = 1
            if self.pending_discard:
                self.pending_discard["resolution"] = 1
            self.pending_discard = None
        elif kind == "dahai":
            actor = event["actor"]
            if self.pending_discard:
                self.pending_discard["resolution"] = 1
            record = {
                **event,
                "event_index": len(self.history) - 1,
                "live_wall": self.live_wall,
                "own_turns": [len(river) for river in self.rivers],
                "origin": self.last_origin[actor],
                "riichi": self.declared[actor] and not self.accepted[actor],
                "resolution": 0,
                "caller": None,
                "dora_markers": list(self.dora_markers),
            }
            self.rivers[actor].append(record)
            self.pending_discard = record
            self.draws[actor] = None
            self.rinshan_actor = None
            if self.accepted[actor]:
                self.ippatsu[actor] = False
        elif kind == "reach":
            self.declared[event["actor"]] = True
        elif kind == "reach_accepted":
            self.accepted[event["actor"]] = True
            self.ippatsu[event["actor"]] = True
        elif kind in CALL_TYPES | {"ankan", "kakan"}:
            self.ippatsu = [False] * 4
            if self.pending_discard and kind in CALL_TYPES:
                self.pending_discard["resolution"] = {
                    "chi": 2,
                    "pon": 3,
                    "daiminkan": 4,
                }[kind]
                self.pending_discard["caller"] = event["actor"]
            self.pending_discard = None
            self.draws[event["actor"]] = None
            self.last_origin[event["actor"]] = kind
            if kind in {"ankan", "kakan", "daiminkan"}:
                self.rinshan_actor = event["actor"]
            if kind == "kakan":
                for meld in self.meld_events[event["actor"]]:
                    if meld["type"] == "pon" and shanten.base_id(
                        meld["pai"]
                    ) == shanten.base_id(event["pai"]):
                        meld["upgrade_index"] = len(self.history) - 1
                        meld["upgrade_tile"] = event["pai"]
                        meld["type"] = "kakan"
            else:
                self.meld_events[event["actor"]].append(
                    {**event, "event_index": len(self.history) - 1}
                )
        elif kind == "dora":
            self.dora_markers.append(event["dora_marker"])
        self.native_env.apply_event(event)
        if kind == "tsumo":
            self.native_env.is_rinshan_flag = (
                self.rinshan_actor == event["actor"]
            )
        elif kind == "dahai":
            self.native_env.is_rinshan_flag = False

    def replay_events(self):
        index = 0
        while index < len(self.events):
            event = self.events[index]
            self.apply(event)
            if event["type"] == "tsumo":
                while self.events[index + 1]["type"] == "dora":
                    index += 1
                    self.apply(self.events[index])
            self.event_index = index
            yield index, event
            index += 1

    def decisions(self):
        from log_dataset import features

        for index, event in self.replay_events():
            requests = []
            next_index = index + 1
            while (
                next_index < len(self.events)
                and self.events[next_index]["type"] == "reach_accepted"
            ):
                next_index += 1
            win_choices = (
                recorded_win_choices(self, index, next_index)
                if next_index < len(self.events)
                else {}
            )
            requests.extend((actor, "WIN") for actor in win_choices)
            if event["type"] in {
                "tsumo",
                "chi",
                "pon",
                "reach",
            } and self.events[next_index]["type"] not in {"hora", "ryukyoku"}:
                actor = event["actor"]
                legal = self.legal_observation(actor).legal_actions()
                types = {action.action_type for action in legal}
                if (
                    riichienv.ActionType.ANKAN in types
                    or riichienv.ActionType.KAKAN in types
                ):
                    requests.append((actor, "KAN"))
                    if self.events[next_index]["type"] in {"ankan", "kakan"}:
                        types = set()
                if riichienv.ActionType.RIICHI in types:
                    requests.append((actor, "RIICHI"))
                    if self.events[next_index]["type"] != "reach":
                        requests.append((actor, "DISCARD"))
                elif riichienv.ActionType.DISCARD in types:
                    requests.append((actor, "DISCARD"))
            elif (
                event["type"] == "dahai"
                and self.events[next_index]["type"] != "hora"
                and not (
                    self.events[next_index]["type"] == "ryukyoku"
                    and len(win_choices) == 3
                    and all(choice[0] == 1 for choice in win_choices.values())
                )
            ):
                # Other seats' intentions are censored by an accepted
                # call; a losing claim must not be labeled as a pass.
                for actor in (
                    (self.events[next_index]["actor"],)
                    if self.events[next_index]["type"] in CALL_TYPES
                    else range(4)
                ):
                    legal = self.legal_observation(actor).legal_actions()
                    if any(
                        action.action_type
                        in {
                            riichienv.ActionType.CHI,
                            riichienv.ActionType.PON,
                            riichienv.ActionType.DAIMINKAN,
                        }
                        for action in legal
                    ):
                        requests.append((actor, "RESPONSE"))
            for actor, phase in requests:
                next_event = self.events[next_index]
                if (
                    phase == "RESPONSE"
                    and next_event["type"] in {"chi", "pon"}
                    and next_event["actor"] == actor
                    and not features.preferred_recorded_call(
                        next_event["type"],
                        next_event["consumed"],
                        self.legal_observation(actor).legal_actions(),
                    )
                ):
                    continue
                yield index, actor, phase, next_index, win_choices
                self.decision_index += 1

    def policy_decisions(self):
        """Replay policy choices without computing features or labels."""
        from log_dataset import features

        for index, actor, phase, next_index, win_choices in self.decisions():
            legal_observation = self.legal_observation(actor)
            legal = legal_observation.legal_actions()
            if actions.forced_policy_action(self, actor, legal) is not None:
                continue
            # Keep the ordinary cut when staying dama. Declaring commits
            # the tile, and subsequent ordinary discards remain locked.
            if phase == "DISCARD" and (
                self.declared[actor]
                or features.single_legal_action(
                    [
                        a
                        for a in legal
                        if a.action_type == riichienv.ActionType.DISCARD
                    ],
                    legal_observation.drawn_tile,
                )
                is not None
            ):
                continue
            yield index, actor, phase, next_index, win_choices

    def recorded_action(self, observation, *, phase, next_index, win_choices):
        """Attach the observed action without computing hindsight targets."""
        from log_dataset import features

        actor = observation.actor
        next_event = self.events[next_index]
        if phase == "WIN":
            observation.win_action = win_choices[actor][0]
        elif phase == "DISCARD" and next_event["type"] == "dahai":
            if (
                not self.accepted[actor]
                and observation.features["discard_action_legal"].sum() > 1
            ):
                observation.discard_action = shanten.mjai_tile_code(
                    next_event["pai"]
                )
        elif phase == "RIICHI":
            declaration = next_event["type"] == "reach"
            cut = self.events[next_index + 1] if declaration else next_event
            observation.riichi_action = int(declaration)
            observation.continuation_discard = shanten.mjai_tile_code(
                cut["pai"]
            )
        elif phase == "RESPONSE":
            observation.response_action = 0
            if (
                next_event["type"] in CALL_TYPES
                and next_event["actor"] == actor
            ):
                observation.response_action = {
                    "chi": 1,
                    "pon": 2,
                    "daiminkan": 3,
                }[next_event["type"]]
                if next_event["type"] == "chi":
                    observation.chi_pattern = features.chii_pattern(
                        next_event["pai"], next_event["consumed"]
                    )
                if next_event["type"] != "daiminkan":
                    observation.continuation_discard = shanten.mjai_tile_code(
                        self.events[next_index + 1]["pai"]
                    )
        elif phase == "KAN":
            observation.kan_action = 0
            if next_event["type"] in {"ankan", "kakan"}:
                observation.kan_action = 1 + shanten.base_id(
                    next_event["consumed"][0]
                    if next_event["type"] == "ankan"
                    else next_event["pai"]
                )

    def observations(self, *, actors=(0, 1, 2, 3)):
        from log_dataset import features, training_targets

        self.targets = training_targets.round_targets(
            Replay.from_start(self.game_id, self.events[0]), self.events
        )
        for (
            index,
            actor,
            phase,
            next_index,
            win_choices,
        ) in self.policy_decisions():
            if actor not in actors:
                continue
            packed = features.pack(state=self, actor=actor, phase=phase)
            observation = Observation(
                game_id=self.game_id,
                kyoku_id=self.kyoku_id,
                decision_index=self.decision_index,
                actor=actor,
                features=packed,
                reference_inputs=features.reference_inputs(self),
            )
            for name, definition in records.LABELS.items():
                setattr(
                    observation,
                    name,
                    numpy.full(definition["shape"], -1, definition["dtype"]),
                )
            self.recorded_action(
                observation=observation,
                phase=phase,
                next_index=next_index,
                win_choices=win_choices,
            )
            observation.boundary_event = boundary_outcomes.resolve(
                self.events,
                actor=actor,
                start_index=next_index,
                phase=phase,
                win_action=(win_choices[actor][0] if phase == "WIN" else None),
            )
            training_targets.attach(observation, self, index)
            for name, value in training_targets.ron_labels(
                self, actor, phase
            ).items():
                setattr(observation, name, value)
            yield observation
