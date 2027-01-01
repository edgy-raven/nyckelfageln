"""Frozen source snapshots and isolated policy execution."""

import json
import os
import pathlib
import shutil
import subprocess
import sys

WORKER = r"""
import json
import sys
from log_dataset import call_states, features
from model import actions
from log_dataset import replay
import numpy
import riichienv
import tensorflow as tf

devices = tf.config.list_physical_devices("GPU")
for device in devices:
    tf.config.set_logical_device_configuration(
        device,
        [tf.config.LogicalDeviceConfiguration(memory_limit=int(sys.argv[2]))],
    )
signatures = tf.saved_model.load(sys.argv[1]).signatures
q_greedy = sys.argv[3:] == ["--q-greedy"]
predict = signatures["q_policy" if q_greedy else "policy"]


def infer(values):
    # Limit XLA's batch specializations. Only real decisions read the
    # outputs. Prefer a board without hypothetical calls for padding.
    count = len(values)
    if devices and count > 1 and count % 8:
        filler = next(
            (v for v in values if not len(v["post_call_owner"])), values[0]
        )
        values.extend([filler] * (-count % 8))
    values = call_states.batch(values)
    output = predict(
        **{
            key: tf.convert_to_tensor(
                values[key], dtype=spec.dtype
            )
            for key, spec in predict.structured_input_signature[1].items()
        }
    )
    return {name: value.numpy() for name, value in output.items()}


sample = None
if len(sys.argv) > 3 and not q_greedy:
    import runpy
    sample = runpy.run_path(sys.argv[3])["choose"]
contexts = {}
for line in sys.stdin:
    request = json.loads(line)
    if request["reset"]:
        contexts.clear()
    results = [None] * len(request["items"])
    records = [[] for _ in results]
    decisions = []
    for index, item in enumerate(request["items"]):
        stream = item["stream"]
        context = contexts.setdefault(
            stream, {"state": None, "cursor": 0, "pending": {}}
        )
        events = item["events"]
        # Earlier evaluators send the whole log to a frozen greedy worker.
        if "offset" not in item:
            events = events[context["cursor"] :]
        elif item["offset"] != context["cursor"]:
            raise ValueError("Missing or repeated match events")
        context["cursor"] += len(events)
        context["random_seed"] = item["random_seed"]
        numpy.random.seed(
            numpy.random.SeedSequence(context["random_seed"])
            .generate_state(4)
        )
        for event in events:
            if event["type"] == "start_kyoku":
                context["state"] = replay.Replay.from_start("frozen", event)
                context["pending"].clear()
            elif context["state"] is not None:
                if event["type"] in ("chi", "pon", "daiminkan"):
                    context["pending"] = {
                        seat: plan
                        for seat, plan in context["pending"].items()
                        if seat == event["actor"] and plan[1] == event["type"]
                    }
                elif event["type"] in ("tsumo", "dahai"):
                    context["pending"].pop(event["actor"], None)
                elif event["type"] in ("hora", "ryukyoku", "end_kyoku"):
                    context["pending"].clear()
                context["state"].apply(event)
                if event["type"] == "tsumo" and "tiles_left" in event:
                    context["state"].live_wall = event["tiles_left"]
        observation = riichienv.Observation.deserialize_from_base64(
            item["observation"]
        )
        actor = observation.player_id
        legal = observation.legal_actions()
        selected = actions.forced_policy_action(context["state"], actor, legal)
        if actor in context["pending"] and any(
            action.action_type == riichienv.ActionType.DISCARD
            for action in legal
        ):
            cut, _ = context["pending"].pop(actor)
            if selected is None:
                selected = actions.select_discard(
                    legal, cut, observation.drawn_tile
                )
        if selected is not None:
            results[index] = features.action_event(
                selected, observation.drawn_tile
            )
        else:
            _, value = actions.policy_request(
                context["state"], actor, observation
            )
            decisions.append((index, context, observation, value))
    while decisions:
        output = infer(
            [value["features"] for _, _, _, value in decisions],
        )
        deferred = []
        for row, (index, context, observation, value) in enumerate(decisions):
            numpy.random.seed(
                numpy.random.SeedSequence([
                    *context["random_seed"],
                    features.PHASES[value["phase"]] + 1,
                ]).generate_state(4)
            )
            if sample:
                selected, metadata, record = sample(
                    value, output, row, actions=actions,
                    seed=context["random_seed"]
                )
                if record is not None:
                    records[index].append(record)
            elif q_greedy:
                selected, metadata = actions.select_policy_action(
                    value, output, row, q_greedy=True
                )
            else:
                selected, metadata = actions.select_policy_action(
                    value, output, row
                )
            if selected is None:
                value = actions.continue_request(value)
                if value["phase"] == "DISCARD":
                    selected = actions.forced_policy_action(
                        context["state"],
                        observation.player_id,
                        [
                            action for action in observation.legal_actions()
                            if action.action_type
                            == riichienv.ActionType.DISCARD
                        ],
                    )
                if selected is None:
                    deferred.append((index, context, observation, value))
                    continue
            results[index] = features.action_event(
                selected, observation.drawn_tile
            )
            if "discard_action" in metadata and selected.action_type in (
                riichienv.ActionType.RIICHI,
                riichienv.ActionType.CHI,
                riichienv.ActionType.PON,
            ):
                context["pending"][observation.player_id] = (
                    metadata["discard_action"],
                    results[index]["type"],
                )
        decisions = deferred
    print(json.dumps([results, records] if sample else results), flush=True)
"""


def freeze_source(source, target):
    source, target = pathlib.Path(source), pathlib.Path(target)
    shutil.copytree(
        source,
        target,
        ignore=shutil.ignore_patterns(
            "__pycache__",
            ".pytest_cache",
            "*.pyc",
            "target",
        ),
    )


def source_directory(model_path):
    """Find the enclosing release/run snapshot for a SavedModel artifact."""
    for parent in pathlib.Path(model_path).resolve().parents:
        for worker in parent.glob("source/*/frozen_policy.py"):
            return worker.parent
    raise FileNotFoundError(f"frozen policy source missing for {model_path}")


class FrozenPolicy:
    def __init__(
        self,
        model_path,
        device="-1",
        memory_mb=2048,
        *,
        stochastic=False,
        q_greedy=False,
    ):
        self.model_path = pathlib.Path(model_path).resolve()
        self.source = source_directory(self.model_path)
        if q_greedy and stochastic:
            raise ValueError("Q greedy requires deterministic play")
        self.stochastic = stochastic
        # Current exports share the batch interface. Older greedy exports
        # have their own worker and expect complete event histories.
        self.incremental = (
            stochastic
            or q_greedy
            or (self.source.parent / "log_dataset/call_states.py").is_file()
        )
        worker = (
            "import sys; sys.path.pop(0);\n" + WORKER
            if self.incremental
            else "import runpy, sys; sys.path.pop(0);\n"
            "exec(runpy.run_path('frozen_policy.py')['WORKER'])"
        )
        self.process = subprocess.Popen(
            [
                sys.executable,
                "-c",
                worker,
                str(self.model_path),
                str(memory_mb),
                *(
                    [str(pathlib.Path(__file__).with_name("sampling.py"))]
                    if stochastic
                    else ["--q-greedy"] if q_greedy else []
                ),
            ],
            cwd=self.source,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
            env={
                **os.environ,
                "PYTHONPATH": os.pathsep.join(
                    (str(self.source.parent), str(self.source.parent.parent))
                ),
                "CUDA_VISIBLE_DEVICES": device,
                "TF_NUM_INTRAOP_THREADS": "2",
                "TF_NUM_INTEROP_THREADS": "2",
                "TF_CUDNN_USE_AUTOTUNE": "0",
            },
        )

    def reset(self, game_seeds):
        self.game_seeds = game_seeds
        self.samples = [[] for _ in game_seeds]
        self.cursors = {}
        self.histories = {}
        self.reset_pending = True

    def select_many(self, requests):
        self.send_requests(requests)
        return self.receive_actions(requests)

    def send_requests(self, requests):
        # Seats of one game can act at different times, even on one worker.
        items = []
        for stream, env, observation in requests:
            offset = self.cursors.get(stream, 0)
            if self.incremental:
                events = env.mjai_log_since(offset)
                self.cursors[stream] = offset + len(events)
            else:
                events = self.histories.setdefault(env, [])
                events.extend(env.mjai_log_since(len(events)))
            items.append(
                {
                    "stream": stream,
                    "random_seed": [
                        self.game_seeds[stream // 4],
                        stream % 4,
                        offset + len(events),
                    ],
                    "offset": offset,
                    "events": events,
                    "observation": observation.serialize_to_base64(),
                }
            )
        self.process.stdin.write(
            json.dumps({"reset": self.reset_pending, "items": items}) + "\n"
        )
        self.process.stdin.flush()
        self.reset_pending = False

    def receive_actions(self, requests):
        response = self.process.stdout.readline()
        if not response:
            raise RuntimeError(f"frozen policy exited: {self.process.poll()}")
        events = json.loads(response)
        if self.stochastic:
            events, records = events
            for (stream, _, _), group in zip(requests, records, strict=True):
                self.samples[stream // 4].extend(group)
        actions = []
        for (stream, env, observation), event in zip(
            requests, events, strict=True
        ):
            action = observation.select_action_from_mjai(json.dumps(event))
            if action is None:
                failure_path = self.model_path.parent / (
                    f"illegal-action-{stream}.json"
                )
                failure_path.write_text(
                    json.dumps(
                        {
                            "stream": stream,
                            "response": event,
                            "observation": observation.serialize_to_base64(),
                            "events": env.mjai_log,
                        }
                    )
                    + "\n"
                )
                raise ValueError(
                    f"Opponent returned an illegal action: {event}; "
                    f"legal="
                    f"{[a.to_mjai() for a in observation.legal_actions()]}; "
                    f"state={failure_path}"
                )
            actions.append(action)
        return actions

    def close(self):
        self.process.stdin.close()
        self.process.wait(timeout=30)
