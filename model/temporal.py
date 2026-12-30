"""One token per visible event and two reads from a shared causal memory."""

import tensorflow as tf

from model import head_features, input_features

MIXED = "mixed_bfloat16"
Dense = tf.keras.layers.Dense


def heads(values):
    return tf.transpose(
        tf.reshape(values, [tf.shape(values)[0], -1, 4, 32]), [0, 2, 1, 3]
    )


def rotate(values, positions):
    frequency = 10000.0 ** (-tf.range(16, dtype=tf.float32) / 16)
    angle = tf.cast(positions, tf.float32)[..., None] * frequency
    sine = tf.cast(tf.sin(angle), values.dtype)
    cosine = tf.cast(tf.cos(angle), values.dtype)
    x, y = tf.split(values, 2, axis=-1)
    return tf.concat([x * cosine - y * sine, x * sine + y * cosine], -1)


def attention(query, key, value, mask):
    scores = tf.matmul(query, key, transpose_b=True) * (32**-0.5)
    scores = tf.where(mask, tf.cast(scores, tf.float32), -1e9)
    weights = tf.where(mask, tf.nn.softmax(scores), 0.0)
    result = tf.matmul(tf.cast(weights, value.dtype), value)
    return tf.reshape(
        tf.transpose(result, [0, 2, 1, 3]), [tf.shape(result)[0], -1, 128]
    )


class EventBlock(tf.keras.layers.Layer):
    def __init__(self):
        super().__init__(dtype=MIXED)
        self.norm = tf.keras.layers.LayerNormalization(dtype=MIXED)
        self.qkv = Dense(384, use_bias=False, dtype=MIXED)
        self.project = Dense(128, use_bias=False, dtype=MIXED)
        self.ff_norm = tf.keras.layers.LayerNormalization(dtype=MIXED)
        self.expand = Dense(256, activation="gelu", dtype=MIXED)
        self.contract = Dense(128, dtype=MIXED)

    def call(self, x, mask, positions):
        q, k, v = map(heads, tf.split(self.qkv(self.norm(x)), 3, -1))
        result = attention(rotate(q, positions), rotate(k, positions), v, mask)
        x = x + self.project(result)
        return x + self.contract(self.expand(self.ff_norm(x)))


class EventMemory(tf.keras.layers.Layer):
    """Keys and values are computed once per real prefix, before branching."""

    def __init__(self):
        super().__init__(name="event_memory", dtype=MIXED)
        self.fields = Dense(128, dtype=MIXED)
        self.initial = Dense(128, dtype=MIXED)
        self.blocks = [EventBlock(), EventBlock()]
        self.norm = tf.keras.layers.LayerNormalization(dtype=MIXED)
        self.kv = Dense(256, use_bias=False, dtype=MIXED)

    def call(self, events, initial):
        events = tf.cast(events, tf.int32)
        kind, actor, source, tile = tf.unstack(events[:, :, :4], axis=-1)
        valid = kind > 0
        positions = tf.range(tf.shape(events)[1])
        causal = positions[:, None] >= positions[None, :]
        mask = causal[None, None] & valid[:, None, None, :]
        # One linear map of concatenated indicators sums field embeddings.
        consumed = tf.reduce_sum(tf.one_hot(events[:, :, 4:] - 1, 37), axis=2)
        fields = tf.concat(
            [
                tf.one_hot(kind, 13),
                tf.one_hot(actor, 5),
                tf.one_hot(source, 5),
                tf.one_hot(tile, 38),
                consumed,
            ],
            -1,
        )
        x = self.fields(fields)
        x += self.initial(tf.cast(initial, tf.float32))[:, None] * tf.cast(
            kind[:, :, None] == 1, x.dtype
        )
        for block in self.blocks:
            x = block(x, mask, positions)
        key, value = tf.split(self.kv(self.norm(x)), 2, -1)
        # Every reader and accepted call uses these same absolute positions.
        key = rotate(
            tf.reshape(key, [tf.shape(key)[0], -1, 4, 32]), positions[:, None]
        )
        key = tf.reshape(key, tf.shape(value))
        return tf.concat([key, value], -1) * tf.cast(valid[:, :, None], x.dtype)


class SpatialBlock(tf.keras.layers.Layer):
    def __init__(self):
        super().__init__(dtype=MIXED)
        self.norm = tf.keras.layers.LayerNormalization(dtype=MIXED)
        self.attend = tf.keras.layers.MultiHeadAttention(
            num_heads=4, key_dim=64, dtype=MIXED
        )
        self.ff_norm = tf.keras.layers.LayerNormalization(dtype=MIXED)
        self.expand = Dense(512, activation="gelu", dtype=MIXED)
        self.contract = Dense(256, dtype=MIXED)

    def call(self, x):
        y = self.norm(x)
        x = x + self.attend(y, y)
        return x + self.contract(self.expand(self.ff_norm(x)))


class Refinement(tf.keras.layers.Layer):
    """Seed the hidden projection and preserve the inherited output."""

    def __init__(self, name, width, units, seed):
        super().__init__(name=name, dtype=MIXED)
        self.width = width
        self.units = units
        self.initializer = tf.keras.initializers.GlorotUniform(seed=seed)

    def build(self, shape):
        self.hidden = self.add_weight(
            name="hidden",
            shape=(shape[-1], self.width),
            initializer=self.initializer,
        )
        self.bias = self.add_weight(
            name="bias", shape=(self.width,), initializer="zeros"
        )
        self.project = self.add_weight(
            name="project", shape=(self.width, self.units), initializer="zeros"
        )

    def load_own_variables(self, store):
        self.legacy = len(store) == 0
        if self.legacy:
            self.hidden.assign(self.initializer(self.hidden.shape))
            self.bias.assign(tf.zeros_like(self.bias))
            self.project.assign(tf.zeros_like(self.project))
        else:
            super().load_own_variables(store)

    def call(self, x):
        return tf.matmul(
            tf.nn.gelu(tf.matmul(x, self.hidden) + self.bias), self.project
        )


class BoardReader(tf.keras.layers.Layer):
    """Mix 34 tiles, four seats and a register around a temporal read."""

    def __init__(self, name, summary_width=2048):
        super().__init__(name=name, dtype=MIXED)
        self.tile = Dense(256, dtype=MIXED)
        self.seat = Dense(256, dtype=MIXED)
        self.register = Dense(256, dtype=MIXED)
        self.before = SpatialBlock()
        self.norm = tf.keras.layers.LayerNormalization(dtype=MIXED)
        self.query = Dense(128, use_bias=False, dtype=MIXED)
        self.project = Dense(256, use_bias=False, dtype=MIXED)
        self.after = SpatialBlock()
        self.output_norm = tf.keras.layers.LayerNormalization(dtype=MIXED)
        self.expand = Dense(summary_width, activation="gelu", dtype=MIXED)
        self.contract = Dense(768, dtype=MIXED)
        self.summary = Dense(512, dtype=MIXED)
        self.summary_norm = tf.keras.layers.LayerNormalization(dtype="float32")
        if name == "predictive_reader":
            self.history = Refinement("history", 256, 512, 26123501)
            self.opponents = Refinement("opponents", 432, 256, 26123502)
            self.board = Refinement("board", 512, 512, 26123503)

    def call(self, fields, memory, prior=None):
        tiles, seats, register, counts, valid = fields
        x = tf.concat(
            [
                self.tile(tiles),
                self.seat(seats),
                self.register(register)[:, None],
            ],
            1,
        )
        if prior is not None:
            x += tf.stop_gradient(prior)
            memory = tf.stop_gradient(memory)
        x = self.before(x)
        k, v = map(heads, tf.split(memory, 2, axis=-1))
        positions = tf.range(tf.shape(memory)[1])
        # Every board row queries the same point in time.
        end = tf.reduce_max(tf.where(valid, positions + 1, 0), axis=1)
        q = rotate(heads(self.query(self.norm(x))), end[:, None, None])
        read = attention(q, k, v, valid[:, None, None, :])
        if self.name == "predictive_reader":
            # Compare the four seat queries of the same causal event prefix.
            seats = read[:, 34:38]
            history = self.history(tf.reshape(seats, [-1, 512]))
            seats += tf.reshape(history, [-1, 4, 128])
            read = tf.concat([read[:, :34], seats, read[:, 38:]], 1)
        rows = self.output_norm(self.after(x + self.project(read)))
        if self.name == "predictive_reader":
            tiles, rivals = rows[:, :34], rows[:, 35:38]
            scores = tf.matmul(rivals, tiles, transpose_b=True) / 16.0
            evidence = tf.matmul(tf.nn.softmax(scores), tiles)
            rivals += self.opponents(tf.concat([rivals, evidence], -1))
            rows = tf.concat([rows[:, :35], rivals, rows[:, 38:]], 1)
        hand = tf.matmul(counts[:, None], rows[:, :34])[:, 0] / 14
        board = tf.concat([rows[:, -1], rows[:, 34], hand], axis=-1)
        board += self.contract(self.expand(board))
        summary = self.summary_norm(self.summary(board))
        if self.name == "predictive_reader":
            summary += tf.cast(self.board(summary), summary.dtype)
        return rows, summary


class BoardFields(tf.keras.layers.Layer):
    """Inputs available before the move. Keep candidate analysis out."""

    def call(self, inputs):
        def numeric(name):
            return tf.cast(inputs[name], tf.float32)

        def category(name, width):
            return tf.one_hot(tf.cast(inputs[name], tf.int32), width)

        counts = numeric("candidate_hand_counts")[:, 0]
        batch = tf.shape(counts)[0]
        tile = tf.range(34)
        identity = tf.concat(
            [
                tf.eye(34),
                tf.one_hot(tile // 9, 4),
                tf.one_hot(tf.where(tile < 27, tile % 9, 9), 10),
            ],
            -1,
        )
        fives = tf.one_hot([4, 13, 22], 34)
        own_red = tf.matmul(numeric("candidate_hand_red")[:, 0], fives)
        public_red = tf.matmul(numeric("public_visible_red_counts"), fives)
        melds = tf.reduce_sum(
            tf.one_hot(tf.cast(inputs["meld_tile_ids"], tf.int32), 34)
            * numeric("meld_tile_valid")[..., None],
            axis=(2, 3),
        )
        scalars = [
            counts,
            own_red,
            public_red,
            numeric("dora_multiplicity"),
            4 - numeric("known_unavailable_counts"),
        ]
        for name in ("trigger", "current_draw"):
            scalars.append(
                category(name + "_tile_id", 34)
                * numeric(name + "_valid")[:, None]
            )
        tiles = tf.concat(
            [
                tf.broadcast_to(identity[None], [batch, 34, 48]),
                tf.stack(scalars, -1),
                tf.transpose(melds, [0, 2, 1]),
                input_features.genbutsu_flags(inputs),
            ],
            -1,
        )
        winds = tf.cast(inputs["seat_wind"], tf.int32)
        seat_values = tf.stack(
            [
                tf.gather(numeric("scores"), winds, batch_dims=1) / 100000,
                tf.gather(numeric("ranks"), winds, batch_dims=1) / 4,
                numeric("ippatsu_alive"),
                numeric("opponent_discard_count") / 24,
                numeric("opponent_called_tile_count") / 16,
                numeric("public_bonus") / 5,
            ],
            axis=-1,
        )
        seats = tf.concat(
            [
                tf.broadcast_to(tf.eye(4)[None], [batch, 4, 4]),
                seat_values,
                category("seat_wind", 4),
                category("riichi_state", 3),
                tf.cast(
                    tf.reshape(
                        head_features.placement_reversal(inputs), [-1, 4, 9]
                    ),
                    tf.float32,
                )
                / (len(head_features.REVERSAL_BASE_POINTS) + 1),
                tf.reshape(category("meld_type", 6), [-1, 4, 24]),
                tf.reshape(category("meld_source", 5), [-1, 4, 20]),
                melds,
            ],
            -1,
        )
        register = tf.concat(
            [
                tf.stack(
                    [
                        tf.math.asinh(numeric(name))
                        for name in (
                            "hands_remaining",
                            "honba",
                            "riichi_sticks",
                            "live_wall_count",
                            "total_kan_count",
                            "rinshan_state",
                            "closed_hand",
                            "trigger_is_red",
                            "current_draw_is_red",
                            "normal_self_shanten",
                            "chiitoitsu_self_shanten",
                            "kokushi_self_shanten",
                        )
                    ],
                    -1,
                ),
                category("prevailing_wind", 4),
                category("dealer_relative_seat", 4),
                category("decision_phase", 5),
                category("trigger_source", 4)
                * numeric("trigger_valid")[:, None],
                category("win_kind", 3),
                numeric("candidate_yaku_shanten")[:, 0],
            ],
            -1,
        )
        return (
            tiles,
            seats,
            register,
            counts,
            inputs["public_events"][:, :, 0] > 0,
        )
