"""Shared optimizer, detached action values and observed-payment fitting."""

import tensorflow as tf

from log_dataset import call_states, training_data
from model import critic, joint_settlement
from training import auxiliary


class AdamW(tf.keras.optimizers.AdamW):
    """Clip already-reduced gradients; do not sum them a second time."""

    def _backend_apply_gradients(self, grads, trainable_variables):
        self._apply_local_gradients(
            grads,
            [
                (
                    variable.value
                    if isinstance(variable, tf.keras.Variable)
                    else variable
                )
                for variable in trainable_variables
            ],
        )

    @tf.function(jit_compile=True)
    def _apply_local_gradients(self, grads, trainable_variables):
        """Fuse local clipping, decay and Adam after gradient reduction."""
        super()._backend_apply_gradients(grads, trainable_variables)

    def _apply_weight_decay(self, variables):
        # Each replica calls this optimizer after explicit gradient reduction.
        # Local assignments avoid Keras' nested cross-replica merge_call.
        for variable in variables:
            self.assign_sub(
                variable,
                variable * self.weight_decay * self.learning_rate,
            )

    def _backend_update_step(self, grads, trainable_variables, learning_rate):
        for gradient, variable in zip(grads, trainable_variables):
            self.update_step(gradient, variable, learning_rate)


def apply_gradients(optimizer, tape, loss, variables, *, report=None):
    # Sum repeated tile entries locally: each embedding has only 34 rows.
    # Clip and synchronize the actual table gradient, not every occurrence.
    pairs = [
        (tf.convert_to_tensor(gradient), variable)
        for gradient, variable in zip(tape.gradient(loss, variables), variables)
        if gradient is not None
    ]
    gradients = [gradient for gradient, _ in pairs]
    if report is not None:
        replicas = tf.distribute.get_strategy().num_replicas_in_sync
        gradients.append(
            tf.stop_gradient(tf.stack(list(report.values()))) / replicas
        )
    gradients = tf.distribute.get_replica_context().all_reduce(
        tf.distribute.ReduceOp.SUM, gradients
    )
    reported = (
        {} if report is None else dict(zip(report, tf.unstack(gradients.pop())))
    )
    norm = tf.debugging.check_numerics(
        tf.linalg.global_norm(gradients), "Non-finite global gradient norm"
    )
    with tf.control_dependencies([norm]):
        optimizer.apply_gradients(
            zip(gradients, [variable for _, variable in pairs])
        )
    return {**reported, "gradient/global_norm": norm}


def action_values(
    *, network, features, selected, state, chunk_size=256, differentiable=False
):
    """Score fixed-size Q chunks; callers choose whether gradients flow."""
    weights = [
        value.value.read_value() for value in network.critic.trainable_variables
    ]
    if not differentiable:
        state = tf.stop_gradient(state)
        weights = [tf.stop_gradient(value) for value in weights]
    chunk_count = (tf.shape(selected)[0] + chunk_size - 1) // chunk_size
    values = tf.TensorArray(
        tf.float32, size=chunk_count, element_shape=[chunk_size]
    )
    for chunk in tf.range(chunk_count):
        indices = tf.minimum(
            chunk * chunk_size + tf.range(chunk_size),
            tf.shape(selected)[0] - 1,
        )
        values = values.write(
            chunk,
            network.critic.candidate_chunk(
                state=tf.gather(state, indices),
                weights=weights,
            ),
        )
    return tf.scatter_nd(
        selected,
        tf.reshape(values.stack(), [-1])[: tf.shape(selected)[0]],
        [tf.shape(features["decision_phase"])[0], 295],
    )


class CriticTrainer:
    """Observed settlement, direct Q and supervised beliefs."""

    def __init__(self, network, features, learning_rate):
        self.network = network
        self.feature_packing = training_data.PackedBatch(
            call_states.base(features)
        )
        self.optimizer = AdamW(
            learning_rate=learning_rate, weight_decay=1e-4, clipnorm=1.0
        )
        self.optimizer.build(network.trainable_variables)

    @tf.function(reduce_retracing=True)
    def critic_update(self, batch, valid):
        features = call_states.unpack(batch["features"], self.feature_packing)
        with tf.GradientTape() as tape:
            encoded = self.network.encoder(features, training=False)
            state = self.network.candidate_context(features, encoded)
            observed = self.network.chosen_inputs(
                features, encoded, state, batch["chosen"]
            )
            statistics = self.network.critic.supervised_statistics(
                observed,
                joint_settlement.payment_labels(
                    points=batch["payment_points"],
                    public=observed,
                    ending_kind=batch["ending_kind"],
                    ending_source=batch["ending_source"],
                    ending_tenpai=batch["ending_tenpai"],
                ),
                valid=valid,
                training=True,
            )
            metrics = critic.metrics_from_statistics(statistics)
            _, supervised = auxiliary.reduce_terms(
                features=features,
                labels=batch["labels"],
                outputs=self.network.supervised_heads(
                    features, encoded, training=True
                ),
                valid=valid,
                terms={},
                counts=batch.get("loss_normalizers"),
            )
            loss = critic.settlement_objective(metrics) + tf.add_n(
                list(supervised.values())
            )
            scaled = loss / tf.distribute.get_strategy().num_replicas_in_sync
        updates = apply_gradients(
            self.optimizer,
            tape,
            scaled,
            self.network.trainable_variables,
            report=supervised if "loss_normalizers" in batch else None,
        )
        supervised.update(
            {
                name: updates.pop(name)
                for name in supervised.keys() & updates.keys()
            }
        )
        return {
            **metrics,
            **supervised,
            **updates,
            "loss": critic.settlement_objective(metrics)
            + tf.add_n(list(supervised.values())),
        }
