"""Optimizer and detached action values for weighted imitation."""

import os

import tensorflow as tf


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
        # Apply inside each replica after explicit all-reduce.
        # Local assignments avoid Keras' nested cross-replica merge_call.
        for variable in variables:
            self.assign_sub(
                variable,
                variable * self.weight_decay * self.learning_rate,
            )

    def _backend_update_step(self, grads, trainable_variables, learning_rate):
        for gradient, variable in zip(grads, trainable_variables):
            self.update_step(gradient, variable, learning_rate)


@tf.function(jit_compile=True)
def gradient_norm(gradients):
    """Fuse the finite-gradient norm reduction across the parameter tensors."""
    return tf.linalg.global_norm(gradients)


def apply_gradients(optimizer, tape, loss, variables):
    # Sum repeated tile entries locally: each embedding has only 34 rows.
    # Clip and synchronize the actual table gradient, not every occurrence.
    pairs = [
        (tf.convert_to_tensor(gradient), variable)
        for gradient, variable in zip(tape.gradient(loss, variables), variables)
        if gradient is not None
    ]
    replica = tf.distribute.get_replica_context()
    gradients = [gradient for gradient, _ in pairs]
    compress = (
        replica.num_replicas_in_sync > 1
        and os.environ.get("NYCK_FP16_REDUCE") == "1"
    )
    if compress:
        # Keep small contributions above the half-precision subnormal range.
        gradients = [tf.cast(g * 64.0, tf.float16) for g in gradients]
    gradients = replica.all_reduce(tf.distribute.ReduceOp.SUM, gradients)
    if compress:
        gradients = [tf.cast(g, tf.float32) / 64.0 for g in gradients]
    norm = tf.debugging.check_numerics(
        gradient_norm(gradients), "Non-finite global gradient norm"
    )
    with tf.control_dependencies([norm]):
        optimizer.apply_gradients(
            zip(gradients, [variable for _, variable in pairs])
        )
    return {"gradient/global_norm": norm}


def actor_action_values(features, outputs, selected):
    """Reuse the detached Q mixture from this same actor forward pass."""
    values = tf.reduce_sum(
        outputs["boundary_probability"] * outputs["conditional_q"], axis=-1
    )
    return tf.scatter_nd(
        tf.boolean_mask(outputs["selected"], selected),
        tf.boolean_mask(tf.stop_gradient(values), selected),
        [tf.shape(features["decision_phase"])[0], 295],
    )
