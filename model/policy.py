"""SavedModel policy execution for evaluation and serving."""

import pathlib

import tensorflow as tf

from log_dataset import call_states


class Policy:
    """Run a SavedModel signature on packed decision features."""

    def __init__(self, saved_model, signature="policy"):
        self.model_path = pathlib.Path(saved_model)
        self.module = tf.saved_model.load(str(self.model_path))
        self.function = self.module.signatures[signature]

    def predict(self, **features):
        return self.function(**features)

    def predict_batch(self, rows):
        features = call_states.batch(rows)
        specs = self.function.structured_input_signature[1]
        return self.predict(
            **{
                name: tf.convert_to_tensor(features[name], dtype=spec.dtype)
                for name, spec in specs.items()
            }
        )
