from collections.abc import Sequence
from pathlib import Path

import numpy as np
import tensorflow as tf

from src.config import (
    BATCH_SIZE,
    EARLY_STOPPING_PATIENCE,
    EPOCHS,
    NUM_CLASSES,
    RNN_MODEL_PATH,
)


def train_rnn_model(
    model: tf.keras.Model,
    train_texts: Sequence[str],
    train_labels: Sequence[int],
    validation_texts: Sequence[str],
    validation_labels: Sequence[int],
    model_path: str | Path = RNN_MODEL_PATH,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    patience: int = EARLY_STOPPING_PATIENCE,
    verbose: int = 1,
) -> tf.keras.callbacks.History:
    """Fit the RNN, stop on stalled validation loss, and save the best model."""
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be greater than zero.")
    if patience < 1:
        raise ValueError("patience must be greater than zero.")

    x_train = np.asarray(train_texts, dtype=str)
    y_train = np.asarray(train_labels, dtype=np.int32)
    x_validation = np.asarray(validation_texts, dtype=str)
    y_validation = np.asarray(validation_labels, dtype=np.int32)

    if x_train.ndim != 1 or x_validation.ndim != 1:
        raise ValueError("Text inputs must be one-dimensional sequences.")
    if y_train.ndim != 1 or y_validation.ndim != 1:
        raise ValueError("Labels must be one-dimensional sequences.")
    if len(x_train) == 0 or len(x_validation) == 0:
        raise ValueError("Training and validation data must not be empty.")
    if len(x_train) != len(y_train) or len(x_validation) != len(y_validation):
        raise ValueError("Each text must have exactly one corresponding label.")
    if (
        np.any(y_train < 0)
        or np.any(y_train >= NUM_CLASSES)
        or np.any(y_validation < 0)
        or np.any(y_validation >= NUM_CLASSES)
    ):
        raise ValueError(f"Labels must be integers from 0 to {NUM_CLASSES - 1}.")

    output_path = Path(model_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
            verbose=verbose,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(output_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=verbose,
        ),
    ]

    history = model.fit(
        tf.convert_to_tensor(x_train, dtype=tf.string),
        y_train,
        validation_data=(
            tf.convert_to_tensor(x_validation, dtype=tf.string),
            y_validation,
        ),
        epochs=epochs,
        batch_size=batch_size,
        verbose=verbose,
        shuffle=True,
        callbacks=callbacks,
    )

    model.save(output_path)
    return history
