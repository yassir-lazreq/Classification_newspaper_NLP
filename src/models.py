from collections.abc import Sequence

import tensorflow as tf

from src.config import (
    EMBEDDING_DIM,
    LEARNING_RATE,
    MAX_LEN,
    NUM_CLASSES,
    RNN_UNITS,
    SEED,
    VOCAB_SIZE,
)


def build_rnn_model(
    train_texts: Sequence[str],
    vocab_size: int = VOCAB_SIZE,
    max_len: int = MAX_LEN,
    embedding_dim: int = EMBEDDING_DIM,
    rnn_units: int = RNN_UNITS,
    num_classes: int = NUM_CLASSES,
    seed: int = SEED,
) -> tf.keras.Model:
    """Build a SimpleRNN classifier with a training-fitted text vectorizer."""
    if len(train_texts) == 0:
        raise ValueError("train_texts must contain at least one document.")
    if any(not isinstance(text, str) for text in train_texts):
        raise TypeError("Every training document must be a string.")
    if vocab_size < 2:
        raise ValueError("vocab_size must be at least 2.")
    if max_len < 1:
        raise ValueError("max_len must be greater than zero.")
    if embedding_dim < 1 or rnn_units < 1:
        raise ValueError("embedding_dim and rnn_units must be greater than zero.")
    if num_classes < 2:
        raise ValueError("num_classes must be at least 2.")

    tf.keras.utils.set_random_seed(seed)
    text_vectorization = tf.keras.layers.TextVectorization(
        max_tokens=vocab_size,
        output_mode="int",
        output_sequence_length=max_len,
        standardize=None,
        split="whitespace",
        name="text_vectorization",
    )
    text_vectorization.adapt(list(train_texts))

    inputs = tf.keras.Input(shape=(), dtype=tf.string, name="text")
    token_ids = text_vectorization(inputs)
    embeddings = tf.keras.layers.Embedding(
        input_dim=len(text_vectorization.get_vocabulary()),
        output_dim=embedding_dim,
        mask_zero=True,
        name="embedding",
    )(token_ids)
    recurrent_output = tf.keras.layers.SimpleRNN(
        units=rnn_units,
        name="simple_rnn",
    )(embeddings)
    probabilities = tf.keras.layers.Dense(
        num_classes,
        activation="softmax",
        name="class_probabilities",
    )(recurrent_output)

    model = tf.keras.Model(inputs=inputs, outputs=probabilities, name="ag_news_rnn")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
