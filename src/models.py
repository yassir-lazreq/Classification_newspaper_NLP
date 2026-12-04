import tensorflow as tf

from src.config import EMBEDDING_DIM, LEARNING_RATE, RNN_UNITS


def build_rnn_model(
    vocabulary_size,
    max_length,
    embedding_size=EMBEDDING_DIM,
    rnn_size=RNN_UNITS,
    classes=4,
    dropout_rate=0.3,
):
    """Crée un classifieur simple avec une couche SimpleRNN."""
    model = tf.keras.Sequential(
        [
            tf.keras.Input(shape=(max_length,)),
            tf.keras.layers.Embedding(vocabulary_size, embedding_size, mask_zero=True),
            tf.keras.layers.SimpleRNN(rnn_size),
            tf.keras.layers.Dropout(dropout_rate),
            tf.keras.layers.Dense(classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_lstm_model(
    vocabulary_size,
    max_length,
    embedding_size=EMBEDDING_DIM,
    rnn_size=RNN_UNITS,
    classes=4,
    dropout_rate=0.3,
):
    """Crée un classifieur simple avec une couche LSTM."""
    model = tf.keras.Sequential(
        [
            tf.keras.Input(shape=(max_length,)),
            tf.keras.layers.Embedding(vocabulary_size, embedding_size, mask_zero=True),
            tf.keras.layers.LSTM(rnn_size),
            tf.keras.layers.Dropout(dropout_rate),
            tf.keras.layers.Dense(classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_gru_model(
    vocabulary_size,
    max_length,
    embedding_size=EMBEDDING_DIM,
    rnn_size=RNN_UNITS,
    classes=4,
    dropout_rate=0.3,
):
    """Crée un classifieur simple avec une couche GRU."""
    model = tf.keras.Sequential(
        [
            tf.keras.Input(shape=(max_length,)),
            tf.keras.layers.Embedding(vocabulary_size, embedding_size, mask_zero=True),
            tf.keras.layers.GRU(rnn_size),
            tf.keras.layers.Dropout(dropout_rate),
            tf.keras.layers.Dense(classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
