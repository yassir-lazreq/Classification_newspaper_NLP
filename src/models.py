import tensorflow as tf


def build_rnn_model(
    vocabulary_size,
    max_length,
    embedding_size=100,
    rnn_size=64,
    classes=4,
):
    """Crée le modèle Embedding -> SimpleRNN -> Dense."""
    model = tf.keras.Sequential(
        [
            tf.keras.Input(shape=(max_length,)),
            tf.keras.layers.Embedding(
                vocabulary_size, embedding_size, mask_zero=True
            ),
            tf.keras.layers.SimpleRNN(rnn_size),
            tf.keras.layers.Dense(classes, activation="softmax"),
        ]
    )

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
