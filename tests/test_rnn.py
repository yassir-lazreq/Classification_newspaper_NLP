import tempfile
import unittest
from pathlib import Path

import numpy as np
import tensorflow as tf

from src.evaluate import evaluate_classifier
from src.models import build_rnn_model
from src.train import train_rnn_model


class RNNTests(unittest.TestCase):
    def test_build_rnn_model_vectorizes_and_returns_class_probabilities(self):
        model = build_rnn_model(
            ["world news today", "sports team wins"],
            vocab_size=16,
            max_len=6,
            embedding_dim=4,
            rnn_units=4,
            num_classes=4,
        )

        vectorizer = model.get_layer("text_vectorization")
        sequences = vectorizer(tf.constant(["world news", "unknown words here"]))
        probabilities = model(
            tf.constant(["world news", "sports team"]),
            training=False,
        ).numpy()

        self.assertEqual(sequences.shape, (2, 6))
        self.assertEqual(probabilities.shape, (2, 4))
        np.testing.assert_allclose(probabilities.sum(axis=1), np.ones(2), atol=1e-6)

    def test_build_rnn_model_requires_training_texts(self):
        with self.assertRaisesRegex(ValueError, "at least one"):
            build_rnn_model([])

    def test_build_rnn_model_rejects_invalid_dropout(self):
        with self.assertRaisesRegex(ValueError, "dropout"):
            build_rnn_model(["world news today"], dropout=1.0)

    def test_train_rnn_model_saves_a_loadable_model(self):
        texts = [
            "world government news",
            "sports team championship",
            "business market shares",
            "science technology research",
        ]
        labels = [0, 1, 2, 3]
        model = build_rnn_model(
            texts,
            vocab_size=16,
            max_len=6,
            embedding_dim=4,
            rnn_units=4,
            num_classes=4,
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            model_path = Path(temporary_directory) / "rnn.keras"
            history = train_rnn_model(
                model,
                texts,
                labels,
                texts,
                labels,
                model_path=model_path,
                epochs=1,
                batch_size=4,
                verbose=0,
            )
            restored_model = tf.keras.models.load_model(model_path)

        self.assertIn("loss", history.history)
        self.assertEqual(restored_model(tf.constant(texts)).shape, (4, 4))

    def test_evaluate_classifier_returns_metrics_and_fixed_class_order(self):
        result = evaluate_classifier(
            [0, 1, 2, 3],
            [0, 1, 1, 3],
            class_names=["World", "Sports", "Business", "Sci/Tech"],
        )

        self.assertEqual(result["accuracy"], 0.75)
        self.assertEqual(result["confusion_matrix"].shape, (4, 4))
        self.assertEqual(
            list(result["classification_report"])[:4],
            ["World", "Sports", "Business", "Sci/Tech"],
        )


if __name__ == "__main__":
    unittest.main()
