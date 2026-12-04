import unittest

import numpy as np

from src.evaluate import evaluate_model
from src.models import build_rnn_model


class RNNTests(unittest.TestCase):
    def test_model_returns_four_class_probabilities(self):
        model = build_rnn_model(vocabulary_size=10, max_length=5, embedding_size=4, rnn_size=4)
        probabilities = model(np.array([[1, 2, 0, 0, 0]]), training=False).numpy()
        self.assertEqual(probabilities.shape, (1, 4))
        self.assertAlmostEqual(float(probabilities.sum()), 1.0, places=5)

    def test_evaluation_returns_scores_and_confusion_matrix(self):
        result = evaluate_model([0, 1, 2, 3], [0, 1, 1, 3])
        self.assertEqual(result["accuracy"], 0.75)
        self.assertEqual(result["confusion_matrix"].shape, (4, 4))


if __name__ == "__main__":
    unittest.main()
