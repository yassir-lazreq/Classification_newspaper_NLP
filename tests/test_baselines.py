import unittest

import numpy as np

from src.baselines import compare_representations


class BaselineTests(unittest.TestCase):
    def test_compare_representations_scores_known_methods(self):
        train_texts = [
            "market stocks shares rose",
            "market stocks shares fell",
            "team won the championship",
            "team lost the championship",
            "oil prices surged today",
            "oil prices dropped today",
            "new phone chip released",
            "new phone chip delayed",
        ]
        train_labels = [2, 2, 1, 1, 2, 2, 3, 3]
        test_texts = ["stocks shares market", "team championship win", "oil prices", "phone chip"]
        test_labels = [2, 1, 2, 3]

        results = compare_representations(
            train_texts,
            train_labels,
            test_texts,
            test_labels,
            max_features=100,
            include_word2vec=False,
        )

        self.assertEqual(
            list(results["representation"]),
            ["Bag of words", "TF-IDF"],
        )
        self.assertTrue((results["accuracy"] == 1.0).all())
        self.assertTrue(np.issubdtype(results["train_seconds"].dtype, np.floating))

    def test_compare_representations_rejects_mismatched_labels(self):
        with self.assertRaisesRegex(ValueError, "equal lengths"):
            compare_representations(
                ["one", "two"],
                [0],
                ["three"],
                [0],
                include_word2vec=False,
            )


if __name__ == "__main__":
    unittest.main()
