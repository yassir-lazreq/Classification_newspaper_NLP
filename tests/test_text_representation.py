import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.sparse import issparse

from src.features.text_representation import (
    build_bow,
    build_tfidf,
    get_corpus_vectors,
    get_corpus_vectors_glove,
    load_glove_vectors,
    most_similar_glove,
    one_hot_encode,
    train_word2vec,
    transform_bow,
    transform_tfidf,
)


class TextRepresentationTests(unittest.TestCase):
    def test_one_hot_encode_returns_sparse_rows_and_stable_vocabulary(self):
        result = one_hot_encode(["news", "sports", "news"])

        self.assertTrue(issparse(result["matrix"]))
        self.assertEqual(result["vocabulary"], ["news", "sports"])
        np.testing.assert_array_equal(
            result["matrix"].toarray(),
            np.array([[1, 0], [0, 1], [1, 0]], dtype=np.uint8),
        )

    def test_one_hot_encode_handles_empty_input(self):
        result = one_hot_encode([])

        self.assertEqual(result["matrix"].shape, (0, 0))
        self.assertEqual(result["vocabulary"], [])

    def test_vectorizers_transform_held_out_text_with_training_vocabulary(self):
        train = ["news markets rise", "sports team wins"]
        held_out = ["markets team"]

        bow = build_bow(train)
        tfidf = build_tfidf(train)

        self.assertEqual(transform_bow(held_out, bow["vectorizer"]).shape, (1, 6))
        self.assertEqual(transform_tfidf(held_out, tfidf["vectorizer"]).shape, (1, 6))

    def test_word2vec_rejects_unknown_mode_and_handles_empty_corpus(self):
        with self.assertRaisesRegex(ValueError, "mode"):
            train_word2vec([["news", "markets"]], mode="invalid")
        with self.assertRaisesRegex(ValueError, "epochs"):
            train_word2vec([["news", "markets"]], epochs=0)

        model = train_word2vec(
            [["news", "markets", "rise"], ["sports", "team", "wins"]],
            vector_size=8,
            min_count=1,
        )
        vectors = get_corpus_vectors([["news"], ["unknown"]], model)

        self.assertEqual(vectors.shape, (2, 8))
        np.testing.assert_array_equal(vectors[1], np.zeros(8, dtype=np.float32))
        self.assertEqual(get_corpus_vectors([], model).shape, (0, 8))

    def test_glove_loading_and_document_vectors_validate_dimensions(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            glove_path = Path(temporary_directory) / "glove.txt"
            glove_path.write_text("market 1 0\nfinance 0.9 0.1\n", encoding="utf-8")
            glove = load_glove_vectors(glove_path, vector_size=2)

        vectors = get_corpus_vectors_glove([["market", "finance"], ["unknown"]], glove, 2)

        self.assertEqual(vectors.shape, (2, 2))
        np.testing.assert_allclose(vectors[0], np.array([0.95, 0.05]))
        np.testing.assert_array_equal(vectors[1], np.zeros(2, dtype=np.float32))
        self.assertEqual(most_similar_glove("missing", glove), [])
        self.assertEqual(most_similar_glove("market", glove, topn=1)[0][0], "finance")
        with self.assertRaisesRegex(ValueError, "shape"):
            get_corpus_vectors_glove([["market"]], glove, 3)

    def test_glove_loader_rejects_malformed_vector_dimensions(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            glove_path = Path(temporary_directory) / "glove.txt"
            glove_path.write_text("market 1 0 0\n", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "Expected 2 values"):
                load_glove_vectors(glove_path, vector_size=2)


if __name__ == "__main__":
    unittest.main()
