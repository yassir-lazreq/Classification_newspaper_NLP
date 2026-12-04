import unittest

from src.features.text_representation import build_bow, build_tfidf, one_hot_encode
from src.features.sequence_representation import build_vocabulary, pad_sequences, texts_to_sequences


class TextRepresentationTests(unittest.TestCase):
    def test_one_hot_creates_one_row_for_each_word(self):
        result = one_hot_encode(["news", "sports", "news"])
        self.assertEqual(result["matrix"].shape, (3, 2))

    def test_bow_and_tfidf_learn_from_the_given_texts(self):
        texts = ["news markets rise", "sports team wins"]
        bow, _ = build_bow(texts)
        tfidf, _ = build_tfidf(texts)
        self.assertEqual(bow.shape, tfidf.shape)
        self.assertEqual(bow.shape[0], 2)

    def test_texts_become_fixed_length_number_sequences(self):
        vocabulary = build_vocabulary(["news markets", "sports news"])
        sequences = texts_to_sequences(["news unknown"], vocabulary)
        padded = pad_sequences(sequences, max_length=4)
        self.assertEqual(len(padded[0]), 4)
        self.assertEqual(padded[0][-1], 0)


if __name__ == "__main__":
    unittest.main()
