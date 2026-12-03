import unittest

from src.preprocessing import clean_text, normalize_text


class TextPreprocessingTests(unittest.TestCase):
    def test_clean_text_decodes_entities_and_removes_source_tags(self):
        self.assertEqual(
            clean_text("(Reuters) Reuters - Stocks &amp; bonds rose 5%."),
            "stocks bonds rose 5",
        )

    def test_clean_text_returns_empty_text_for_non_strings(self):
        self.assertEqual(clean_text(None), "")

    def test_clean_text_preserves_words_around_encoded_angle_brackets(self):
        self.assertEqual(
            clean_text("World #39;s stocks &lt; gains &gt; &amp; bonds"),
            "world's stocks gains bonds",
        )

    def test_normalize_text_removes_urls_and_html(self):
        self.assertEqual(
            normalize_text("News <b>update</b> &amp; markets at https://example.com"),
            "news update & markets at",
        )


if __name__ == "__main__":
    unittest.main()
