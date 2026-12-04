import unittest

from src.preprocessing import clean_text, normalize_text


class TextPreprocessingTests(unittest.TestCase):
    def test_clean_text_removes_source_and_punctuation(self):
        text = clean_text("(Reuters) Reuters - Stocks &amp; bonds rose 5%.")
        self.assertEqual(text, "stocks bonds rose 5")

    def test_clean_text_handles_missing_text(self):
        self.assertEqual(clean_text(None), "")

    def test_normalize_text_removes_html_and_urls(self):
        text = normalize_text("News <b>update</b> &amp; markets at https://example.com")
        self.assertEqual(text, "news update & markets at")


if __name__ == "__main__":
    unittest.main()
