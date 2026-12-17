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

    def test_clean_text_keeps_words_glued_to_backslash_artifacts(self):
        self.assertEqual(
            clean_text("Carlyle Group,\\which has a plan\\about it."),
            "carlyle group which has a plan about it",
        )

    def test_clean_text_does_not_truncate_words_containing_ap_or_reuters(self):
        self.assertEqual(
            clean_text("The map - showing roads and a cap - worn by a gap - year."),
            "the map showing roads and a cap worn by a gap year",
        )

    def test_clean_text_repairs_named_entities_that_lost_the_ampersand(self):
        self.assertEqual(
            clean_text("He said, quot; hello nbsp; world amp; done"),
            "he said hello world done",
        )


if __name__ == "__main__":
    unittest.main()
