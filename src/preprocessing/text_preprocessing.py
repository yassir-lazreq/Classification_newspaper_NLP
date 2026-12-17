from __future__ import annotations

import html
import re
import unicodedata
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from transformers import AutoTokenizer


def ensure_nltk_resources():
    """Download the NLTK data packages used by this module when missing."""
    import nltk

    resources = (
        ("tokenizers/punkt", "punkt"),
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
    )
    for resource, package in resources:
        try:
            nltk.data.find(resource)
        except (LookupError, OSError):
            if not nltk.download(package, quiet=True):
                raise RuntimeError(f"Could not download the NLTK resource: {package}")


def clean_text(text: object) -> str:
    """Normalize AG News text, including common source tags and artifacts."""
    if not isinstance(text, str):
        return ""

    # Wire-service tags: "(Reuters) Reuters - ..." and "(AP) AP - ...".
    # Word boundaries keep ordinary words such as "map" intact.
    text = re.sub(r"\((?:reuters|ap)\)", " ", text, flags=re.I)
    text = re.sub(r"\b(?:reuters|ap)\b\s*[-–—]\s*", " ", text, flags=re.I)

    # The source CSV encodes line breaks as a backslash glued to the next word
    # ("Group,\which"). Remove only the backslash so the word survives.
    text = re.sub(r"\\", " ", text)

    # Some numeric entities lost their leading ampersand ("#39;" for "&#39;").
    text = re.sub(r"(?<!&)\s*#(\d{1,7});", r"&#\1;", text)
    # Some named entities lost it too ("quot;" for "&quot;", "nbsp;" for "&nbsp;").
    text = re.sub(
        r"(?<!&)\b(quot|amp|apos|nbsp|lt|gt|ndash|mdash|hellip|lsquo|rsquo|ldquo|rdquo);",
        r"&\1;",
        text,
    )
    return normalize_text(text, remove_punctuation=True)


def tokenize_words(text: str) -> list[str]:
    if not isinstance(text, str):
        return []

    from nltk.tokenize import word_tokenize

    return word_tokenize(text)


def tokenize_words_series(series):
    return series.apply(tokenize_words)


def load_subword_tokenizer(model_name: str = "bert-base-uncased") -> AutoTokenizer:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_name)


def tokenize_subwords(text: str, tokenizer: Any) -> list[str]:
    if not isinstance(text, str):
        return []
    return tokenizer.tokenize(text)


def tokenize_subwords_series(series, tokenizer):
    return series.apply(lambda text: tokenize_subwords(text, tokenizer))


def normalize_text(
    text: str,
    lowercase: bool = True,
    remove_html: bool = True,
    remove_urls: bool = True,
    remove_punctuation: bool = False,
    unicode_form: Literal["NFC", "NFD", "NFKC", "NFKD"] = "NFKC",
) -> str:
    if not isinstance(text, str):
        return ""

    if unicode_form:
        text = unicodedata.normalize(unicode_form, text)

    if remove_html:
        text = re.sub(r"</?[A-Za-z][A-Za-z0-9:-]*(?:\s+[^<>]*?)?\s*/?>", " ", text)
        text = re.sub(
            r"(?i)&(?:lt|#0*60|#x0*3c);|&(?:gt|#0*62|#x0*3e);",
            " ",
            text,
        )
        # Text can be escaped more than once ("&amp;quot;"), so decode until stable.
        for _ in range(3):
            decoded = html.unescape(text)  # type: ignore[reportAttributeAccessIssue]
            if decoded == text:
                break
            text = decoded

    if remove_urls:
        text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    if lowercase:
        text = text.lower()

    if remove_punctuation:
        text = re.sub(r"[^\w\s']", " ", text)
        text = re.sub(r"_+", " ", text)

    return re.sub(r"\s+", " ", text).strip()


@lru_cache(maxsize=1)
def _get_stop_words() -> set[str]:
    from nltk.corpus import stopwords

    return set(stopwords.words("english"))


def remove_stop_words(tokens: list[str]) -> list[str]:
    stop_words = _get_stop_words()
    return [token for token in tokens if token.lower() not in stop_words]


def remove_stop_words_series(series):
    return series.apply(remove_stop_words)


@lru_cache(maxsize=1)
def _get_stemmer():
    from nltk.stem import PorterStemmer

    return PorterStemmer()


def stem_tokens(tokens: list[str]) -> list[str]:
    stemmer = _get_stemmer()
    return [stemmer.stem(token) for token in tokens]


def stem_series(series):
    return series.apply(stem_tokens)


@lru_cache(maxsize=1)
def _get_lemmatizer():
    from nltk.stem import WordNetLemmatizer

    return WordNetLemmatizer()


def lemmatize_tokens(tokens: list[str]) -> list[str]:
    lemmatizer = _get_lemmatizer()
    return [lemmatizer.lemmatize(token) for token in tokens]


def lemmatize_series(series):
    return series.apply(lemmatize_tokens)
