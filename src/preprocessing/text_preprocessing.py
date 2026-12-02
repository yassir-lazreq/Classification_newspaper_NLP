import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from transformers import AutoTokenizer
import re
import html
import unicodedata

nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)


# 1. WORD TOKENIZATION (NLTK)

def tokenize_words(text: str) -> list[str]:
    if not isinstance(text, str):
        return []
    return word_tokenize(text)


def tokenize_words_series(series):
    return series.apply(tokenize_words)


# 2. SUBWORD TOKENIZATION (BPE / WordPiece)

def load_subword_tokenizer(model_name: str = "bert-base-uncased") -> AutoTokenizer:
    return AutoTokenizer.from_pretrained(model_name)


def tokenize_subwords(text: str, tokenizer) -> list[str]:
    if not isinstance(text, str):
        return []
    return tokenizer.tokenize(text)


def tokenize_subwords_series(series, tokenizer):
    return series.apply(lambda t: tokenize_subwords(t, tokenizer))


def normalize_text(
    text,
    lowercase=True,
    remove_html=True,
    remove_urls=True,
    remove_punctuation=False,
    unicode_form="NFKC"
):
    # """
    # Normalize a text for NLP processing.

    # Parameters:
    #     text (str): Input text.
    #     lowercase (bool): Convert text to lowercase.
    #     remove_html (bool): Remove HTML tags and decode HTML entities.
    #     remove_urls (bool): Remove URLs.
    #     remove_punctuation (bool): Remove punctuation.
    #     unicode_form (str): Unicode normalization form.

    # Returns:
    #     str: Normalized text.
    # """

    if not isinstance(text, str):
        return ""

    # 1. Normalize Unicode characters
    if unicode_form:
        text = unicodedata.normalize(unicode_form, text)

    # 2. Decode HTML entities and remove HTML tags
    if remove_html:
        text = html.unescape(text)
        text = re.sub(r"<[^>]+>", " ", text)

    # 3. Remove URLs
    if remove_urls:
        text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    # 4. Convert to lowercase
    if lowercase:
        text = text.lower()

    # 5. Remove punctuation (optional)
    if remove_punctuation:
        text = re.sub(r"[^\w\s']", " ", text)
        text = re.sub(r"_+", " ", text)

    # 6. Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


# 4. STOP WORDS

STOP_WORDS = set(stopwords.words("english"))

def remove_stop_words(tokens: list[str]) -> list[str]:
    return [t for t in tokens if t.lower() not in STOP_WORDS]

def remove_stop_words_series(series):
    return series.apply(remove_stop_words)


# 5. STEMMING

_stemmer = PorterStemmer()

def stem_tokens(tokens: list[str]) -> list[str]:
    return [_stemmer.stem(t) for t in tokens]

def stem_series(series):
    return series.apply(stem_tokens)


# 6. LEMMATIZATION

_lemmatizer = WordNetLemmatizer()

def lemmatize_tokens(tokens: list[str]) -> list[str]:
    return [_lemmatizer.lemmatize(t) for t in tokens]

def lemmatize_series(series):
    return series.apply(lemmatize_tokens)
