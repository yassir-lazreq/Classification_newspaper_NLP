import html
import re


def clean_text(text):
    """Nettoie simplement le texte des articles AG News."""
    if not isinstance(text, str):
        return ""

    text = re.sub(r"\(reuters\)|reuters\s+-|\(ap\)|ap\s+-", " ", text, flags=re.IGNORECASE)
    text = text.replace("#39;", "'")
    text = html.unescape(text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-zA-Z0-9\s']", " ", text)
    text = re.sub(r"\s+'", "'", text)
    return " ".join(text.lower().split())


def normalize_text(text, remove_punctuation=False):
    """Met en minuscules et enlève les espaces inutiles."""
    if not isinstance(text, str):
        return ""
    text = html.unescape(text).lower()
    text = re.sub(r"<[^>]+>|https?://\S+|www\.\S+", " ", text)
    if remove_punctuation:
        text = re.sub(r"[^a-z0-9\s']", " ", text)
    return " ".join(text.split())


def tokenize_words(text):
    from nltk.tokenize import word_tokenize

    return word_tokenize(text) if isinstance(text, str) else []


def tokenize_words_series(series):
    return series.apply(tokenize_words)


def load_subword_tokenizer(model_name="bert-base-uncased"):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_name)


def tokenize_subwords_series(series, tokenizer):
    return series.apply(lambda text: tokenizer.tokenize(text) if isinstance(text, str) else [])


def ensure_nltk_resources():
    import nltk

    for package in ["punkt", "punkt_tab", "stopwords", "wordnet"]:
        nltk.download(package, quiet=True)


def remove_stop_words(tokens):
    from nltk.corpus import stopwords

    words_to_remove = set(stopwords.words("english"))
    return [word for word in tokens if word.lower() not in words_to_remove]


def remove_stop_words_series(series):
    return series.apply(remove_stop_words)


def stem_tokens(tokens):
    from nltk.stem import PorterStemmer

    stemmer = PorterStemmer()
    return [stemmer.stem(word) for word in tokens]


def stem_series(series):
    return series.apply(stem_tokens)


def lemmatize_tokens(tokens):
    from nltk.stem import WordNetLemmatizer

    lemmatizer = WordNetLemmatizer()
    return [lemmatizer.lemmatize(word) for word in tokens]


def lemmatize_series(series):
    return series.apply(lemmatize_tokens)
