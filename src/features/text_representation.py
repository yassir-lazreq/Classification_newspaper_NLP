from sklearn.preprocessing import LabelBinarizer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer


# 1. ONE-HOT ENCODING

def one_hot_encode(tokens: list[str]) -> dict:
    lb = LabelBinarizer()
    vocab = sorted(set(tokens))
    lb.fit(vocab)
    matrix = lb.transform(tokens)
    return {"vocab": vocab, "matrix": matrix, "encoder": lb}


# 2. BAG OF WORDS (BoW)

def build_bow(corpus: list[str], max_features: int = 5000) -> dict:
    vectorizer = CountVectorizer(max_features=max_features)
    matrix = vectorizer.fit_transform(corpus)
    return {"matrix": matrix, "vectorizer": vectorizer}


def transform_bow(corpus: list[str], vectorizer: CountVectorizer):
    return vectorizer.transform(corpus)


# 3. TF-IDF (variante pondérée du BoW)

def build_tfidf(corpus: list[str], max_features: int = 5000) -> dict:
    vectorizer = TfidfVectorizer(max_features=max_features)
    matrix = vectorizer.fit_transform(corpus)
    return {"matrix": matrix, "vectorizer": vectorizer}


def transform_tfidf(corpus: list[str], vectorizer: TfidfVectorizer):
    return vectorizer.transform(corpus)
