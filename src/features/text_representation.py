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


# 4. WORD2VEC (CBOW et Skip-gram)

from gensim.models import Word2Vec
import numpy as np


def train_word2vec(tokenized_corpus: list[list[str]], mode: str = "cbow", vector_size: int = 100, window: int = 5, min_count: int = 2) -> Word2Vec:
    # mode "cbow" → sg=0, mode "skipgram" → sg=1
    sg = 0 if mode == "cbow" else 1
    model = Word2Vec(
        sentences=tokenized_corpus,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        sg=sg,
        workers=4,
        epochs=5
    )
    return model


def get_document_vector(tokens: list[str], model: Word2Vec) -> np.ndarray:
    vectors = [model.wv[w] for w in tokens if w in model.wv]
    if not vectors:
        return np.zeros(model.vector_size)
    return np.mean(vectors, axis=0)


def get_corpus_vectors(tokenized_corpus: list[list[str]], model: Word2Vec) -> np.ndarray:
    return np.array([get_document_vector(tokens, model) for tokens in tokenized_corpus])


# 5. GLOVE

def load_glove_vectors(glove_path: str) -> dict:
    glove = {}
    with open(glove_path, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            word = parts[0]
            glove[word] = np.array(parts[1:], dtype=np.float32)
    return glove


def get_document_vector_glove(tokens: list[str], glove: dict, vector_size: int = 100) -> np.ndarray:
    vectors = [glove[w] for w in tokens if w in glove]
    if not vectors:
        return np.zeros(vector_size)
    return np.mean(vectors, axis=0)


def get_corpus_vectors_glove(tokenized_corpus: list[list[str]], glove: dict, vector_size: int = 100) -> np.ndarray:
    return np.array([get_document_vector_glove(tokens, glove, vector_size) for tokens in tokenized_corpus])
