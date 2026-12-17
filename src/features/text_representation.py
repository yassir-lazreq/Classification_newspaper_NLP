from pathlib import Path
from typing import Generic, Sequence, TypedDict, TypeVar

import numpy as np
from gensim.models import Word2Vec
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from src.config import SEED

VectorizerT = TypeVar("VectorizerT", bound=CountVectorizer | TfidfVectorizer)


class OneHotEncoding(TypedDict):
    vocabulary: list[str]
    matrix: csr_matrix
    token_to_index: dict[str, int]


class VectorizerResult(TypedDict, Generic[VectorizerT]):
    matrix: csr_matrix
    vectorizer: VectorizerT


def one_hot_encode(tokens: Sequence[str]) -> OneHotEncoding:
    """Encode each token as a sparse one-hot row."""
    vocabulary = sorted(set(tokens))
    token_to_index = {token: index for index, token in enumerate(vocabulary)}
    row_indices = np.arange(len(tokens))
    column_indices = np.fromiter(
        (token_to_index[token] for token in tokens), dtype=np.int64, count=len(tokens)
    )
    matrix = csr_matrix(
        (np.ones(len(tokens), dtype=np.uint8), (row_indices, column_indices)),
        shape=(len(tokens), len(vocabulary)),
        dtype=np.uint8,
    )
    return {
        "vocabulary": vocabulary,
        "matrix": matrix,
        "token_to_index": token_to_index,
    }


def build_bow(
    corpus: Sequence[str], max_features: int = 5000
) -> VectorizerResult[CountVectorizer]:
    """Fit a bag-of-words vectorizer and return its training matrix."""
    vectorizer = CountVectorizer(max_features=max_features)
    matrix = csr_matrix(vectorizer.fit_transform(corpus))
    return {"matrix": matrix, "vectorizer": vectorizer}


def transform_bow(corpus: Sequence[str], vectorizer: CountVectorizer):
    """Transform documents with an already-fitted bag-of-words vectorizer."""
    return vectorizer.transform(corpus)


def build_tfidf(
    corpus: Sequence[str], max_features: int = 5000
) -> VectorizerResult[TfidfVectorizer]:
    """Fit a TF-IDF vectorizer and return its training matrix."""
    vectorizer = TfidfVectorizer(max_features=max_features)
    matrix = csr_matrix(vectorizer.fit_transform(corpus))
    return {"matrix": matrix, "vectorizer": vectorizer}


def transform_tfidf(corpus: Sequence[str], vectorizer: TfidfVectorizer):
    """Transform documents with an already-fitted TF-IDF vectorizer."""
    return vectorizer.transform(corpus)


def train_word2vec(
    tokenized_corpus: Sequence[Sequence[str]],
    mode: str = "cbow",
    vector_size: int = 100,
    window: int = 5,
    min_count: int = 2,
    epochs: int = 20,
    seed: int = SEED,
) -> Word2Vec:
    """Train reproducible CBOW or Skip-gram word embeddings."""
    if mode not in ("cbow", "skipgram"):
        raise ValueError("mode must be either 'cbow' or 'skipgram'.")
    if vector_size < 1:
        raise ValueError("vector_size must be greater than zero.")
    if window < 1:
        raise ValueError("window must be greater than zero.")
    if min_count < 1:
        raise ValueError("min_count must be greater than zero.")
    if epochs < 1:
        raise ValueError("epochs must be greater than zero.")

    return Word2Vec(
        sentences=tokenized_corpus,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        sg=int(mode == "skipgram"),
        workers=1,
        epochs=epochs,
        seed=seed,
    )


def get_document_vector(tokens: Sequence[str], model: Word2Vec) -> np.ndarray:
    """Average in-vocabulary word vectors into one document vector."""
    vectors = [model.wv[token] for token in tokens if token in model.wv]
    if not vectors:
        return np.zeros(model.vector_size, dtype=np.float32)
    return np.mean(vectors, axis=0, dtype=np.float32)


def get_corpus_vectors(
    tokenized_corpus: Sequence[Sequence[str]], model: Word2Vec
) -> np.ndarray:
    """Convert each tokenized document to a dense average embedding."""
    if len(tokenized_corpus) == 0:
        return np.empty((0, model.vector_size), dtype=np.float32)
    return np.vstack(
        [get_document_vector(tokens, model) for tokens in tokenized_corpus]
    )


def load_glove_vectors(
    glove_path: str | Path, vector_size: int = 100
) -> dict[str, np.ndarray]:
    """Load GloVe vectors, validating the configured dimensionality."""
    path = Path(glove_path)
    if not path.is_file():
        raise FileNotFoundError(f"GloVe file not found: {path}")
    if vector_size < 1:
        raise ValueError("vector_size must be greater than zero.")

    glove: dict[str, np.ndarray] = {}
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            parts = line.split()
            if len(parts) != vector_size + 1:
                raise ValueError(
                    f"Expected {vector_size} values on line {line_number} "
                    f"of {path}, got {len(parts) - 1}."
                )
            try:
                glove[parts[0]] = np.asarray(parts[1:], dtype=np.float32)
            except ValueError as error:
                raise ValueError(
                    f"Invalid numeric vector on line {line_number} of {path}."
                ) from error
    return glove


def get_document_vector_glove(
    tokens: Sequence[str],
    glove: dict[str, np.ndarray],
    vector_size: int = 100,
) -> np.ndarray:
    """Average available GloVe vectors into one document vector."""
    vectors = [glove[token] for token in tokens if token in glove]
    if not vectors:
        return np.zeros(vector_size, dtype=np.float32)
    if any(vector.shape != (vector_size,) for vector in vectors):
        raise ValueError(f"Every GloVe vector must have shape ({vector_size},).")
    return np.mean(vectors, axis=0, dtype=np.float32)


def get_corpus_vectors_glove(
    tokenized_corpus: Sequence[Sequence[str]],
    glove: dict[str, np.ndarray],
    vector_size: int = 100,
) -> np.ndarray:
    """Convert tokenized documents to dense average GloVe vectors."""
    if len(tokenized_corpus) == 0:
        return np.empty((0, vector_size), dtype=np.float32)
    return np.vstack(
        [
            get_document_vector_glove(tokens, glove, vector_size)
            for tokens in tokenized_corpus
        ]
    )


def most_similar_glove(
    word: str,
    glove: dict[str, np.ndarray],
    topn: int = 5,
) -> list[tuple[str, float]]:
    """Find nearest GloVe words by cosine similarity."""
    if topn < 1:
        raise ValueError("topn must be greater than zero.")
    if word not in glove:
        return []

    words = list(glove)
    matrix = np.stack([glove[token] for token in words])
    norms = np.linalg.norm(matrix, axis=1)
    if np.any(norms == 0):
        raise ValueError("GloVe vectors must not have zero magnitude.")
    similarities = matrix @ glove[word] / (norms * np.linalg.norm(glove[word]))
    word_index = words.index(word)
    similarities[word_index] = -np.inf
    nearest = np.argsort(similarities)[-topn:][::-1]
    return [(words[index], float(similarities[index])) for index in nearest]
