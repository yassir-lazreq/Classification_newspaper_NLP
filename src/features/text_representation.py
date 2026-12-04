from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer


def one_hot_encode(tokens):
    """Crée un vecteur binaire pour chaque mot."""
    vocabulary = sorted(set(tokens))
    word_to_number = {word: number for number, word in enumerate(vocabulary)}
    rows = range(len(tokens))
    columns = [word_to_number[word] for word in tokens]
    matrix = csr_matrix((np.ones(len(tokens)), (rows, columns)), shape=(len(tokens), len(vocabulary)))
    return {"vocabulary": vocabulary, "matrix": matrix}


def build_bow(texts, max_features=5000):
    """Compte les mots de chaque texte."""
    vectorizer = CountVectorizer(max_features=max_features)
    matrix = vectorizer.fit_transform(texts)
    return matrix, vectorizer


def build_tfidf(texts, max_features=5000):
    """Compte les mots en réduisant le poids des mots très fréquents."""
    vectorizer = TfidfVectorizer(max_features=max_features)
    matrix = vectorizer.fit_transform(texts)
    return matrix, vectorizer


def train_word2vec(tokenized_texts, mode="cbow", vector_size=100):
    """Entraîne Word2Vec en mode CBOW ou Skip-gram."""
    from gensim.models import Word2Vec

    if mode not in ["cbow", "skipgram"]:
        raise ValueError("mode doit être 'cbow' ou 'skipgram'")
    return Word2Vec(
        sentences=tokenized_texts,
        vector_size=vector_size,
        window=5,
        min_count=2,
        sg=1 if mode == "skipgram" else 0,
        workers=1,
        seed=42,
    )


def average_word_vectors(tokens, model):
    """Calcule un seul vecteur en faisant la moyenne des mots connus."""
    vectors = [model.wv[word] for word in tokens if word in model.wv]
    if not vectors:
        return np.zeros(model.vector_size)
    return np.mean(vectors, axis=0)


def load_glove_vectors(path):
    """Charge les vecteurs GloVe depuis un fichier texte local."""
    vectors = {}
    with Path(path).open(encoding="utf-8") as file:
        for line in file:
            parts = line.split()
            vectors[parts[0]] = np.array(parts[1:], dtype=np.float32)
    return vectors


def average_glove_vectors(tokens, vectors, vector_size=100):
    """Calcule un vecteur moyen à partir de GloVe."""
    found = [vectors[word] for word in tokens if word in vectors]
    if not found:
        return np.zeros(vector_size)
    return np.mean(found, axis=0)
