"""Classical classification baselines for the AG News task.

These give a reference point for the neural model: the same train/test split,
the same cleaning, but sparse or averaged-embedding features and a linear
classifier. They are intentionally simple and fast.
"""

from __future__ import annotations

import time
from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.config import SEED
from src.evaluate import evaluate_classifier
from src.features import (
    build_bow,
    build_tfidf,
    get_corpus_vectors,
    train_word2vec,
    transform_bow,
    transform_tfidf,
)


def _logistic_regression() -> LogisticRegression:
    return LogisticRegression(
        max_iter=1000,
        C=4.0,
        n_jobs=-1,
        random_state=SEED,
    )


def _score(
    method: str,
    classifier: str,
    train_features,
    train_labels: Sequence[int],
    test_features,
    test_labels: Sequence[int],
    train_seconds: float,
) -> dict[str, object]:
    model = _logistic_regression()
    model.fit(train_features, train_labels)
    predictions = model.predict(test_features)
    metrics = evaluate_classifier(test_labels, predictions)
    return {
        "representation": method,
        "classifier": classifier,
        "accuracy": metrics["accuracy"],
        "f1_macro": metrics["f1_macro"],
        "train_seconds": round(train_seconds, 1),
    }


def compare_representations(
    train_texts: Sequence[str],
    train_labels: Sequence[int],
    test_texts: Sequence[str],
    test_labels: Sequence[int],
    max_features: int = 30_000,
    include_word2vec: bool = True,
) -> pd.DataFrame:
    """Fit and score BoW, TF-IDF, and (optionally) Word2Vec baselines."""
    if len(train_texts) != len(train_labels):
        raise ValueError("train_texts and train_labels must have equal lengths.")
    if len(test_texts) != len(test_labels):
        raise ValueError("test_texts and test_labels must have equal lengths.")
    if len(train_texts) == 0 or len(test_texts) == 0:
        raise ValueError("Training and test data must not be empty.")
    if max_features < 1:
        raise ValueError("max_features must be greater than zero.")

    results: list[dict[str, object]] = []

    started = time.perf_counter()
    bow = build_bow(train_texts, max_features=max_features)
    results.append(
        _score(
            "Bag of words",
            "Logistic regression",
            bow["matrix"],
            train_labels,
            transform_bow(test_texts, bow["vectorizer"]),
            test_labels,
            time.perf_counter() - started,
        )
    )
    del bow

    started = time.perf_counter()
    tfidf = build_tfidf(train_texts, max_features=max_features)
    results.append(
        _score(
            "TF-IDF",
            "Logistic regression",
            tfidf["matrix"],
            train_labels,
            transform_tfidf(test_texts, tfidf["vectorizer"]),
            test_labels,
            time.perf_counter() - started,
        )
    )
    del tfidf

    if include_word2vec:
        started = time.perf_counter()
        train_tokens = [text.split() for text in train_texts]
        test_tokens = [text.split() for text in test_texts]
        word2vec = train_word2vec(train_tokens, mode="cbow", seed=SEED)
        results.append(
            _score(
                "Word2Vec CBOW mean",
                "Logistic regression",
                get_corpus_vectors(train_tokens, word2vec),
                train_labels,
                get_corpus_vectors(test_tokens, word2vec),
                test_labels,
                time.perf_counter() - started,
            )
        )

    return (
        pd.DataFrame(results)
        .sort_values("accuracy", ascending=False)
        .reset_index(drop=True)
    )
