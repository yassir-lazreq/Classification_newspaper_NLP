from collections.abc import Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.config import LABELS


def evaluate_classifier(
    true_labels: Sequence[int],
    predicted_labels: Sequence[int],
    class_names: Sequence[str] = LABELS,
) -> dict[str, object]:
    """Calculate classification metrics and a fixed-order confusion matrix."""
    y_true = np.asarray(true_labels)
    y_pred = np.asarray(predicted_labels)
    names = list(class_names)

    if not names:
        raise ValueError("class_names must contain at least one class.")
    if y_true.ndim != 1 or y_pred.ndim != 1:
        raise ValueError("Labels must be one-dimensional sequences.")
    if len(y_true) == 0 or len(y_pred) == 0:
        raise ValueError("true_labels and predicted_labels must not be empty.")
    if len(y_true) != len(y_pred):
        raise ValueError("true_labels and predicted_labels must have equal lengths.")

    valid_labels = np.arange(len(names))
    if not np.isin(y_true, valid_labels).all() or not np.isin(
        y_pred, valid_labels
    ).all():
        raise ValueError(f"Labels must be integers from 0 to {len(names) - 1}.")

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=valid_labels,
            target_names=names,
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            y_true,
            y_pred,
            labels=valid_labels,
        ),
    }
