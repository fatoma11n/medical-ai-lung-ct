import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def binary_classification_metrics(y_true, y_prob, threshold=0.5):
    """Compute general binary classification metrics."""

    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)

    y_pred = (y_prob >= threshold).astype(int)

    results = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(
            f1_score(y_true, y_pred, zero_division=0)
        )
    }

    if len(np.unique(y_true)) == 2:
        results["roc_auc"] = float(
            roc_auc_score(y_true, y_prob)
        )

    return results
