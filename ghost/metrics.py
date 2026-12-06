from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
from sklearn.metrics import auc, confusion_matrix, roc_curve


@dataclass(frozen=True)
class BiometricMetrics:
    fpr: np.ndarray
    tpr: np.ndarray
    thresholds: np.ndarray
    roc_auc: float
    eer: float
    eer_threshold: float
    accuracy_at_eer: float
    far_at_eer: float
    frr_at_eer: float


def compute_biometric_metrics(y_true: np.ndarray, distances: np.ndarray) -> BiometricMetrics:
    """
    Evaluate verification performance from binary labels (1=genuine, 0=forgery)
    and pairwise Euclidean distances (smaller = more similar).
    """
    y_true = np.asarray(y_true, dtype=np.int32).ravel()
    distances = np.asarray(distances, dtype=np.float64).ravel()

    # Use negative distance as similarity score for ROC
    scores = -distances
    fpr, tpr, neg_thresholds = roc_curve(y_true, scores, pos_label=1)
    roc_auc = float(auc(fpr, tpr))

    fnr = 1.0 - tpr
    diff = np.abs(fnr - fpr)
    eer_idx = int(np.nanargmin(diff))
    eer = float(0.5 * (fpr[eer_idx] + fnr[eer_idx]))
    eer_threshold = float(-neg_thresholds[eer_idx])
    if not np.isfinite(eer_threshold):
        eer_threshold = float(np.median(distances))

    stats = evaluate_at_threshold(y_true, distances, eer_threshold)
    return BiometricMetrics(
        fpr=fpr,
        tpr=tpr,
        thresholds=-neg_thresholds,
        roc_auc=roc_auc,
        eer=eer,
        eer_threshold=eer_threshold,
        accuracy_at_eer=stats["accuracy"],
        far_at_eer=stats["far"],
        frr_at_eer=stats["frr"],
    )


def evaluate_at_threshold(y_true: np.ndarray, distances: np.ndarray, threshold: float) -> Dict[str, float]:
    """Compute FAR, FRR, Accuracy, Precision, F1 and confusion counts at distance <= threshold."""
    y_true = np.asarray(y_true, dtype=np.int32).ravel()
    distances = np.asarray(distances, dtype=np.float64).ravel()
    y_pred = (distances <= threshold).astype(np.int32)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    total = max(1, int(tn + fp + fn + tp))
    far = float(fp / max(1, fp + tn))
    frr = float(fn / max(1, fn + tp))
    acc = float((tp + tn) / total)
    prec = float(tp / max(1, tp + fp))
    rec = float(tp / max(1, tp + fn))
    f1 = float(2.0 * prec * rec / max(1e-9, prec + rec))

    return {
        "accuracy": acc,
        "far": far,
        "frr": frr,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }


def distance_to_confidence(distance: float, threshold: float, steepness: float = 4.5) -> float:
    """Scale-invariant logistic calibration mapping distance vs threshold into [0, 100]% confidence."""
    scale = max(0.12, float(threshold))
    z = steepness * (threshold - distance) / scale
    prob = 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))
    return float(prob * 100.0)
