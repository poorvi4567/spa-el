"""
Standard streaming evaluation metrics:
- Cohen's Kappa
- Rolling Accuracy
- Concept-Tracking F1 (C-F1)
"""
from typing import Sequence, Dict, Tuple
import numpy as np


def compute_cohens_kappa(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """
    Computes Cohen's Kappa coefficient:
        kappa = (p_o - p_e) / (1 - p_e)
    handles binary and multiclass stream evaluations.
    """
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)
    n = len(y_t)
    if n == 0:
        return 0.0

    p_o = np.mean(y_t == y_p)

    classes = np.unique(np.concatenate([y_t, y_p]))
    p_e = 0.0
    for c in classes:
        p_true_c = np.mean(y_t == c)
        p_pred_c = np.mean(y_p == c)
        p_e += p_true_c * p_pred_c

    if p_e >= 1.0 or (1.0 - p_e) == 0.0:
        return 1.0 if p_o == 1.0 else 0.0

    kappa = (p_o - p_e) / (1.0 - p_e)
    return float(kappa)


def compute_rolling_accuracy(correct_flags: Sequence[int], window_size: int = 500) -> np.ndarray:
    """
    Computes rolling accuracy curve over the stream with a fixed window size.
    """
    flags = np.asarray(correct_flags, dtype=float)
    n = len(flags)
    if n == 0:
        return np.array([])
    w = min(window_size, n)
    kernel = np.ones(w) / float(w)
    return np.convolve(flags, kernel, mode="valid")


def compute_concept_tracking_f1(true_concept_ids: Sequence[int], selected_state_ids: Sequence[int]) -> float:
    """
    Computes Concept-Tracking F1 (C-F1):
    Maps each state ID to the most frequent true concept ID it predicted,
    then evaluates macro F1 score of concept identification.
    """
    from collections import Counter
    c_true = np.asarray(true_concept_ids)
    s_pred = np.asarray(selected_state_ids)

    if len(c_true) == 0:
        return 0.0

    # Build optimal state -> concept mapping via majority vote
    state_to_concept = {}
    for sid in np.unique(s_pred):
        mask = (s_pred == sid)
        counts = Counter(c_true[mask])
        state_to_concept[sid] = counts.most_common(1)[0][0]

    mapped_preds = np.array([state_to_concept.get(s, -1) for s in s_pred])

    # Compute macro F1
    classes = np.unique(c_true)
    f1s = []
    for c in classes:
        tp = np.sum((mapped_preds == c) & (c_true == c))
        fp = np.sum((mapped_preds == c) & (c_true != c))
        fn = np.sum((mapped_preds != c) & (c_true == c))
        denom = (2 * tp + fp + fn)
        f1 = (2.0 * tp / denom) if denom > 0 else 0.0
        f1s.append(f1)

    return float(np.mean(f1s)) if len(f1s) > 0 else 0.0
