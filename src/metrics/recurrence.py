"""
Baseline-free recurrence metrics for concept drift streams.
Defines:
- Warm-Start Accuracy: W(c, k)
- Recovery Time: R(c, k)
- Recurrence Gain: G(c)
"""
from typing import Dict, List, Tuple, Optional
import numpy as np


def compute_warm_start_accuracy(
    correct_predictions: np.ndarray,
    warm_window: int = 500
) -> float:
    """
    Computes warm-start accuracy on the first N observations of a segment.
    """
    if len(correct_predictions) == 0:
        return 0.0
    w = min(warm_window, len(correct_predictions))
    return float(np.mean(correct_predictions[:w]))


def compute_recovery_time(
    correct_predictions: np.ndarray,
    rolling_window: int = 100,
    recovery_threshold_factor: float = 0.95,
    tail_fraction: float = 0.4
) -> Tuple[int, float, bool]:
    """
    Computes recovery time R(c, k):
    Observations until rolling accuracy reaches 95% (or recovery_threshold_factor)
    of steady-state accuracy A_steady(c, k).
    
    Returns:
        (recovery_time, steady_accuracy, resolved_flag)
    """
    n = len(correct_predictions)
    if n == 0:
        return 0, 0.0, False

    # Steady-state accuracy is measured over the tail fraction of the segment
    tail_start = int(n * (1.0 - tail_fraction))
    steady_acc = float(np.mean(correct_predictions[tail_start:]))
    target_acc = recovery_threshold_factor * steady_acc

    # If target is 0 or extremely low, recovery is instant
    if target_acc <= 0.0:
        return 1, steady_acc, True

    # Compute rolling accuracy along the segment
    roll_w = min(rolling_window, n)
    # Using cumulative moving window
    kernel = np.ones(roll_w) / roll_w
    # Mode 'valid' gives rolling means from index (roll_w - 1)
    rolling_acc = np.convolve(correct_predictions, kernel, mode="valid")

    resolved_indices = np.where(rolling_acc >= target_acc)[0]
    if len(resolved_indices) > 0:
        # Time to recovery: first index where window accuracy meets threshold
        # offset by window size so it reflects observations seen
        recovery_time = int(resolved_indices[0] + roll_w)
        return min(recovery_time, n), steady_acc, True
    else:
        # Not resolved within the segment
        return n, steady_acc, False


def compute_recurrence_gain(
    warm_start_dict: Dict[int, Dict[int, float]]
) -> Tuple[Dict[int, float], float]:
    """
    Computes Recurrence Gain G(c) per concept c and overall average Gain:
        G(c) = (1 / (K - 1)) * sum_{k=2}^K W(c, k) - W(c, 1)
    
    Parameters:
        warm_start_dict: {concept_id: {occurrence_k: warm_accuracy}}
        
    Returns:
        (gains_per_concept, mean_gain)
    """
    gains: Dict[int, float] = {}
    for cid, occ_dict in warm_start_dict.items():
        if 1 not in occ_dict:
            continue
        w1 = occ_dict[1]
        recurrent_w = [w for k, w in occ_dict.items() if k >= 2]
        if len(recurrent_w) > 0:
            gains[cid] = float(np.mean(recurrent_w) - w1)
        else:
            gains[cid] = 0.0  # Concept appeared only once, no recurrence

    mean_gain = float(np.mean(list(gains.values()))) if len(gains) > 0 else 0.0
    return gains, mean_gain
