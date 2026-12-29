"""
Statistical significance tests (Phase 4):
- Friedman test across multiple datasets / seeds
- Nemenyi post-hoc critical difference (CD) calculation
"""
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from scipy import stats


# Studentized range q_alpha / sqrt(2) critical values for Nemenyi test at alpha = 0.05
# Keys: number of compared algorithms k = 2..10
_NEMENYI_Q_005 = {
    2: 1.960,
    3: 2.343,
    4: 2.569,
    5: 2.728,
    6: 2.850,
    7: 2.949,
    8: 3.031,
    9: 3.102,
    10: 3.164,
}


def friedman_nemenyi_test(scores_df: pd.DataFrame) -> Dict[str, object]:
    """
    Runs Friedman rank test on a DataFrame where:
    - rows = datasets / stream-seed blocks (N blocks)
    - columns = algorithms (k algorithms)
    Higher score is better (e.g. Accuracy, Kappa, or Recurrence Gain).
    Returns statistic, p_value, average_ranks, and Nemenyi critical difference (alpha=0.05).
    """
    algos = list(scores_df.columns)
    n_blocks, k = scores_df.shape
    if k < 2 or n_blocks < 2:
        return {
            "friedman_stat": 0.0,
            "p_value": 1.0,
            "critical_difference": 0.0,
            "avg_ranks": {a: 1.0 for a in algos},
            "significant": False,
        }

    # Rank descending (rank 1 = best)
    ranks = scores_df.rank(axis=1, ascending=False, method="average")
    avg_ranks = ranks.mean(axis=0).to_dict()

    stat, p_val = stats.friedmanchisquare(*[scores_df[col].to_numpy() for col in algos])

    q_alpha = _NEMENYI_Q_005.get(k, 3.164)
    cd = q_alpha * np.sqrt((k * (k + 1)) / (6.0 * n_blocks))

    return {
        "friedman_stat": float(stat),
        "p_value": float(p_val),
        "critical_difference": float(cd),
        "avg_ranks": {a: float(r) for a, r in avg_ranks.items()},
        "significant": bool(p_val < 0.05),
    }
