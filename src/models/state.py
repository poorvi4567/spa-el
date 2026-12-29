"""
Concept State representation for recurring concept drift repositories.
A state S_i = (m_i, zeta_i) pairs a base classifier (Hoeffding Tree)
with a lightweight concept fingerprint and rolling performance statistics.
"""
from collections import deque
from typing import Dict, Any, Optional
import numpy as np
from river import tree


class ConceptState:
    """
    Represents a stored concept state S_i = (m_i, zeta_i).
    - m_i: HoeffdingTreeClassifier
    - zeta_i: lightweight running statistics (feature means, rolling accuracy, label counts)
    """

    def __init__(self, state_id: int, window_size: int = 100):
        self.state_id = state_id
        self.model = tree.HoeffdingTreeClassifier()
        self.window_size = window_size
        self.recent_correct: deque[int] = deque(maxlen=window_size)
        self.seen_count: int = 0
        self.last_used_step: int = 0

        # Lightweight unsupervised feature fingerprint (online Welford mean)
        self.feature_means: Dict[Any, float] = {}
        self.feature_m2: Dict[Any, float] = {}
        self.feature_count: int = 0

    def predict_one(self, x: Dict[Any, float]) -> int:
        pred = self.model.predict_one(x)
        return 0 if pred is None else int(pred)

    def predict_proba_one(self, x: Dict[Any, float]) -> Dict[int, float]:
        proba = self.model.predict_proba_one(x)
        if not proba:
            return {0: 0.5, 1: 0.5}
        p1 = float(proba.get(1, 0.0))
        p0 = float(proba.get(0, 1.0 - p1))
        total = p0 + p1
        if total <= 0:
            return {0: 0.5, 1: 0.5}
        return {0: p0 / total, 1: p1 / total}

    def learn_one(self, x: Dict[Any, float], y: int, step: int = 0) -> None:
        self.model.learn_one(x, int(y))
        self.seen_count += 1
        self.last_used_step = step
        self._update_fingerprint(x)

    def record_outcome(self, is_correct: int) -> None:
        self.recent_correct.append(int(is_correct))

    @property
    def window_accuracy(self) -> float:
        if not self.recent_correct:
            return 0.5
        return float(np.mean(self.recent_correct))

    @property
    def window_n(self) -> int:
        return len(self.recent_correct)

    def _update_fingerprint(self, x: Dict[Any, float]) -> None:
        self.feature_count += 1
        n = self.feature_count
        for k, v in x.items():
            try:
                val = float(v)
            except (TypeError, ValueError):
                continue
            prev_mean = self.feature_means.get(k, 0.0)
            delta = val - prev_mean
            new_mean = prev_mean + delta / n
            self.feature_means[k] = new_mean
            delta2 = val - new_mean
            self.feature_m2[k] = self.feature_m2.get(k, 0.0) + delta * delta2

    def feature_distance(self, other_means: Dict[Any, float]) -> float:
        """Normalized L2 distance between this state's feature means and another window's means."""
        if not self.feature_means or not other_means:
            return 0.0
        common_keys = set(self.feature_means.keys()) & set(other_means.keys())
        if not common_keys:
            return 0.0
        sq_diffs = []
        n = max(1, self.feature_count - 1)
        for k in common_keys:
            var = self.feature_m2.get(k, 0.0) / n
            std = np.sqrt(var) if var > 1e-8 else 1.0
            diff = (self.feature_means[k] - other_means[k]) / std
            sq_diffs.append(diff * diff)
        return float(np.sqrt(np.mean(sq_diffs)))
