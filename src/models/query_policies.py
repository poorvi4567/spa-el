"""
Query policies for label-efficient stream learning (Section 1.8.3):
- RandomQueryPolicy: queries with uniform probability B.
- UncertaintyQueryPolicy: queries when active model prediction confidence is low.
- DriftAlarmQueryPolicy: low baseline rate, raises budget temporarily after a drift alarm.
- AmbiguityQueryPolicy (LESS): queries when top-2 posterior gap is below threshold tau.
"""
from abc import ABC, abstractmethod
from typing import Dict
import numpy as np


class BaseQueryPolicy(ABC):
    """Abstract base class for active label query policies."""

    def __init__(self, budget: float = 0.05, seed: int = 42):
        self.budget = float(np.clip(budget, 0.0, 1.0))
        self.rng = np.random.RandomState(seed)

    @abstractmethod
    def should_query(
        self,
        step: int,
        queries_used: int,
        posteriors: Dict[int, float],
        active_proba: Dict[int, float],
        drift_alarm: bool = False,
    ) -> bool:
        """Returns True if a label should be requested at the current step."""
        pass

    def _within_budget(self, step: int, queries_used: int) -> bool:
        if self.budget <= 0.0:
            return False
        if self.budget >= 1.0:
            return True
        # Allow small initial warmup slack (e.g., 5 queries) then enforce average rate <= budget
        return (queries_used / max(1, step)) < self.budget


class RandomQueryPolicy(BaseQueryPolicy):
    """Queries uniformly at random with probability equal to budget."""

    def should_query(
        self,
        step: int,
        queries_used: int,
        posteriors: Dict[int, float],
        active_proba: Dict[int, float],
        drift_alarm: bool = False,
    ) -> bool:
        if not self._within_budget(step, queries_used):
            return False
        return bool(self.rng.rand() < self.budget)


class UncertaintyQueryPolicy(BaseQueryPolicy):
    """
    Active learning uncertainty sampling on the active classifier's prediction:
    Queries when |P(y=1|x) - 0.5| < margin_threshold, subject to budget.
    """

    def __init__(self, budget: float = 0.05, margin_threshold: float = 0.25, seed: int = 42):
        super().__init__(budget=budget, seed=seed)
        self.margin_threshold = margin_threshold

    def should_query(
        self,
        step: int,
        queries_used: int,
        posteriors: Dict[int, float],
        active_proba: Dict[int, float],
        drift_alarm: bool = False,
    ) -> bool:
        if not self._within_budget(step, queries_used):
            return False
        if self.budget >= 1.0:
            return True
        p1 = active_proba.get(1, 0.5)
        margin = abs(p1 - 0.5)
        if margin < self.margin_threshold:
            return True
        # Small exploration floor so budget isn't starved
        return bool(self.rng.rand() < (0.1 * self.budget))


class DriftAlarmQueryPolicy(BaseQueryPolicy):
    """
    Drift-alarm-triggered querying (Castellani et al. / active learning under drift):
    Maintains a low background query rate (0.2 * budget) and boosts to high rate
    (1.0) for a short burst window after a drift alarm is triggered.
    """

    def __init__(self, budget: float = 0.05, burst_length: int = 60, seed: int = 42):
        super().__init__(budget=budget, seed=seed)
        self.burst_length = burst_length
        self.burst_remaining: int = 0

    def should_query(
        self,
        step: int,
        queries_used: int,
        posteriors: Dict[int, float],
        active_proba: Dict[int, float],
        drift_alarm: bool = False,
    ) -> bool:
        if drift_alarm:
            self.burst_remaining = self.burst_length
        if not self._within_budget(step, queries_used):
            return False
        if self.budget >= 1.0:
            return True
        if self.burst_remaining > 0:
            self.burst_remaining -= 1
            return True
        return bool(self.rng.rand() < (0.2 * self.budget))


class AmbiguityQueryPolicy(BaseQueryPolicy):
    """
    LESS Posterior-Ambiguity Query Policy:
    Queries labels when the top-2 posterior probability gap
        Delta = p_(1) - p_(2) < tau
    and budget remains, plus a small cold-start/exploration rate.
    """

    def __init__(self, budget: float = 0.05, tau: float = 0.35, warmup_steps: int = 100, seed: int = 42):
        super().__init__(budget=budget, seed=seed)
        self.tau = tau
        self.warmup_steps = warmup_steps

    def should_query(
        self,
        step: int,
        queries_used: int,
        posteriors: Dict[int, float],
        active_proba: Dict[int, float],
        drift_alarm: bool = False,
    ) -> bool:
        if not self._within_budget(step, queries_used):
            return False
        if self.budget >= 1.0:
            return True
        # Cold-start warmup when repository only has 1 state or very early in stream
        if step < self.warmup_steps or len(posteriors) <= 1:
            return bool(self.rng.rand() < min(1.0, self.budget * 2.0))

        sorted_probs = sorted(posteriors.values(), reverse=True)
        gap = sorted_probs[0] - sorted_probs[1]
        if gap < self.tau or drift_alarm:
            return True
        # Spend remaining budget on periodic exploration so novel concepts are not missed
        return bool(self.rng.rand() < self.budget)
