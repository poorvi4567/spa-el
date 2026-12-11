"""
Transition managers for recurring concept drift.
Supports:
- AbruptTransition: sharp concept change at boundary.
- GradualSigmoidTransition: probabilistic sigmoid mixing over a specified window.
"""
from typing import Tuple, Dict
from abc import ABC, abstractmethod
import numpy as np
from .base import BaseConcept, BaseTransition


class AbruptTransition(BaseTransition):
    """
    Abrupt / sudden transition. The concept switch happens instantaneously
    at the boundary between segments.
    """

    def mix_sample(
        self,
        concept_a: BaseConcept,
        concept_b: BaseConcept,
        step_in_transition: int,
        transition_length: int,
        rng: np.random.RandomState
    ) -> Tuple[Dict[str, float], int, int, bool]:
        # For abrupt transition, step 0 starts concept_b immediately
        x, y = concept_b.sample(rng)
        return x, y, concept_b.concept_id, False


class GradualSigmoidTransition(BaseTransition):
    """
    Gradual transition using a sigmoid mixing probability:
        P(concept_b) = 1 / (1 + exp(-s * (t - t_mid) / W))
    where:
        W = transition_length
        t = step_in_transition in [0, W - 1]
        t_mid = (W - 1) / 2
        s = slope sharpness parameter (default: 10.0)
    """

    def __init__(self, transition_length: int = 500, slope: float = 10.0):
        if transition_length < 1:
            raise ValueError("transition_length must be >= 1")
        self.transition_length = transition_length
        self.slope = slope

    def mix_sample(
        self,
        concept_a: BaseConcept,
        concept_b: BaseConcept,
        step_in_transition: int,
        transition_length: int,
        rng: np.random.RandomState
    ) -> Tuple[Dict[str, float], int, int, bool]:
        W = float(transition_length if transition_length > 0 else self.transition_length)
        t = float(step_in_transition)
        t_mid = (W - 1.0) / 2.0
        # Scaled position in [-slope/2, slope/2]
        z = self.slope * (t - t_mid) / W
        prob_b = 1.0 / (1.0 + np.exp(-z))

        if rng.rand() < prob_b:
            x, y = concept_b.sample(rng)
            active_id = concept_b.concept_id
        else:
            x, y = concept_a.sample(rng)
            active_id = concept_a.concept_id

        return x, y, active_id, True
