"""
RC-Gen: Recurring Concept Drift Generator
Base interfaces and data structures.
"""
from dataclasses import dataclass
from typing import Dict, Any, Tuple, Optional
from abc import ABC, abstractmethod
import numpy as np


@dataclass
class StreamItem:
    """A single observation in a recurring concept drift stream."""
    idx: int
    x: Dict[str, float]
    y: int
    concept_id: int
    occurrence: int       # 1-indexed appearance count of this concept
    segment_id: int       # 0-indexed segment sequence number
    is_transition: bool   # True if this point is in a gradual transition zone
    concept_name: str = ""
    scheduled_concept_id: int = -1


class BaseConcept(ABC):
    """Abstract base class for a stationary concept generator."""

    def __init__(self, concept_id: int, name: Optional[str] = None):
        self.concept_id = concept_id
        self.name = name or f"Concept_{concept_id}"

    @abstractmethod
    def sample(self, rng: np.random.RandomState) -> Tuple[Dict[str, float], int]:
        """Generate one (x, y) sample from this stationary concept."""
        pass


class BaseScheduler(ABC):
    """Abstract base class for recurring concept sequence and segment duration schedulers."""

    @abstractmethod
    def get_schedule(self, num_concepts: int, rng: np.random.RandomState) -> list[Tuple[int, int]]:
        """
        Returns a list of tuples: (concept_id, segment_length).
        e.g. [(0, 5000), (1, 5000), (0, 5000), ...]
        """
        pass


class BaseTransition(ABC):
    """Abstract base class for inter-concept transitions."""

    @abstractmethod
    def mix_sample(
         concept_a: BaseConcept,
        concept_b: BaseConcept,
        step_in_transition: int,
        transition_length: int,
        rng: np.random.RandomState
    ) -> Tuple[Dict[str, float], int, int, bool]:
        """
        Returns (x, y, active_concept_id, is_transition).
        """
        pass
