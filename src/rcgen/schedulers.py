"""
Recurrence schedulers for RC-Gen.
Controls the order of concept activations and the duration of each concept occurrence.
Supports:
- PeriodicScheduler: strict repeating sequence (e.g. 0 -> 1 -> 2 -> 0 -> 1 -> 2).
- SemiPeriodicScheduler: repeating sequence with jittered / randomized segment lengths.
- ShuffledRoundScheduler: every concept appears once per round in a random permutation (as in SELeCT / EDA).
- MarkovScheduler: transition matrix P(c_next | c_curr).
"""
from typing import List, Tuple, Sequence, Optional
import numpy as np
from .base import BaseScheduler


class PeriodicScheduler(BaseScheduler):
    """
    Strict periodic recurrence. Concepts sequence in cyclic order:
    0, 1, ..., C-1 repeated for `repetitions` cycles, each lasting `segment_length` steps.
    """

    def __init__(self, segment_length: int = 5000, repetitions: int = 3, concept_sequence: Optional[Sequence[int]] = None):
        self.segment_length = segment_length
        self.repetitions = repetitions
        self.concept_sequence = list(concept_sequence) if concept_sequence is not None else None

    def get_schedule(self, num_concepts: int, rng: np.random.RandomState) -> List[Tuple[int, int]]:
        seq = self.concept_sequence or list(range(num_concepts))
        schedule = []
        for _ in range(self.repetitions):
            for c in seq:
                schedule.append((c, self.segment_length))
        return schedule


class SemiPeriodicScheduler(BaseScheduler):
    """
    Semi-periodic recurrence. Sequence is cyclic, but each segment duration is sampled
    uniformly from [min_segment_len, max_segment_len].
    """

    def __init__(self, min_segment_len: int = 3000, max_segment_len: int = 7000, repetitions: int = 3, concept_sequence: Optional[Sequence[int]] = None):
        self.min_segment_len = min_segment_len
        self.max_segment_len = max_segment_len
        self.repetitions = repetitions
        self.concept_sequence = list(concept_sequence) if concept_sequence is not None else None

    def get_schedule(self, num_concepts: int, rng: np.random.RandomState) -> List[Tuple[int, int]]:
        seq = self.concept_sequence or list(range(num_concepts))
        schedule = []
        for _ in range(self.repetitions):
            for c in seq:
                seg_len = int(rng.randint(self.min_segment_len, self.max_segment_len + 1))
                schedule.append((c, seg_len))
        return schedule


class ShuffledRoundScheduler(BaseScheduler):
    """
    Shuffled round recurrence (standard setup in recurring drift benchmarks such as SELeCT):
    Each round contains all concepts in a randomly permuted order.
    """

    def __init__(self, segment_length: int = 5000, repetitions: int = 3, concept_ids: Optional[Sequence[int]] = None):
        self.segment_length = segment_length
        self.repetitions = repetitions
        self.concept_ids = list(concept_ids) if concept_ids is not None else None

    def get_schedule(self, num_concepts: int, rng: np.random.RandomState) -> List[Tuple[int, int]]:
        c_ids = self.concept_ids or list(range(num_concepts))
        schedule = []
        for _ in range(self.repetitions):
            perm = list(rng.permutation(c_ids))
            for c in perm:
                schedule.append((int(c), self.segment_length))
        return schedule


class MarkovScheduler(BaseScheduler):
    """
    Markov Chain scheduler: concept transitions are determined by a transition probability matrix.
    Ensures recurring dynamics according to Markov transition dynamics.
    """

    def __init__(
        self,
        transition_matrix: np.ndarray,
        total_segments: int = 15,
        segment_length: int = 5000,
        start_concept: int = 0
    ):
        self.transition_matrix = np.array(transition_matrix, dtype=float)
        # Normalize rows to ensure valid probability distributions
        self.transition_matrix /= self.transition_matrix.sum(axis=1, keepdims=True)
        self.total_segments = total_segments
        self.segment_length = segment_length
        self.start_concept = start_concept

    def get_schedule(self, num_concepts: int, rng: np.random.RandomState) -> List[Tuple[int, int]]:
        schedule = []
        curr = self.start_concept
        for _ in range(self.total_segments):
            schedule.append((curr, self.segment_length))
            curr = int(rng.choice(num_concepts, p=self.transition_matrix[curr]))
        return schedule
