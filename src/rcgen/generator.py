"""
RCGenStream: Main Recurring Concept Drift Generator engine.
Integrates concepts, schedulers, transition mechanics, and noise models.
"""
from typing import List, Dict, Union, Iterator, Optional, Any
import numpy as np
import pandas as pd
from .base import BaseConcept, BaseScheduler, BaseTransition, StreamItem
from .transitions import AbruptTransition, GradualSigmoidTransition


class RCGenStream:
    """
    Configurable recurring concept drift stream generator.
    """

    def __init__(
        self,
        concepts: List[BaseConcept],
        scheduler: BaseScheduler,
        transition: Optional[BaseTransition] = None,
        feature_noise_std: float = 0.0,
        label_noise: float = 0.0,
        seed: int = 42
    ):
        self.concepts = {c.concept_id: c for c in concepts}
        self.num_concepts = len(concepts)
        self.scheduler = scheduler
        self.transition = transition if transition is not None else AbruptTransition()
        self.feature_noise_std = float(feature_noise_std)
        self.label_noise = float(label_noise)
        self.seed = seed

        # Build schedule
        rng_sched = np.random.RandomState(self.seed)
        self.schedule = self.scheduler.get_schedule(self.num_concepts, rng_sched)

        # Precompute segment boundaries and occurrence tracking
        self.concept_occurrences: Dict[int, int] = {}
        self.segment_metadata = []
        start_idx = 0
        for seg_id, (cid, length) in enumerate(self.schedule):
            self.concept_occurrences[cid] = self.concept_occurrences.get(cid, 0) + 1
            occ = self.concept_occurrences[cid]
            self.segment_metadata.append({
                "segment_id": seg_id,
                "concept_id": cid,
                "occurrence": occ,
                "start_idx": start_idx,
                "end_idx": start_idx + length,
                "length": length,
                "concept_name": self.concepts[cid].name
            })
            start_idx += length
        self.total_observations = start_idx

    def __iter__(self) -> Iterator[StreamItem]:
        rng = np.random.RandomState(self.seed + 1000)
        for c in self.concepts.values():
            if hasattr(c, "_reset_generator"):
                c._reset_generator()
        global_idx = 0

        is_gradual = isinstance(self.transition, GradualSigmoidTransition)
        trans_len = self.transition.transition_length if is_gradual else 0

        for seg_info in self.segment_metadata:
            seg_id = seg_info["segment_id"]
            curr_cid = seg_info["concept_id"]
            curr_concept = self.concepts[curr_cid]
            seg_len = seg_info["length"]
            occ = seg_info["occurrence"]

            # If gradual transition is active and this is not the first segment:
            # the beginning of this segment transitions from prev_concept to curr_concept
            prev_concept = None
            if is_gradual and seg_id > 0:
                prev_cid = self.segment_metadata[seg_id - 1]["concept_id"]
                prev_concept = self.concepts[prev_cid]

            for step in range(seg_len):
                if prev_concept is not None and step < trans_len:
                    # In gradual transition zone
                    x, y, active_cid, is_trans = self.transition.mix_sample(
                        concept_a=prev_concept,
                        concept_b=curr_concept,
                        step_in_transition=step,
                        transition_length=trans_len,
                        rng=rng
                    )
                else:
                    x, y = curr_concept.sample(rng)
                    active_cid = curr_cid
                    is_trans = False

                # Inject feature noise
                if self.feature_noise_std > 0.0:
                    x = {k: v + rng.normal(0.0, self.feature_noise_std) for k, v in x.items()}

                # Inject label noise (flip binary label)
                if self.label_noise > 0.0:
                    if rng.rand() < self.label_noise:
                        y = 1 - y

                yield StreamItem(
                    idx=global_idx,
                    x=x,
                    y=y,
                    concept_id=active_cid,
                    occurrence=occ,
                    segment_id=seg_id,
                    is_transition=is_trans,
                    concept_name=self.concepts[active_cid].name,
                    scheduled_concept_id=curr_cid
                )
                global_idx += 1

    def take(self, n: int) -> List[StreamItem]:
        """Take the first n items from the stream."""
        items = []
        for i, item in enumerate(self):
            if i >= n:
                break
            items.append(item)
        return items

    def to_dataframe(self, max_rows: Optional[int] = None) -> pd.DataFrame:
        """Convert stream items into a pandas DataFrame."""
        rows = []
        for i, item in enumerate(self):
            if max_rows is not None and i >= max_rows:
                break
            row = dict(item.x)
            row["y"] = item.y
            row["concept_id"] = item.concept_id
            row["occurrence"] = item.occurrence
            row["segment_id"] = item.segment_id
            row["is_transition"] = item.is_transition
            rows.append(row)
        return pd.DataFrame(rows)

    def get_stream_info(self) -> Dict[str, Any]:
        """Return high-level summary of the generated stream."""
        total_drifts = len(self.schedule) - 1
        recurrence_count = sum(max(0, occ - 1) for occ in self.concept_occurrences.values())
        return {
            "total_observations": self.total_observations,
            "num_concepts": self.num_concepts,
            "num_segments": len(self.schedule),
            "num_drifts": total_drifts,
            "num_recurrences": recurrence_count,
            "concept_occurrences": dict(self.concept_occurrences),
            "transition_type": type(self.transition).__name__,
            "feature_noise_std": self.feature_noise_std,
            "label_noise": self.label_noise,
            "seed": self.seed
        }
