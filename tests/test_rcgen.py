"""
Unit tests for RC-Gen generator, concepts, schedulers, and transitions.
"""
import unittest
import numpy as np
from src.rcgen.base import BaseConcept
from src.rcgen.concepts import HyperplaneConcept, GaussianMixtureConcept
from src.rcgen.schedulers import PeriodicScheduler, SemiPeriodicScheduler, ShuffledRoundScheduler, MarkovScheduler
from src.rcgen.transitions import AbruptTransition, GradualSigmoidTransition
from src.rcgen.generator import RCGenStream
from src.rcgen.benchmarks import make_hyperplane_stream, make_stagger_stream


class TestRCGen(unittest.TestCase):

    def test_hyperplane_similarity(self):
        # 0 rad (pointing along x0) vs pi/2 rad (pointing along x1)
        c0 = HyperplaneConcept.from_angle_2d(0, 0.0)
        c1 = HyperplaneConcept.from_angle_2d(1, np.pi / 2.0)
        c2 = HyperplaneConcept.from_angle_2d(2, 0.0)

        # Dot product
        cos_0_1 = np.dot(c0.weights, c1.weights) / (np.linalg.norm(c0.weights) * np.linalg.norm(c1.weights))
        cos_0_2 = np.dot(c0.weights, c2.weights) / (np.linalg.norm(c0.weights) * np.linalg.norm(c2.weights))

        self.assertAlmostEqual(cos_0_1, 0.0, places=5)
        self.assertAlmostEqual(cos_0_2, 1.0, places=5)

    def test_stream_schedule_and_counts(self):
        stream = make_hyperplane_stream(
            angles_deg=[0.0, 90.0],
            segment_length=100,
            repetitions=3,
            scheduler=PeriodicScheduler(segment_length=100, repetitions=3),
            seed=42
        )
        info = stream.get_stream_info()
        self.assertEqual(info["total_observations"], 600)
        self.assertEqual(info["num_segments"], 6)
        self.assertEqual(info["num_concepts"], 2)
        self.assertEqual(info["num_drifts"], 5)
        self.assertEqual(info["num_recurrences"], 4) # 3 occurrences each -> 2 recurrences each

        items = list(stream)
        self.assertEqual(len(items), 600)
        self.assertEqual(items[0].idx, 0)
        self.assertEqual(items[-1].idx, 599)
        self.assertEqual(items[0].occurrence, 1)
        self.assertEqual(items[250].occurrence, 2)
        self.assertEqual(items[450].occurrence, 3)

    def test_gradual_transition_flags(self):
        stream = make_hyperplane_stream(
            angles_deg=[0.0, 90.0],
            segment_length=200,
            repetitions=2,
            transition=GradualSigmoidTransition(transition_length=50),
            scheduler=PeriodicScheduler(segment_length=200, repetitions=2),
            seed=42
        )
        items = list(stream)
        # First segment should have no transition items
        first_seg_trans = [it.is_transition for it in items[:200]]
        self.assertFalse(any(first_seg_trans))

        # Second segment should have gradual transition on the first 50 items
        second_seg_trans = [it.is_transition for it in items[200:250]]
        self.assertTrue(all(second_seg_trans))

        # Rest of second segment should be false
        rest_second_seg = [it.is_transition for it in items[250:400]]
        self.assertFalse(any(rest_second_seg))

    def test_markov_scheduler(self):
        T = np.array([
            [0.1, 0.9],
            [0.8, 0.2]
        ])
        sched = MarkovScheduler(transition_matrix=T, total_segments=10, segment_length=50)
        schedule = sched.get_schedule(num_concepts=2, rng=np.random.RandomState(42))
        self.assertEqual(len(schedule), 10)
        for cid, length in schedule:
            self.assertIn(cid, [0, 1])
            self.assertEqual(length, 50)


if __name__ == "__main__":
    unittest.main()
