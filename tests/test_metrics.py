"""
Unit tests for recurrence metrics, Cohen's Kappa, and PrequentialEvaluator.
"""
import unittest
import numpy as np
from src.metrics.recurrence import (
    compute_warm_start_accuracy,
    compute_recovery_time,
    compute_recurrence_gain,
)
from src.metrics.stream_metrics import compute_cohens_kappa, compute_concept_tracking_f1
from src.metrics.evaluator import PrequentialEvaluator
from src.rcgen.benchmarks import make_hyperplane_stream


class DummyConstantModel:
    def __init__(self, pred_val=1):
        self.pred_val = pred_val

    def predict_one(self, x):
        return self.pred_val

    def learn_one(self, x, y):
        pass


class TestMetrics(unittest.TestCase):

    def test_warm_start_accuracy(self):
        # 100 correct, followed by 100 incorrect
        flags = np.array([1]*100 + [0]*100)
        w50 = compute_warm_start_accuracy(flags, warm_window=50)
        self.assertEqual(w50, 1.0)

        w150 = compute_warm_start_accuracy(flags, warm_window=150)
        self.assertAlmostEqual(w150, 100.0 / 150.0, places=4)

    def test_recovery_time(self):
        # Starts 0 for 50 steps, then 1 for 150 steps (steady acc ~ 1.0)
        flags = np.array([0]*50 + [1]*150)
        # Window size 20, threshold 0.95 -> once rolling window has 19/20 ones
        r_time, steady_acc, resolved = compute_recovery_time(
            flags, rolling_window=20, recovery_threshold_factor=0.95, tail_fraction=0.4
        )
        self.assertTrue(resolved)
        self.assertAlmostEqual(steady_acc, 1.0, places=4)
        # Should recover around step 50 + 20 = 70
        self.assertTrue(50 <= r_time <= 80)

    def test_recurrence_gain(self):
        warm_start_dict = {
            0: {1: 0.60, 2: 0.90, 3: 0.90}, # recurrence mean = 0.90, gain = +0.30
            1: {1: 0.80, 2: 0.80, 3: 0.80}, # recurrence mean = 0.80, gain = 0.00
            2: {1: 0.70, 2: 0.50, 3: 0.50}, # recurrence mean = 0.50, gain = -0.20
        }
        gains, mean_gain = compute_recurrence_gain(warm_start_dict)
        self.assertAlmostEqual(gains[0], 0.30, places=4)
        self.assertAlmostEqual(gains[1], 0.00, places=4)
        self.assertAlmostEqual(gains[2], -0.20, places=4)
        # Mean of [+0.30, 0.00, -0.20] = +0.0333
        self.assertAlmostEqual(mean_gain, 0.10 / 3.0, places=4)

    def test_cohens_kappa(self):
        # Perfect agreement
        y_true = [0, 1, 0, 1, 1, 0]
        y_pred = [0, 1, 0, 1, 1, 0]
        self.assertAlmostEqual(compute_cohens_kappa(y_true, y_pred), 1.0, places=4)

        # Random / chance level with 50/50 balance
        y_true = [0]*50 + [1]*50
        y_pred = [1]*50 + [0]*50
        self.assertEqual(compute_cohens_kappa(y_true, y_pred), -1.0)

    def test_prequential_evaluator_run(self):
        stream = make_hyperplane_stream(
            angles_deg=[0.0, 90.0],
            segment_length=100,
            repetitions=2,
            seed=42
        )
        evaluator = PrequentialEvaluator(warm_window=30, recovery_window=10)
        report = evaluator.evaluate(
            model=DummyConstantModel(pred_val=1),
            stream=stream,
            model_name="ConstantOne",
            stream_name="Hyperplane_Test"
        )
        self.assertEqual(report.total_observations, 400)
        self.assertIn(0, report.warm_start_acc)
        self.assertIn(1, report.warm_start_acc)
        self.assertIn(0, report.recurrence_gains)


if __name__ == "__main__":
    unittest.main()
