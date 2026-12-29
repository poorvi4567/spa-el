"""
Unit tests for Phase 2 baselines, Phase 3 LESS, and Phase 4 statistical tests.
"""
import unittest
import numpy as np
import pandas as pd
from src.rcgen.benchmarks import make_hyperplane_stream
from src.rcgen.schedulers import PeriodicScheduler
from src.models import (
    AdaptiveADWINHT,
    SELeCTSelector,
    FiCSUMSelector,
    RCDSelector,
    CPFSelector,
    LESSSelector,
    AmbiguityQueryPolicy,
    RandomQueryPolicy,
    UncertaintyQueryPolicy,
    DriftAlarmQueryPolicy,
)
from src.metrics.stats import friedman_nemenyi_test


class TestModelsAndLESS(unittest.TestCase):

    def setUp(self):
        self.stream = make_hyperplane_stream(
            angles_deg=[0.0, 90.0],
            segment_length=250,
            repetitions=2,
            scheduler=PeriodicScheduler(segment_length=250, repetitions=2),
            seed=42,
        )

    def test_baselines_run_prequentially(self):
        for cls in [AdaptiveADWINHT, SELeCTSelector, FiCSUMSelector, RCDSelector, CPFSelector]:
            model = cls()
            correct = []
            for item in self.stream:
                y_hat = model.predict_one(item.x)
                correct.append(int(y_hat == item.y))
                model.learn_one(item.x, item.y)
            acc = np.mean(correct)
            self.assertGreater(acc, 0.55, f"{cls.__name__} accuracy too low: {acc}")

    def test_less_budget_enforcement(self):
        budget = 0.05
        policy = AmbiguityQueryPolicy(budget=budget, tau=0.35, seed=42)
        less = LESSSelector(query_policy=policy, label_delay=0)

        correct = []
        for item in self.stream:
            y_hat, _ = less.step_stream(item.x, item.y)
            correct.append(int(y_hat == item.y))

        # Query rate should stay close to or below budget (+ tiny warmup slack)
        self.assertLessEqual(less.query_rate, budget + 0.02)
        self.assertGreater(less.queries_used, 0)

    def test_less_delayed_labels_and_retroactive(self):
        policy = AmbiguityQueryPolicy(budget=0.10, tau=0.4, seed=42)
        less = LESSSelector(query_policy=policy, label_delay=25, retroactive_correction=True)
        for item in self.stream:
            less.step_stream(item.x, item.y)
        self.assertGreater(less.queries_used, 0)
        self.assertEqual(less.total_seen, 1000)

    def test_all_query_policies(self):
        for p_cls in [RandomQueryPolicy, UncertaintyQueryPolicy, DriftAlarmQueryPolicy, AmbiguityQueryPolicy]:
            pol = p_cls(budget=0.10, seed=42)
            res = pol.should_query(
                step=50,
                queries_used=2,
                posteriors={0: 0.52, 1: 0.48},
                active_proba={0: 0.51, 1: 0.49},
                drift_alarm=True,
            )
            self.assertIsInstance(res, bool)

    def test_friedman_nemenyi(self):
        df = pd.DataFrame({
            "AlgoA": [0.95, 0.92, 0.94, 0.96, 0.93],
            "AlgoB": [0.85, 0.84, 0.86, 0.82, 0.81],
            "AlgoC": [0.70, 0.72, 0.68, 0.71, 0.69],
        })
        res = friedman_nemenyi_test(df)
        self.assertTrue(res["significant"])
        self.assertLess(res["p_value"], 0.05)
        self.assertAlmostEqual(res["avg_ranks"]["AlgoA"], 1.0)
        self.assertAlmostEqual(res["avg_ranks"]["AlgoC"], 3.0)


if __name__ == "__main__":
    unittest.main()
