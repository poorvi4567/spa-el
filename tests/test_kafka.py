"""
Unit tests for Kafka streaming pipeline (using InMemoryBroker).
"""
import unittest
from src.streaming import run_kafka_pipeline


class TestKafkaPipeline(unittest.TestCase):

    def test_kafka_pipeline_end_to_end(self):
        res = run_kafka_pipeline(
            stream_name="Hyperplane",
            seg_len=300,
            budget=0.10,
            label_delay=20,
            bootstrap_servers=None,
            seed=42,
        )
        self.assertEqual(res["mode"], "in_memory")
        self.assertEqual(res["published"], 3600)
        self.assertEqual(res["processed"], 3600)
        self.assertGreater(res["accuracy"], 0.60)
        self.assertGreater(res["queries_used"], 0)
        self.assertLessEqual(res["query_rate"], 0.12)


if __name__ == "__main__":
    unittest.main()
