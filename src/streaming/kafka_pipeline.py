"""
Apache Kafka Streaming Pipeline for RC-Gen & LESS.

Decouples the recurring concept drift workflow into four Kafka topics:
  1. rcgen.raw-stream     : RC-Gen publishes (idx, x, metadata) without revealing y to the model
  2. less.label-queries   : LESS publishes query requests when posterior gap < tau
  3. less.delayed-labels  : Label Oracle publishes true y after `label_delay` steps
  4. less.predictions     : LESS publishes predictions, active state, and rolling metrics

Supports both:
  - Real Apache Kafka broker (via `kafka-python-ng` / `docker-compose.yml`)
  - `InMemoryBroker` fallback for local testing without Docker/network.
"""
import argparse
import json
from collections import defaultdict, deque
from dataclasses import asdict
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

from src.rcgen.base import StreamItem
from src.rcgen.benchmarks import make_agrawal_stream, make_hyperplane_stream, make_sea_stream, make_stagger_stream
from src.rcgen.transitions import AbruptTransition, GradualSigmoidTransition
from src.models import LESSSelector, AmbiguityQueryPolicy

TOPIC_RAW_STREAM = "rcgen.raw-stream"
TOPIC_LABEL_QUERIES = "less.label-queries"
TOPIC_DELAYED_LABELS = "less.delayed-labels"
TOPIC_PREDICTIONS = "less.predictions"


class InMemoryBroker:
    """Lightweight topic-based message broker mirroring Kafka's pub/sub semantics."""

    def __init__(self):
        self.topics: Dict[str, deque] = defaultdict(deque)

    def send(self, topic: str, value: Dict[str, Any]) -> None:
        self.topics[topic].append(value)

    def poll(self, topic: str, max_records: int = 100) -> List[Dict[str, Any]]:
        q = self.topics[topic]
        out = []
        while q and len(out) < max_records:
            out.append(q.popleft())
        return out


class _KafkaAdapter:
    """Wraps `kafka-python-ng` Producer/Consumer when a bootstrap server is provided."""

    def __init__(self, bootstrap_servers: str):
        try:
            from kafka import KafkaProducer, KafkaConsumer
        except ImportError as exc:
            raise RuntimeError(
                "kafka-python-ng is required for live Kafka mode. "
                "Install it with: pip install kafka-python-ng"
            ) from exc

        self._KafkaConsumer = KafkaConsumer
        self.bootstrap_servers = bootstrap_servers
        self.producer = KafkaProducer(
            bootstrap_servers=bootstrap_servers,
            value_serializer=lambda v: json.dumps(v).encode("utf-8"),
        )
        self.consumers: Dict[str, Any] = {}

    def send(self, topic: str, value: Dict[str, Any]) -> None:
        self.producer.send(topic, value=value)
        self.producer.flush()

    def poll(self, topic: str, max_records: int = 100) -> List[Dict[str, Any]]:
        if topic not in self.consumers:
            self.consumers[topic] = self._KafkaConsumer(
                topic,
                bootstrap_servers=self.bootstrap_servers,
                auto_offset_reset="earliest",
                enable_auto_commit=True,
                consumer_timeout_ms=250,
                value_deserializer=lambda b: json.loads(b.decode("utf-8")),
            )
        records = self.consumers[topic].poll(timeout_ms=100, max_records=max_records)
        out = []
        for msgs in records.values():
            for m in msgs:
                out.append(m.value)
        return out

    def close(self) -> None:
        self.producer.close()
        for c in self.consumers.values():
            c.close()


class KafkaStreamProducer:
    """Publishes RC-Gen StreamItems to `rcgen.raw-stream` (and keeps ground-truth y for the Oracle)."""

    def __init__(self, broker: Any):
        self.broker = broker
        self.ground_truth: Dict[int, int] = {}

    def publish_stream(self, stream: Iterable[StreamItem], max_items: Optional[int] = None) -> int:
        count = 0
        for item in stream:
            if max_items is not None and count >= max_items:
                break
            self.ground_truth[item.idx] = int(item.y)
            payload = {
                "idx": int(item.idx),
                "x": {str(k): float(v) if isinstance(v, (int, float, np.number)) else v for k, v in item.x.items()},
                "concept_id": int(item.concept_id),
                "scheduled_concept_id": int(item.scheduled_concept_id),
                "occurrence": int(item.occurrence),
                "segment_id": int(item.segment_id),
                "is_transition": bool(item.is_transition),
                "concept_name": item.concept_name,
            }
            self.broker.send(TOPIC_RAW_STREAM, payload)
            count += 1
        return count


class KafkaLabelOracle:
    """
    Simulates an external human/lab oracle:
    Reads `less.label-queries`, waits `label_delay` steps, and publishes revealed
    labels onto `less.delayed-labels`.
    """

    def __init__(self, broker: Any, ground_truth: Dict[int, int], label_delay: int = 0):
        self.broker = broker
        self.ground_truth = ground_truth
        self.label_delay = max(0, int(label_delay))
        self.pending: deque = deque()

    def tick(self, current_step: int) -> int:
        for q in self.broker.poll(TOPIC_LABEL_QUERIES, max_records=500):
            idx = int(q["idx"])
            self.pending.append((current_step + self.label_delay, idx))

        released = 0
        while self.pending and self.pending[0][0] <= current_step:
            _, idx = self.pending.popleft()
            if idx in self.ground_truth:
                self.broker.send(TOPIC_DELAYED_LABELS, {"idx": idx, "y": self.ground_truth[idx]})
                released += 1
        return released


class KafkaLESSConsumer:
    """
    Consumes observations from `rcgen.raw-stream`, emits query requests to
    `less.label-queries`, consumes revealed labels from `less.delayed-labels`,
    and publishes predictions to `less.predictions`.
    """

    def __init__(
        self,
        broker: Any,
        model: Optional[LESSSelector] = None,
    ):
        self.broker = broker
        self.model = model or LESSSelector(query_policy=AmbiguityQueryPolicy(budget=0.10, tau=0.35), label_delay=0)
        self._snapshots: Dict[int, tuple] = {}

    def process_batch(self, ground_truth: Dict[int, int], oracle: Optional[KafkaLabelOracle] = None, max_records: int = 50) -> List[Dict[str, Any]]:
        results = []
        for msg in self.broker.poll(TOPIC_RAW_STREAM, max_records=max_records):
            idx = int(msg["idx"])
            x = msg["x"]
            self.model.total_seen += 1
            self.model.step += 1

            # 1. Predict
            y_hat = self.model.predict_one(x)
            conf = max(self.model._last_active_proba.values())
            self.model._conf_detector.update(1.0 - conf)
            drift_alarm = bool(self.model._conf_detector.drift_detected)

            # 2. Query decision
            queried = self.model.query_policy.should_query(
                step=self.model.step,
                queries_used=self.model.queries_used,
                posteriors=self.model.posteriors,
                active_proba=self.model._last_active_proba,
                drift_alarm=drift_alarm,
            )
            if queried:
                self.model.queries_used += 1
                self._snapshots[idx] = (
                    x,
                    dict(self.model._last_preds),
                    self.model._last_bg_pred,
                    self.model.active_state_id,
                )
                self.broker.send(TOPIC_LABEL_QUERIES, {"idx": idx, "step": self.model.step})

            if drift_alarm and not self.model._bg_active:
                from src.models.state import ConceptState
                self.model.bg_state = ConceptState(-1, window_size=self.model.window_size)
                self.model._bg_active = True

            # 3. Oracle tick + consume any arrived labels
            if oracle is not None:
                oracle.tick(self.model.step)
            for lbl in self.broker.poll(TOPIC_DELAYED_LABELS, max_records=200):
                l_idx = int(lbl["idx"])
                l_y = int(lbl["y"])
                if l_idx in self._snapshots:
                    lx, snap_preds, snap_bg, snap_sid = self._snapshots.pop(l_idx)
                    is_delayed = (oracle is not None and oracle.label_delay > 0)
                    self.model._apply_label(lx, l_y, snap_preds, snap_bg, snap_sid, is_delayed=is_delayed)

            y_true = ground_truth.get(idx)
            event = {
                "idx": idx,
                "y_pred": int(y_hat),
                "y_true": y_true,
                "correct": int(y_hat == y_true) if y_true is not None else None,
                "active_state_id": int(self.model.active_state_id),
                "concept_id": int(msg["concept_id"]),
                "queried": bool(queried),
                "query_rate": round(self.model.query_rate, 4),
            }
            self.broker.send(TOPIC_PREDICTIONS, event)
            results.append(event)
        return results


def run_kafka_pipeline(
    stream_name: str = "Hyperplane",
    seg_len: int = 400,
    budget: float = 0.10,
    label_delay: int = 50,
    bootstrap_servers: Optional[str] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Runs an end-to-end Kafka (or InMemoryBroker) pipeline and returns summary metrics."""
    if stream_name == "Agrawal":
        stream = make_agrawal_stream(segment_length=seg_len, repetitions=3, seed=seed)
    elif stream_name == "SEA":
        stream = make_sea_stream(segment_length=seg_len, repetitions=3, seed=seed)
    elif stream_name == "STAGGER":
        stream = make_stagger_stream(segment_length=seg_len, repetitions=3, seed=seed)
    else:
        stream = make_hyperplane_stream(
            angles_deg=[0.0, 45.0, 90.0, 135.0],
            segment_length=seg_len,
            repetitions=3,
            transition=AbruptTransition(),
            seed=seed,
        )

    broker = _KafkaAdapter(bootstrap_servers) if bootstrap_servers else InMemoryBroker()
    try:
        producer = KafkaStreamProducer(broker)
        n_published = producer.publish_stream(stream)
        oracle = KafkaLabelOracle(broker, producer.ground_truth, label_delay=label_delay)
        consumer = KafkaLESSConsumer(
            broker,
            model=LESSSelector(
                query_policy=AmbiguityQueryPolicy(budget=budget, tau=0.35, seed=seed),
                label_delay=label_delay,
                retroactive_correction=True,
            ),
        )

        all_events = []
        while len(all_events) < n_published:
            batch = consumer.process_batch(producer.ground_truth, oracle=oracle, max_records=100)
            if not batch:
                break
            all_events.extend(batch)

        acc = float(np.mean([e["correct"] for e in all_events if e["correct"] is not None])) if all_events else 0.0
        return {
            "mode": "kafka" if bootstrap_servers else "in_memory",
            "stream": stream_name,
            "published": n_published,
            "processed": len(all_events),
            "accuracy": round(acc, 4),
            "queries_used": consumer.model.queries_used,
            "query_rate": round(consumer.model.query_rate, 4),
            "states_created": len(consumer.model.states),
        }
    finally:
        if hasattr(broker, "close"):
            broker.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run RC-Gen & LESS Kafka Pipeline")
    ap.add_argument("--stream", default="Hyperplane", choices=["Hyperplane", "Agrawal", "SEA", "STAGGER"])
    ap.add_argument("--seg_len", type=int, default=400)
    ap.add_argument("--budget", type=float, default=0.10)
    ap.add_argument("--delay", type=int, default=50)
    ap.add_argument("--bootstrap", type=str, default=None, help="Kafka bootstrap server (e.g. localhost:9092)")
    args = ap.parse_args()

    summary = run_kafka_pipeline(
        stream_name=args.stream,
        seg_len=args.seg_len,
        budget=args.budget,
        label_delay=args.delay,
        bootstrap_servers=args.bootstrap,
    )
    print(json.dumps(summary, indent=2))
