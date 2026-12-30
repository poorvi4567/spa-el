"""
Prequential stream evaluator and EvaluationReport.
Runs standard test-then-train evaluation and computes complete recurrence metric suite.
"""
from dataclasses import dataclass
from typing import Dict, List, Any, Optional, Iterable
import numpy as np
import pandas as pd
from ..rcgen.base import StreamItem
from .recurrence import (
    compute_warm_start_accuracy,
    compute_recovery_time,
    compute_recurrence_gain,
)
from .stream_metrics import compute_cohens_kappa, compute_rolling_accuracy


@dataclass
class EvaluationReport:
    """Comprehensive summary of stream evaluation with recurrence metrics."""
    model_name: str
    stream_name: str
    total_observations: int
    overall_accuracy: float
    cohens_kappa: float
    warm_start_acc: Dict[int, Dict[int, float]]       # {concept_id: {occurrence: w_acc}}
    recovery_times: Dict[int, Dict[int, int]]         # {concept_id: {occurrence: r_time}}
    recurrence_gains: Dict[int, float]               # {concept_id: gain}
    mean_recurrence_gain: float
    segment_summaries: List[Dict[str, Any]]
    correct_predictions: np.ndarray
    y_true: np.ndarray
    y_pred: np.ndarray
    concept_ids: np.ndarray
    occurrences: np.ndarray
    segment_ids: np.ndarray

    def to_summary_df(self) -> pd.DataFrame:
        """Returns a DataFrame summarizing per-concept occurrence metrics."""
        rows = []
        for s in self.segment_summaries:
            cid = s["concept_id"]
            occ = s["occurrence"]
            rows.append({
                "Segment": s["segment_id"],
                "Concept": cid,
                "Occurrence": occ,
                "Obs Count": s["length"],
                "Segment Acc": round(s["accuracy"], 4),
                "Warm-Start Acc (W)": round(s["warm_start_acc"], 4),
                "Recovery Time (R)": s["recovery_time"],
                "Steady Acc": round(s["steady_acc"], 4),
                "Resolved": s["resolved"]
            })
        return pd.DataFrame(rows)

    def summary_table(self) -> str:
        """Returns formatted string overview of the evaluation."""
        df = self.to_summary_df()
        table_str = df.to_string(index=False)
        gains_str = ", ".join(f"C{c}: {g:+.4f}" for c, g in self.recurrence_gains.items())
        header = (
            f"====================================================================\n"
            f"Evaluation Report: {self.model_name} on {self.stream_name}\n"
            f"--------------------------------------------------------------------\n"
            f"Total Observations: {self.total_observations}\n"
            f"Overall Prequential Accuracy: {self.overall_accuracy * 100:.2f}%\n"
            f"Cohen's Kappa: {self.cohens_kappa:.4f}\n"
            f"Recurrence Gains G(c): [{gains_str}]\n"
            f"Mean Recurrence Gain G_bar: {self.mean_recurrence_gain:+.4f}\n"
            f"--------------------------------------------------------------------\n"
            f"Per-Segment Recurrence Breakdown:\n"
            f"{table_str}\n"
            f"===================================================================="
        )
        return header


class PrequentialEvaluator:
    """
    Standard prequential (test-then-train) evaluator with recurrence metrics.
    """

    def __init__(
        self,
        warm_window: int = 500,
        recovery_window: int = 100,
        recovery_threshold_factor: float = 0.95,
        tail_fraction: float = 0.4
    ):
        self.warm_window = warm_window
        self.recovery_window = recovery_window
        self.recovery_threshold_factor = recovery_threshold_factor
        self.tail_fraction = tail_fraction

    def evaluate(
        self,
        model: Any,
        stream: Iterable[StreamItem],
        model_name: str = "Learner",
        stream_name: str = "Stream",
        learn_enabled: bool = True
    ) -> EvaluationReport:
        """
        Executes prequential test-then-train on the stream.
        Model must implement `predict_one(x)` and (if learn_enabled) `learn_one(x, y)`.
        """
        preds = []
        trues = []
        cids = []
        occs = []
        seg_ids = []
        correct_list = []

        # We also collect per-segment slices
        current_seg_id = -1
        segment_items: Dict[int, List[int]] = {}
        seg_cid: Dict[int, int] = {}

        for item in stream:
            # 1. Test
            y_hat = model.predict_one(item.x)
            if y_hat is None:
                y_hat = 0
            else:
                y_hat = int(y_hat)

            is_correct = int(y_hat == item.y)

            # 2. Train
            if learn_enabled and hasattr(model, "learn_one"):
                model.learn_one(item.x, item.y)

            # Record
            preds.append(y_hat)
            trues.append(item.y)
            cids.append(item.concept_id)
            occs.append(item.occurrence)
            seg_ids.append(item.segment_id)
            seg_cid[item.segment_id] = item.scheduled_concept_id
            correct_list.append(is_correct)

            if item.segment_id not in segment_items:
                segment_items[item.segment_id] = []
            segment_items[item.segment_id].append(is_correct)

        y_p = np.array(preds, dtype=int)
        y_t = np.array(trues, dtype=int)
        c_arr = np.array(cids, dtype=int)
        o_arr = np.array(occs, dtype=int)
        s_arr = np.array(seg_ids, dtype=int)
        corr_arr = np.array(correct_list, dtype=int)

        n_total = len(y_p)
        overall_acc = float(np.mean(corr_arr)) if n_total > 0 else 0.0
        kappa = compute_cohens_kappa(y_t, y_p)

        # Compute recurrence metrics per segment
        segment_summaries = []
        warm_start_dict: Dict[int, Dict[int, float]] = {}
        recovery_dict: Dict[int, Dict[int, int]] = {}

        for sid, seg_corr in segment_items.items():
            corr_np = np.array(seg_corr, dtype=int)
            cid = seg_cid[sid]
            if cid < 0:
                mask = (s_arr == sid)
                cid = int(c_arr[mask][0])
            mask = (s_arr == sid)
            occ = int(o_arr[mask][0])

            w_acc = compute_warm_start_accuracy(corr_np, warm_window=self.warm_window)
            r_time, steady_acc, resolved = compute_recovery_time(
                corr_np,
                rolling_window=self.recovery_window,
                recovery_threshold_factor=self.recovery_threshold_factor,
                tail_fraction=self.tail_fraction
            )

            if cid not in warm_start_dict:
                warm_start_dict[cid] = {}
                recovery_dict[cid] = {}
            warm_start_dict[cid][occ] = w_acc
            recovery_dict[cid][occ] = r_time

            segment_summaries.append({
                "segment_id": sid,
                "concept_id": cid,
                "occurrence": occ,
                "length": len(seg_corr),
                "accuracy": float(np.mean(corr_np)),
                "warm_start_acc": w_acc,
                "recovery_time": r_time,
                "steady_acc": steady_acc,
                "resolved": resolved
            })

        # Compute recurrence gains
        gains, mean_gain = compute_recurrence_gain(warm_start_dict)

        return EvaluationReport(
            model_name=model_name,
            stream_name=stream_name,
            total_observations=n_total,
            overall_accuracy=overall_acc,
            cohens_kappa=kappa,
            warm_start_acc=warm_start_dict,
            recovery_times=recovery_dict,
            recurrence_gains=gains,
            mean_recurrence_gain=mean_gain,
            segment_summaries=segment_summaries,
            correct_predictions=corr_arr,
            y_true=y_t,
            y_pred=y_p,
            concept_ids=c_arr,
            occurrences=o_arr,
            segment_ids=s_arr
        )
