"""
Phase 1 Execution Script:
Online Learning under Recurring Concept Drift
- Generates recurring streams via RC-Gen (O1)
- Computes baseline-free recurrence metrics (O2):
  Warm-Start Accuracy W(c, k), Recovery Time R(c, k), Recurrence Gain G(c),
  Cohen's Kappa, and Prequential Accuracy.
- Evaluates Non-Adaptive Hoeffding Tree (Lower Bound) vs Concept Oracle (Upper Bound).
- Generates summary tables and publication figures.
"""
import argparse
import os
import sys
import numpy as np
import pandas as pd
from river import tree

from src.rcgen.benchmarks import (
    make_hyperplane_stream,
    make_stagger_stream,
    make_sea_stream,
    make_agrawal_stream,
)
from src.rcgen.transitions import AbruptTransition, GradualSigmoidTransition
from src.metrics.evaluator import PrequentialEvaluator, EvaluationReport
from src.utils.plotting import plot_prequential_accuracy, plot_warm_start_comparison


class ConceptOracleClassifier:
    """
    Oracle model that knows the true active concept ID.
    Maintains a dedicated Hoeffding tree per concept.
    Serves as the theoretical Upper Bound (UB) for recurrence exploitation.
    """
    def __init__(self):
        self.models = {}

    def predict_one(self, x, concept_id: int = 0):
        if concept_id not in self.models:
            self.models[concept_id] = tree.HoeffdingTreeClassifier()
        return self.models[concept_id].predict_one(x)

    def learn_one(self, x, y, concept_id: int = 0):
        if concept_id not in self.models:
            self.models[concept_id] = tree.HoeffdingTreeClassifier()
        self.models[concept_id].learn_one(x, y)


class OracleEvaluatorWrapper:
    """Wraps ConceptOracleClassifier so it can be evaluated by PrequentialEvaluator."""
    def __init__(self, oracle: ConceptOracleClassifier):
        self.oracle = oracle
        self.current_cid = 0

    def predict_one(self, x):
        return self.oracle.predict_one(x, concept_id=self.current_cid)

    def learn_one(self, x, y):
        self.oracle.learn_one(x, y, concept_id=self.current_cid)


def evaluate_oracle_on_stream(stream, evaluator: PrequentialEvaluator, stream_name: str) -> EvaluationReport:
    """Specialized evaluation loop for the Oracle to pass true concept IDs."""
    oracle = ConceptOracleClassifier()
    wrapper = OracleEvaluatorWrapper(oracle)

    preds, trues, cids, occs, seg_ids, correct_list = [], [], [], [], [], []
    segment_items = {}
    seg_cid = {}

    for item in stream:
        wrapper.current_cid = item.concept_id
        y_hat = wrapper.predict_one(item.x)
        if y_hat is None:
            y_hat = 0
        else:
            y_hat = int(y_hat)

        is_correct = int(y_hat == item.y)
        wrapper.learn_one(item.x, item.y)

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

    from src.metrics.stream_metrics import compute_cohens_kappa
    from src.metrics.recurrence import compute_warm_start_accuracy, compute_recovery_time, compute_recurrence_gain

    overall_acc = float(np.mean(corr_arr))
    kappa = compute_cohens_kappa(y_t, y_p)

    segment_summaries = []
    warm_start_dict = {}
    recovery_dict = {}

    for sid, seg_corr in segment_items.items():
        corr_np = np.array(seg_corr, dtype=int)
        cid = seg_cid[sid]
        if cid < 0:
            mask = (s_arr == sid)
            cid = int(c_arr[mask][0])
        mask = (s_arr == sid)
        occ = int(o_arr[mask][0])

        w_acc = compute_warm_start_accuracy(corr_np, warm_window=evaluator.warm_window)
        r_time, steady_acc, resolved = compute_recovery_time(
            corr_np,
            rolling_window=evaluator.recovery_window,
            recovery_threshold_factor=evaluator.recovery_threshold_factor,
            tail_fraction=evaluator.tail_fraction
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

    gains, mean_gain = compute_recurrence_gain(warm_start_dict)

    return EvaluationReport(
        model_name="Concept-Oracle (UB)",
        stream_name=stream_name,
        total_observations=len(y_p),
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


def run_phase1_experiments(quick: bool = False, seed: int = 42, output_dir: str = "output/phase1"):
    os.makedirs(f"{output_dir}/figures", exist_ok=True)
    os.makedirs(f"{output_dir}/tables", exist_ok=True)

    seg_len = 1000 if quick else 3000
    reps = 3
    warm_w = 200 if quick else 400
    roll_w = 50 if quick else 100

    print("=" * 78)
    print("PHASE 1 EXECUTION: RC-Gen Benchmark & Baseline-Free Recurrence Metrics")
    print(f"Config: quick={quick}, seed={seed}, seg_len={seg_len}, reps={reps}")
    print("=" * 78)

    evaluator = PrequentialEvaluator(
        warm_window=warm_w,
        recovery_window=roll_w,
        recovery_threshold_factor=0.95,
        tail_fraction=0.4
    )

    streams_to_run = [
        ("Agrawal", make_agrawal_stream(segment_length=seg_len, repetitions=reps, seed=seed)),
        ("SEA", make_sea_stream(segment_length=seg_len, repetitions=reps, seed=seed)),
        ("STAGGER", make_stagger_stream(segment_length=seg_len, repetitions=reps, seed=seed)),
        ("Hyperplane_Abrupt", make_hyperplane_stream(
            angles_deg=[0.0, 45.0, 90.0, 135.0],
            segment_length=seg_len,
            repetitions=reps,
            transition=AbruptTransition(),
            seed=seed
        )),
        ("Hyperplane_Gradual", make_hyperplane_stream(
            angles_deg=[0.0, 45.0, 90.0, 135.0],
            segment_length=seg_len,
            repetitions=reps,
            transition=GradualSigmoidTransition(transition_length=200 if quick else 500),
            seed=seed
        )),
    ]

    summary_records = []

    for name, stream in streams_to_run:
        print(f"\n---> Evaluating Stream: {name} ({stream.total_observations} observations) ...")

        # 1. Non-Adaptive Hoeffding Tree (Lower Bound)
        model_ht = tree.HoeffdingTreeClassifier()
        report_ht = evaluator.evaluate(
            model=model_ht,
            stream=stream,
            model_name="Non-Adaptive HT (LB)",
            stream_name=name
        )

        # 2. Concept Oracle (Upper Bound)
        # Re-instantiate stream for fresh iteration
        stream_oracle = streams_to_run[[s[0] for s in streams_to_run].index(name)][1]
        report_ub = evaluate_oracle_on_stream(
            stream=stream_oracle,
            evaluator=evaluator,
            stream_name=name
        )

        print(f"  [Non-Adaptive Tree] Acc: {report_ht.overall_accuracy*100:.2f}%, "
              f"Kappa: {report_ht.cohens_kappa:.3f}, Recurrence Gain G_bar: {report_ht.mean_recurrence_gain:+.4f}")
        print(f"  [Concept Oracle   ] Acc: {report_ub.overall_accuracy*100:.2f}%, "
              f"Kappa: {report_ub.cohens_kappa:.3f}, Recurrence Gain G_bar: {report_ub.mean_recurrence_gain:+.4f}")

        summary_records.append({
            "Stream": name,
            "Model": "Non-Adaptive HT (LB)",
            "Accuracy": report_ht.overall_accuracy,
            "Kappa": report_ht.cohens_kappa,
            "Mean_Recurrence_Gain_G": report_ht.mean_recurrence_gain,
        })
        summary_records.append({
            "Stream": name,
            "Model": "Concept Oracle (UB)",
            "Accuracy": report_ub.overall_accuracy,
            "Kappa": report_ub.cohens_kappa,
            "Mean_Recurrence_Gain_G": report_ub.mean_recurrence_gain,
        })

        # Save individual tables
        report_ht.to_summary_df().to_csv(f"{output_dir}/tables/{name}_NonAdaptiveHT.csv", index=False)
        report_ub.to_summary_df().to_csv(f"{output_dir}/tables/{name}_ConceptOracle.csv", index=False)

        # Generate figures for selected streams
        if name in ["Agrawal", "Hyperplane_Abrupt", "Hyperplane_Gradual"]:
            plot_prequential_accuracy(
                report_ht,
                window_size=roll_w * 2,
                save_path=f"{output_dir}/figures/{name}_prequential_HT.png"
            )
            plot_prequential_accuracy(
                report_ub,
                window_size=roll_w * 2,
                save_path=f"{output_dir}/figures/{name}_prequential_Oracle.png"
            )
            plot_warm_start_comparison(
                [report_ht, report_ub],
                save_path=f"{output_dir}/figures/{name}_warm_start_comparison.png"
            )

    summary_df = pd.DataFrame(summary_records)
    summary_csv_path = f"{output_dir}/tables/phase1_metrics_comparison.csv"
    summary_df.to_csv(summary_csv_path, index=False)

    print("\n" + "=" * 78)
    print("PHASE 1 SUMMARY METRICS TABLE")
    print("=" * 78)
    print(summary_df.to_string(index=False))
    print(f"\nAll Phase 1 outputs successfully written to ./{output_dir}/")
    print("=" * 78)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Phase 1 of Recurring Concept Drift Project")
    parser.add_argument("--quick", action="store_true", help="Run with smaller stream segments for rapid execution")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for generation")
    parser.add_argument("--output_dir", type=str, default="output/phase1", help="Output directory for results and plots")
    args = parser.parse_args()

    run_phase1_experiments(quick=args.quick, seed=args.seed, output_dir=args.output_dir)
