"""
Phases 2, 3 & 4 Execution Script:
- Phase 2: Full-label comparison of baselines (Non-Adaptive HT, ADWIN-HT, RCD, CPF, FiCSUM, SELeCT, Oracle)
- Phase 3: Label-budgeted comparison (1%, 5%, 10%, 100%) of query policies (Random, Uncertainty, Drift-Alarm, LESS Ambiguity)
           + Delayed-label ablation (Retroactive Correction ON vs OFF)
- Phase 4: Multi-seed Friedman + Nemenyi statistical tests & publication figures
"""
import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from river import tree

from src.rcgen.benchmarks import (
    make_hyperplane_stream,
    make_stagger_stream,
    make_sea_stream,
    make_agrawal_stream,
)
from src.rcgen.transitions import AbruptTransition, GradualSigmoidTransition
from src.metrics.stream_metrics import compute_cohens_kappa, compute_concept_tracking_f1
from src.metrics.recurrence import compute_warm_start_accuracy, compute_recurrence_gain
from src.metrics.stats import friedman_nemenyi_test
from src.models import (
    AdaptiveADWINHT,
    SELeCTSelector,
    FiCSUMSelector,
    RCDSelector,
    CPFSelector,
    LESSSelector,
    RandomQueryPolicy,
    UncertaintyQueryPolicy,
    DriftAlarmQueryPolicy,
    AmbiguityQueryPolicy,
)


def make_stream(name: str, seg_len: int, reps: int, seed: int, label_noise: float = 0.0):
    if name == "Agrawal":
        s = make_agrawal_stream(segment_length=seg_len, repetitions=reps, seed=seed)
    elif name == "SEA":
        s = make_sea_stream(segment_length=seg_len, repetitions=reps, seed=seed)
    elif name == "STAGGER":
        s = make_stagger_stream(segment_length=seg_len, repetitions=reps, seed=seed)
    elif name == "Hyperplane_Abrupt":
        s = make_hyperplane_stream(
            angles_deg=[0.0, 45.0, 90.0, 135.0],
            segment_length=seg_len,
            repetitions=reps,
            transition=AbruptTransition(),
            label_noise=label_noise,
            seed=seed,
        )
    elif name == "Hyperplane_Gradual":
        s = make_hyperplane_stream(
            angles_deg=[0.0, 45.0, 90.0, 135.0],
            segment_length=seg_len,
            repetitions=reps,
            transition=GradualSigmoidTransition(transition_length=min(300, seg_len // 4)),
            label_noise=label_noise,
            seed=seed,
        )
    else:
        raise ValueError(f"Unknown stream: {name}")
    s.label_noise = label_noise
    return s


def evaluate_model(model, stream, warm_window: int = 300, is_oracle: bool = False, is_less: bool = False):
    """Runs prequential evaluation and returns Accuracy, Kappa, C-F1, Mean Recurrence Gain, Query Rate."""
    preds, trues, cids, occs, seg_ids, state_ids, correct_list = [], [], [], [], [], [], []
    oracle_trees = {}
    seg_cid = {}

    for item in stream:
        if is_oracle:
            cid = item.concept_id
            if cid not in oracle_trees:
                oracle_trees[cid] = tree.HoeffdingTreeClassifier()
            y_hat = oracle_trees[cid].predict_one(item.x)
            y_hat = 0 if y_hat is None else int(y_hat)
            oracle_trees[cid].learn_one(item.x, item.y)
            sid = cid
        elif is_less:
            y_hat, _ = model.step_stream(item.x, item.y)
            sid = model.active_state_id
        else:
            y_hat = model.predict_one(item.x)
            y_hat = 0 if y_hat is None else int(y_hat)
            model.learn_one(item.x, item.y)
            sid = getattr(model, "active_state_id", 0)

        preds.append(y_hat)
        trues.append(item.y)
        cids.append(item.concept_id)
        occs.append(item.occurrence)
        seg_ids.append(item.segment_id)
        seg_cid[item.segment_id] = item.scheduled_concept_id
        state_ids.append(sid)
        correct_list.append(int(y_hat == item.y))

    y_p = np.array(preds, dtype=int)
    y_t = np.array(trues, dtype=int)
    c_arr = np.array(cids, dtype=int)
    o_arr = np.array(occs, dtype=int)
    s_arr = np.array(seg_ids, dtype=int)
    st_arr = np.array(state_ids, dtype=int)
    corr = np.array(correct_list, dtype=int)

    acc = float(np.mean(corr))
    kappa = compute_cohens_kappa(y_t, y_p)
    cf1 = compute_concept_tracking_f1(c_arr, st_arr)

    warm_dict = {}
    for seg_id in np.unique(s_arr):
        mask = s_arr == seg_id
        cid = seg_cid[seg_id]
        if cid < 0:
            cid = int(c_arr[mask][0])
        occ = int(o_arr[mask][0])
        w_acc = compute_warm_start_accuracy(corr[mask], warm_window=warm_window)
        warm_dict.setdefault(cid, {})[occ] = w_acc
    _, mean_gain = compute_recurrence_gain(warm_dict)

    q_rate = model.query_rate if is_less else 1.0
    return {
        "Accuracy": acc,
        "Kappa": kappa,
        "C_F1": cf1,
        "Recurrence_Gain": mean_gain,
        "Query_Rate": q_rate,
    }


def run_all_phases(quick: bool = False, output_dir: str = "output/phase2_4"):
    os.makedirs(f"{output_dir}/tables", exist_ok=True)
    os.makedirs(f"{output_dir}/figures", exist_ok=True)

    seg_len = 800 if quick else 1500
    warm_w = 200 if quick else 300
    reps = 3
    seeds = [42, 43] if quick else [42, 43, 44]
    streams = ["Agrawal", "SEA", "STAGGER", "Hyperplane_Abrupt", "Hyperplane_Gradual"]

    print("=" * 78)
    print(f"EXECUTING PHASES 2, 3 & 4 (quick={quick}, seg_len={seg_len}, seeds={seeds})")
    print("=" * 78)

    # ------------------------------------------------------------------
    # PHASE 2: Full-Label Baselines Comparison
    # ------------------------------------------------------------------
    print("\n[Phase 2] Running full-label baseline comparison ...")
    baseline_defs = [
        ("Non-Adaptive HT (LB)", lambda: tree.HoeffdingTreeClassifier(), False),
        ("ADWIN-HT", lambda: AdaptiveADWINHT(), False),
        ("RCD", lambda: RCDSelector(), False),
        ("CPF", lambda: CPFSelector(), False),
        ("FiCSUM", lambda: FiCSUMSelector(), False),
        ("SELeCT", lambda: SELeCTSelector(), False),
        ("Concept Oracle (UB)", lambda: None, True),
    ]

    p2_rows = []
    for s_name in streams:
        for seed in seeds:
            for m_name, m_fn, is_ora in baseline_defs:
                stream = make_stream(s_name, seg_len=seg_len, reps=reps, seed=seed)
                res = evaluate_model(m_fn(), stream, warm_window=warm_w, is_oracle=is_ora)
                p2_rows.append({"Stream": s_name, "Seed": seed, "Model": m_name, **res})

    p2_df = pd.DataFrame(p2_rows)
    p2_summary = p2_df.groupby(["Stream", "Model"], sort=False)[["Accuracy", "Kappa", "C_F1", "Recurrence_Gain"]].mean().reset_index()
    p2_df.to_csv(f"{output_dir}/tables/phase2_baselines_raw.csv", index=False)
    p2_summary.to_csv(f"{output_dir}/tables/phase2_baselines_summary.csv", index=False)

    print("\n--- Phase 2 Mean Results Across Seeds ---")
    print(p2_summary.pivot(index="Stream", columns="Model", values="Accuracy").round(4).to_string())

    # ------------------------------------------------------------------
    # PHASE 3: LESS & Label-Budget / Query-Policy Comparison
    # ------------------------------------------------------------------
    print("\n[Phase 3] Running label-budget & query-policy experiments (1%, 5%, 10%, 100%) ...")
    budgets = [0.01, 0.05, 0.10, 1.00]
    policies = [
        ("Random", lambda b, s: RandomQueryPolicy(budget=b, seed=s)),
        ("Uncertainty", lambda b, s: UncertaintyQueryPolicy(budget=b, seed=s)),
        ("Drift-Alarm", lambda b, s: DriftAlarmQueryPolicy(budget=b, seed=s)),
        ("LESS (Ambiguity)", lambda b, s: AmbiguityQueryPolicy(budget=b, tau=0.35, seed=s)),
    ]

    p3_streams = ["Agrawal", "SEA", "Hyperplane_Abrupt"]
    p3_rows = []
    for s_name in p3_streams:
        for seed in seeds:
            for b in budgets:
                for p_name, p_fn in policies:
                    stream = make_stream(s_name, seg_len=seg_len, reps=reps, seed=seed)
                    model = LESSSelector(query_policy=p_fn(b, seed), label_delay=0, retroactive_correction=True)
                    res = evaluate_model(model, stream, warm_window=warm_w, is_less=True)
                    p3_rows.append({"Stream": s_name, "Seed": seed, "Budget": b, "Policy": p_name, **res})

    p3_df = pd.DataFrame(p3_rows)
    p3_summary = p3_df.groupby(["Stream", "Budget", "Policy"], sort=False)[["Accuracy", "Kappa", "C_F1", "Recurrence_Gain", "Query_Rate"]].mean().reset_index()
    p3_df.to_csv(f"{output_dir}/tables/phase3_budget_raw.csv", index=False)
    p3_summary.to_csv(f"{output_dir}/tables/phase3_budget_summary.csv", index=False)

    print("\n--- Phase 3 Label-Efficiency (Mean Accuracy by Budget & Policy) ---")
    print(p3_summary.groupby(["Budget", "Policy"])["Accuracy"].mean().unstack().round(4).to_string())

    # Delayed-label & Retroactive Correction Ablation
    print("\n[Phase 3b] Running delayed-label & retroactive correction ablation ...")
    delays = [0, 50, 200]
    delay_rows = []
    for s_name in ["Agrawal", "Hyperplane_Abrupt"]:
        for seed in seeds:
            for d in delays:
                for retro in [False, True]:
                    stream = make_stream(s_name, seg_len=seg_len, reps=reps, seed=seed)
                    pol = RandomQueryPolicy(budget=0.10, seed=seed)
                    model = LESSSelector(query_policy=pol, label_delay=d, retroactive_correction=retro)
                    res = evaluate_model(model, stream, warm_window=warm_w, is_less=True)
                    delay_rows.append({
                        "Stream": s_name,
                        "Seed": seed,
                        "Delay": d,
                        "Retroactive": "With Retro" if retro else "No Retro",
                        **res,
                    })

    delay_df = pd.DataFrame(delay_rows)
    delay_summary = delay_df.groupby(["Stream", "Delay", "Retroactive"], sort=False)[["Accuracy", "Kappa", "C_F1"]].mean().reset_index()
    delay_summary.to_csv(f"{output_dir}/tables/phase3_delay_ablation.csv", index=False)
    print("\n--- Delayed-Label Ablation (Budget = 10%) ---")
    print(delay_summary.to_string(index=False))

    # ------------------------------------------------------------------
    # PHASE 4: Friedman & Nemenyi Statistical Tests + Figures
    # ------------------------------------------------------------------
    print("\n[Phase 4] Running Friedman & Nemenyi statistical tests ...")
    # Compare non-oracle models on full-label accuracy across (Stream x Seed) blocks
    non_oracle = p2_df[p2_df["Model"] != "Concept Oracle (UB)"].copy()
    non_oracle["Block"] = non_oracle["Stream"] + "_s" + non_oracle["Seed"].astype(str)
    piv_acc = non_oracle.pivot(index="Block", columns="Model", values="Accuracy")
    stat_acc = friedman_nemenyi_test(piv_acc)

    # Compare query policies at low budget (B <= 0.10)
    low_b = p3_df[p3_df["Budget"] <= 0.10].copy()
    low_b["Block"] = low_b["Stream"] + "_B" + low_b["Budget"].astype(str) + "_s" + low_b["Seed"].astype(str)
    piv_pol = low_b.pivot(index="Block", columns="Policy", values="Accuracy")
    stat_pol = friedman_nemenyi_test(piv_pol)

    stats_rows = [
        {
            "Comparison": "Phase 2 Baselines (Accuracy)",
            "Friedman_Stat": stat_acc["friedman_stat"],
            "p_value": stat_acc["p_value"],
            "Significant_0.05": stat_acc["significant"],
            "Nemenyi_CD": stat_acc["critical_difference"],
            "Avg_Ranks": str({k: round(v, 3) for k, v in stat_acc["avg_ranks"].items()}),
        },
        {
            "Comparison": "Phase 3 Low-Budget Query Policies (1-10% Acc)",
            "Friedman_Stat": stat_pol["friedman_stat"],
            "p_value": stat_pol["p_value"],
            "Significant_0.05": stat_pol["significant"],
            "Nemenyi_CD": stat_pol["critical_difference"],
            "Avg_Ranks": str({k: round(v, 3) for k, v in stat_pol["avg_ranks"].items()}),
        },
    ]
    stats_df = pd.DataFrame(stats_rows)
    stats_df.to_csv(f"{output_dir}/tables/phase4_statistical_tests.csv", index=False)
    print("\n--- Phase 4 Statistical Test Summary ---")
    print(stats_df[["Comparison", "Friedman_Stat", "p_value", "Significant_0.05", "Nemenyi_CD"]].to_string(index=False))
    print("Phase 2 Avg Ranks (lower=better):", {k: round(v, 3) for k, v in stat_acc["avg_ranks"].items()})
    print("Phase 3 Avg Ranks (lower=better):", {k: round(v, 3) for k, v in stat_pol["avg_ranks"].items()})

    # Plot 1: Label-Efficiency Curves (Accuracy vs Label Budget)
    fig, axes = plt.subplots(1, len(p3_streams), figsize=(5 * len(p3_streams), 4.2), sharey=True)
    markers = {"Random": "o", "Uncertainty": "s", "Drift-Alarm": "^", "LESS (Ambiguity)": "D"}
    for ax, s_name in zip(axes, p3_streams):
        sub = p3_summary[p3_summary["Stream"] == s_name]
        for p_name, _ in policies:
            p_sub = sub[sub["Policy"] == p_name].sort_values("Budget")
            ax.plot(p_sub["Budget"] * 100, p_sub["Accuracy"], marker=markers[p_name], lw=2, label=p_name)
        ax.set_xscale("log")
        ax.set_xticks([1, 5, 10, 100])
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_xlabel("Label Budget (%)")
        ax.set_title(s_name)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("Prequential Accuracy")
    axes[-1].legend(loc="lower right", fontsize=8)
    fig.suptitle("Phase 3: Label-Efficiency Curves Across Query Policies", fontsize=12)
    fig.tight_layout()
    fig.savefig(f"{output_dir}/figures/label_efficiency_curves.png", dpi=300)
    plt.close(fig)

    # Plot 2: Phase 2 Baselines Recurrence Gain Comparison
    fig, ax = plt.subplots(figsize=(10, 4.8))
    mean_gains = p2_df.groupby("Model", sort=False)["Recurrence_Gain"].mean()
    colors = ["#d95f02" if v < 0 else "#1b9e77" for v in mean_gains.values]
    bars = ax.bar(mean_gains.index, mean_gains.values, color=colors, edgecolor="black", alpha=0.85)
    ax.axhline(0.0, color="black", lw=1.0)
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + (0.003 if h >= 0 else -0.008), f"{h:+.3f}", ha="center", fontsize=9)
    ax.set_ylabel("Mean Recurrence Gain (G_bar)")
    ax.set_title("Phase 2: Mean Recurrence Gain Across All Benchmark Streams")
    plt.xticks(rotation=20, ha="right")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{output_dir}/figures/phase2_recurrence_gain_bars.png", dpi=300)
    plt.close(fig)

    # Plot 3: Delayed-Label Retroactive Correction Ablation
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, s_name in zip(axes, ["Agrawal", "Hyperplane_Abrupt"]):
        sub = delay_summary[delay_summary["Stream"] == s_name]
        for retro_lbl, ls in [("No Retro", "--"), ("With Retro", "-")]:
            r_sub = sub[sub["Retroactive"] == retro_lbl].sort_values("Delay")
            ax.plot(r_sub["Delay"], r_sub["C_F1"], marker="o", ls=ls, lw=2, label=retro_lbl)
        ax.set_xlabel("Label Delay (observations)")
        ax.set_title(f"{s_name} (Budget = 10%)")
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("Concept-Tracking F1 (C-F1)")
    axes[-1].legend(loc="best")
    fig.suptitle("Phase 3/4: Effect of Retroactive Posterior Correction Under Label Delay", fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{output_dir}/figures/delay_retroactive_ablation.png", dpi=300)
    plt.close(fig)

    print(f"\nAll Phase 2-4 tables and figures saved to ./{output_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Execute Phases 2, 3 & 4")
    parser.add_argument("--quick", action="store_true", help="Faster run with smaller segments and 2 seeds")
    parser.add_argument("--output_dir", type=str, default="output/phase2_4")
    args = parser.parse_args()
    run_all_phases(quick=args.quick, output_dir=args.output_dir)
