"""
Visualization utilities for Phase 1 stream generation and recurrence metrics.
Generates publication-quality charts.
"""
from typing import Dict, List, Optional
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ..metrics.evaluator import EvaluationReport


def plot_prequential_accuracy(
    report: EvaluationReport,
    window_size: int = 300,
    save_path: Optional[str] = None
):
    """
    Plots prequential rolling accuracy over time, with vertical markers
    at concept transition boundaries and labeled occurrences.
    """
    fig, ax = plt.subplots(figsize=(10, 4.5))
    kernel = np.ones(window_size) / window_size
    rolling_acc = np.convolve(report.correct_predictions, kernel, mode="valid")
    x_axis = np.arange(window_size - 1, len(report.correct_predictions))

    ax.plot(x_axis, rolling_acc, color="#1f77b4", lw=1.5, label="Rolling Accuracy")

    # Mark segment boundaries
    curr_seg = report.segment_ids[0]
    seg_starts = [0]
    seg_cids = [report.concept_ids[0]]
    seg_occs = [report.occurrences[0]]

    for i in range(1, len(report.segment_ids)):
        if report.segment_ids[i] != curr_seg:
            curr_seg = report.segment_ids[i]
            seg_starts.append(i)
            seg_cids.append(report.concept_ids[i])
            seg_occs.append(report.occurrences[i])

    for i, (s_idx, cid, occ) in enumerate(zip(seg_starts, seg_cids, seg_occs)):
        if i > 0:
            ax.axvline(s_idx, color="red", linestyle=":", alpha=0.7, lw=1.0)
        ax.text(s_idx + 50, 0.05, f"C{cid} (#{occ})", fontsize=8, color="#333333", rotation=90)

    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("Observation Index")
    ax.set_ylabel(f"Rolling Accuracy (w={window_size})")
    ax.set_title(f"{report.model_name} on {report.stream_name} (Acc: {report.overall_accuracy*100:.1f}%, Kappa: {report.cohens_kappa:.3f})")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")

    fig.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=300)
        plt.close(fig)
    return fig


def plot_warm_start_comparison(
    reports: List[EvaluationReport],
    save_path: Optional[str] = None
):
    """
    Compares warm-start accuracy W(c, k) across occurrences for multiple models
    to visualize Recurrence Gain G(c).
    """
    fig, axes = plt.subplots(1, len(reports), figsize=(6 * len(reports), 4.5), sharey=True)
    if len(reports) == 1:
        axes = [axes]

    for ax, report in zip(axes, reports):
        cids = sorted(report.warm_start_acc.keys())
        all_occs = sorted(list({occ for cid in cids for occ in report.warm_start_acc[cid].keys()}))

        width = 0.8 / len(all_occs)
        x_indices = np.arange(len(cids))

        for j, occ in enumerate(all_occs):
            accs = [report.warm_start_acc[c].get(occ, 0.0) for c in cids]
            ax.bar(x_indices + (j - len(all_occs)/2 + 0.5) * width, accs, width=width,
                   label=f"Occ #{occ}", alpha=0.85, edgecolor="black")

        ax.set_xticks(x_indices)
        ax.set_xticklabels([f"Concept {c}" for c in cids])
        ax.set_ylim(0, 1.05)
        ax.set_title(f"{report.model_name}\nMean Gain G: {report.mean_recurrence_gain:+.3f}")
        ax.set_xlabel("Concept")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower left", fontsize=8)

    axes[0].set_ylabel("Warm-Start Accuracy W(c, k)")
    fig.suptitle("Warm-Start Accuracy Across Occurrences (Higher later occ = Recurrence Gain)", fontsize=11)
    fig.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=300)
        plt.close(fig)
    return fig
