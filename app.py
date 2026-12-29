"""
Interactive Web Application for Online Learning under Recurring Concept Drift.
Provides:
1. Live Streaming & Drift Recognition Lab (/api/init, /api/step, /api/force_drift)
2. Saved Benchmark Results Explorer (/api/results)
Serves static UI from ./web/index.html using Python stdlib http.server.
"""
import argparse
import json
import os
import threading
from collections import deque
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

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
from src.models import (
    AdaptiveADWINHT,
    SELeCTSelector,
    RCDSelector,
    LESSSelector,
    AmbiguityQueryPolicy,
    RandomQueryPolicy,
    UncertaintyQueryPolicy,
    DriftAlarmQueryPolicy,
)


class LiveSession:
    """Holds one interactive streaming simulation session."""

    def __init__(self):
        self.lock = threading.Lock()
        self.stream_iter = None
        self.stream_obj = None
        self.model = None
        self.ref_ht = None  # Non-adaptive reference HT for live comparison
        self.config = {}
        self.step_idx = 0
        self.correct_win = deque(maxlen=100)
        self.ref_correct_win = deque(maxlen=100)
        self.total_correct = 0
        self.ref_total_correct = 0
        self.finished = False
        self.noise_burst_remaining = 0

    def reset(self, cfg: dict):
        with self.lock:
            self.config = cfg
            stream_name = cfg.get("stream", "Hyperplane")
            trans_type = cfg.get("transition", "Abrupt")
            seg_len = int(cfg.get("seg_len", 500))
            seed = int(cfg.get("seed", 42))
            model_name = cfg.get("model", "LESS")
            budget = float(cfg.get("budget", 0.10))
            delay = int(cfg.get("delay", 0))
            policy_name = cfg.get("policy", "Ambiguity")

            trans = (
                GradualSigmoidTransition(transition_length=min(150, seg_len // 3))
                if trans_type == "Gradual"
                else AbruptTransition()
            )

            if stream_name == "Hyperplane":
                self.stream_obj = make_hyperplane_stream(
                    angles_deg=[0.0, 45.0, 90.0, 135.0],
                    segment_length=seg_len,
                    repetitions=3,
                    transition=trans,
                    seed=seed,
                )
            elif stream_name == "Agrawal":
                self.stream_obj = make_agrawal_stream(
                    segment_length=seg_len, repetitions=3, transition=trans, seed=seed
                )
            elif stream_name == "SEA":
                self.stream_obj = make_sea_stream(
                    segment_length=seg_len, repetitions=3, transition=trans, seed=seed
                )
            else:
                self.stream_obj = make_stagger_stream(
                    segment_length=seg_len, repetitions=3, transition=trans, seed=seed
                )

            self.stream_iter = iter(self.stream_obj)

            if model_name == "LESS":
                if policy_name == "Random":
                    pol = RandomQueryPolicy(budget=budget, seed=seed)
                elif policy_name == "Uncertainty":
                    pol = UncertaintyQueryPolicy(budget=budget, seed=seed)
                elif policy_name == "Drift-Alarm":
                    pol = DriftAlarmQueryPolicy(budget=budget, seed=seed)
                else:
                    pol = AmbiguityQueryPolicy(budget=budget, tau=0.35, seed=seed)
                self.model = LESSSelector(query_policy=pol, label_delay=delay, retroactive_correction=True)
            elif model_name == "SELeCT":
                self.model = SELeCTSelector()
            elif model_name == "RCD":
                self.model = RCDSelector()
            elif model_name == "ADWIN-HT":
                self.model = AdaptiveADWINHT()
            else:
                self.model = tree.HoeffdingTreeClassifier()

            self.ref_ht = tree.HoeffdingTreeClassifier()
            self.step_idx = 0
            self.correct_win.clear()
            self.ref_correct_win.clear()
            self.total_correct = 0
            self.ref_total_correct = 0
            self.finished = False
            self.noise_burst_remaining = 0

            return {
                "status": "initialized",
                "total_observations": self.stream_obj.total_observations,
                "config": self.config,
            }

    def inject_noise(self, steps: int = 100):
        with self.lock:
            self.noise_burst_remaining = steps
            return {"status": "noise_injected", "steps": steps}

    def step(self, n: int = 1):
        with self.lock:
            if self.stream_iter is None:
                self.reset({})

            events = []
            for _ in range(n):
                try:
                    item = next(self.stream_iter)
                except StopIteration:
                    self.finished = True
                    break

                self.step_idx += 1
                x_in = dict(item.x)
                y_true = int(item.y)

                if self.noise_burst_remaining > 0:
                    self.noise_burst_remaining -= 1
                    if np.random.rand() < 0.35:
                        y_true = 1 - y_true

                # Reference non-adaptive HT
                ref_pred = self.ref_ht.predict_one(x_in)
                ref_pred = 0 if ref_pred is None else int(ref_pred)
                self.ref_ht.learn_one(x_in, y_true)
                ref_ok = int(ref_pred == y_true)
                self.ref_correct_win.append(ref_ok)
                self.ref_total_correct += ref_ok

                # Active model
                queried = True
                if isinstance(self.model, LESSSelector):
                    y_pred, queried = self.model.step_stream(x_in, y_true)
                else:
                    y_pred = self.model.predict_one(x_in)
                    y_pred = 0 if y_pred is None else int(y_pred)
                    self.model.learn_one(x_in, y_true)

                ok = int(y_pred == y_true)
                self.correct_win.append(ok)
                self.total_correct += ok

                active_sid = getattr(self.model, "active_state_id", 0)
                posteriors = getattr(self.model, "posteriors", {0: 1.0})
                sorted_p = sorted(posteriors.values(), reverse=True)
                gap = (sorted_p[0] - sorted_p[1]) if len(sorted_p) >= 2 else 1.0
                q_rate = getattr(self.model, "query_rate", 1.0)
                q_used = getattr(self.model, "queries_used", self.step_idx)
                pending = len(getattr(self.model, "_pending_labels", []))
                num_states = len(getattr(self.model, "states", {0: None}))

                events.append({
                    "idx": self.step_idx,
                    "x": {str(k): round(float(v), 3) if isinstance(v, float) else v for k, v in x_in.items()},
                    "y_true": y_true,
                    "y_pred": y_pred,
                    "correct": ok,
                    "rolling_acc": round(float(np.mean(self.correct_win)), 4),
                    "ref_rolling_acc": round(float(np.mean(self.ref_correct_win)), 4),
                    "overall_acc": round(self.total_correct / self.step_idx, 4),
                    "ref_overall_acc": round(self.ref_total_correct / self.step_idx, 4),
                    "concept_id": int(item.concept_id),
                    "concept_name": item.concept_name,
                    "occurrence": int(item.occurrence),
                    "is_transition": bool(item.is_transition),
                    "active_state_id": int(active_sid),
                    "num_states": int(num_states),
                    "posteriors": {str(k): round(float(v), 4) for k, v in posteriors.items()},
                    "posterior_gap": round(float(gap), 4),
                    "queried": bool(queried),
                    "query_rate": round(float(q_rate), 4),
                    "queries_used": int(q_used),
                    "pending_labels": int(pending),
                    "noise_active": self.noise_burst_remaining > 0,
                })

            return {
                "finished": self.finished,
                "events": events,
            }


SESSION = LiveSession()


def load_saved_results():
    """Loads saved Phase 1 and Phase 2-4 CSV tables if available."""
    out = {}
    files = {
        "phase1_summary": "output/phase1/tables/phase1_metrics_comparison.csv",
        "phase2_summary": "output/phase2_4/tables/phase2_baselines_summary.csv",
        "phase3_budget": "output/phase2_4/tables/phase3_budget_summary.csv",
        "phase3_delay": "output/phase2_4/tables/phase3_delay_ablation.csv",
        "phase4_stats": "output/phase2_4/tables/phase4_statistical_tests.csv",
    }
    for key, path in files.items():
        if os.path.exists(path):
            df = pd.read_csv(path)
            out[key] = df.round(4).to_dict(orient="records")
        else:
            out[key] = []
    return out


FIGURE_DIRS = {
    "eda": "eda/eda_figures",
    "phase1": "output/phase1/figures",
    "phase2_4": "output/phase2_4/figures",
}

FIGURE_CAPTIONS = {
    "fig1_stream_structure.png": "Active concept IDs and occurrence numbers across the stream.",
    "fig2_class_balance.png": "Positive-class rate per concept (shows Agrawal concept imbalance).",
    "fig3_feature_dists.png": "Feature distributions per concept (overlapping curves = pure real drift).",
    "fig4_prequential_acc.png": "Rolling prequential accuracy of a single non-adaptive Hoeffding tree.",
    "fig5_accuracy_by_occ.png": "First-500 vs whole-segment accuracy by occurrence number.",
    "fig6_cross_concept.png": "Cross-concept accuracy matrix of frozen per-concept models.",
    "fig7_labels_needed.png": "Consecutive labels needed to identify the right stored model.",
    "phase2_recurrence_gain_bars.png": "Mean Recurrence Gain (G_bar) across Phase 2 baselines.",
    "label_efficiency_curves.png": "Phase 3 accuracy vs label budget (1% to 100%) across query policies.",
    "delay_retroactive_ablation.png": "Phase 3/4 C-F1 under label delay with vs without retroactive correction.",
}


def load_figures():
    """Lists available PNG figures grouped by stage."""
    items = []
    for group, folder in FIGURE_DIRS.items():
        if not os.path.isdir(folder):
            continue
        for fname in sorted(os.listdir(folder)):
            if fname.lower().endswith(".png"):
                items.append({
                    "group": group,
                    "filename": fname,
                    "url": f"/figures/{group}/{fname}",
                    "caption": FIGURE_CAPTIONS.get(fname, fname.replace("_", " ").replace(".png", "")),
                })
    return {"figures": items}


class AppHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory="web", **kwargs)

    def log_message(self, format, *args):
        # Keep terminal clean
        pass

    def _send_json(self, data: dict, status: int = 200):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/results":
            self._send_json(load_saved_results())
            return
        if parsed.path == "/api/figures":
            self._send_json(load_figures())
            return
        if parsed.path.startswith("/figures/"):
            parts = parsed.path.strip("/").split("/")
            if len(parts) == 3 and parts[1] in FIGURE_DIRS:
                group, fname = parts[1], os.path.basename(parts[2])
                fpath = os.path.join(FIGURE_DIRS[group], fname)
                if os.path.isfile(fpath):
                    with open(fpath, "rb") as f:
                        data = f.read()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
            self._send_json({"error": "Figure not found"}, status=404)
            return
        if parsed.path == "/":
            self.path = "/index.html"
        return super().do_GET()

    def do_POST(self):
        parsed = urlparse(self.path)
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
        payload = json.loads(raw) if raw else {}

        if parsed.path == "/api/init":
            res = SESSION.reset(payload)
            self._send_json(res)
        elif parsed.path == "/api/step":
            n = int(payload.get("n", 1))
            res = SESSION.step(n=n)
            self._send_json(res)
        elif parsed.path == "/api/inject_noise":
            steps = int(payload.get("steps", 100))
            res = SESSION.inject_noise(steps=steps)
            self._send_json(res)
        else:
            self._send_json({"error": "Not found"}, status=404)


def main():
    parser = argparse.ArgumentParser(description="Run Interactive Drift & LESS Web Lab")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    os.makedirs("web", exist_ok=True)
    SESSION.reset({})
    server = ThreadingHTTPServer(("127.0.0.1", args.port), AppHandler)
    print(f"Interactive Drift & LESS Web Lab running at http://127.0.0.1:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()
