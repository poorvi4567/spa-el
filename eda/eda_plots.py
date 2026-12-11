"""
EDA plots for recurring concept drift on synthetic streams (STAGGER, SEA, Agrawal).

Setup (once):
    pip install river numpy pandas matplotlib

Run:
    python eda_plots.py            # full run (about 1-3 minutes)
    python eda_plots.py --quick    # smaller streams, much faster, for a test run
    python eda_plots.py --seed 7   # change the random seed

Output (folder ./eda_figures): each figure as PNG (300 dpi) and PDF (vector).
Print the PDFs. They are landscape, white background, and readable in black and white
because lines use different styles and bars use different hatches.

Figures:
    fig1_stream_structure   which concept is active over time, with occurrence numbers
    fig2_class_balance      positive-class rate per concept
    fig3_feature_dists      feature distributions per concept (is p(X) the same?)
    fig4_prequential_acc    rolling accuracy of a non-adaptive Hoeffding tree
    fig5_accuracy_by_occ    accuracy at the start / whole segment, by occurrence number
    fig6_cross_concept      frozen model trained on concept j, tested on concept i
    fig7_labels_needed      labels needed to identify the right stored model
"""
import argparse
import os
import random

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from river import tree
from river.datasets import synth as S

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true", help="smaller streams for a fast test run")
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()

SEED = args.seed
SEG_LEN = 1500 if args.quick else 5000     # observations per concept occurrence
REPS = 3                                    # each concept appears this many times
WIN = 300 if args.quick else 500           # rolling-accuracy window and "start of segment" size
TRAIN_N = 1500 if args.quick else 5000     # observations to train each frozen model
CROSS_N = 1000 if args.quick else 2000     # observations to test each frozen model
TEST_N = 300                                # consecutive labelled observations per identification test
N_TEST_SEG = 10 if args.quick else 30     # identification tests per concept
OUT = "eda_figures"
os.makedirs(OUT, exist_ok=True)

CONFIG = {
    "STAGGER": dict(ids=[0, 1, 2], make=lambda c, s: S.STAGGER(classification_function=c, seed=s)),
    "SEA":     dict(ids=[0, 1, 2, 3], make=lambda c, s: S.SEA(variant=c, seed=s)),
    "Agrawal": dict(ids=[0, 2, 4, 6], make=lambda c, s: S.Agrawal(classification_function=c, seed=s)),
}
COLORS = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a"]
LINES = ["-", "--", "-.", ":"]
HATCH = ["", "//", "xx", ".."]

plt.rcParams.update({
    "figure.figsize": (11, 7), "figure.facecolor": "white", "axes.facecolor": "white",
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "axes.grid": True, "grid.alpha": 0.3, "legend.fontsize": 9,
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"{OUT}/{name}.png", dpi=300)
    fig.savefig(f"{OUT}/{name}.pdf")
    plt.close(fig)
    print(f"saved {OUT}/{name}.png and .pdf")


# ----------------------------------------------------------------------------
# Build streams: every concept repeated REPS times in a shuffled order
# ----------------------------------------------------------------------------
def build_stream(name):
    cfg = CONFIG[name]
    rng = random.Random(SEED)
    order = []
    for _ in range(REPS):
        perm = list(cfg["ids"])
        rng.shuffle(perm)
        order += perm
    rows, ys, conc, seg = [], [], [], []
    for s, c in enumerate(order):
        gen = cfg["make"](c, SEED + s)
        for _, (x, y) in zip(range(SEG_LEN), gen):
            rows.append(x)
            ys.append(int(y))
            conc.append(c)
            seg.append(s)
    X = pd.DataFrame(rows)
    return dict(X=X, y=np.array(ys), c=np.array(conc), seg=np.array(seg), order=order, ids=cfg["ids"])


def prequential(stream):
    """Test-then-train with ONE Hoeffding tree that never handles drift explicitly."""
    model = tree.HoeffdingTreeClassifier()
    correct = np.zeros(len(stream["y"]), dtype=int)
    for i, (x, y) in enumerate(zip(stream["X"].to_dict("records"), stream["y"])):
        correct[i] = int(model.predict_one(x) == y)
        model.learn_one(x, int(y))
    return correct


print("Building streams and running prequential evaluation ...")
streams = {n: build_stream(n) for n in CONFIG}
for n, st in streams.items():
    st["correct"] = prequential(st)
    print(f"  {n}: {len(st['y'])} observations, {len(st['order'])} segments")

# ----------------------------------------------------------------------------
# Fig 1: stream structure
# ----------------------------------------------------------------------------
fig, axes = plt.subplots(len(streams), 1, figsize=(11, 7))
for ax, (n, st) in zip(axes, streams.items()):
    order = st["order"]
    starts = np.arange(len(order)) * SEG_LEN
    ax.step(np.r_[starts, len(order) * SEG_LEN], order + [order[-1]], where="post", color="black")
    for k, (s0, c) in enumerate(zip(starts, order)):
        occ = order[: k + 1].count(c)
        ax.text(s0 + SEG_LEN / 2, c + 0.2, f"#{occ}", ha="center", fontsize=8)
    ax.set_yticks(st["ids"])
    ax.set_ylim(min(st["ids"]) - 0.6, max(st["ids"]) + 0.8)
    ax.set_ylabel("concept id")
    ax.set_title(f"{n}: {len(st['ids'])} concepts x {REPS} occurrences (label #k = k-th appearance)")
axes[-1].set_xlabel("observation index")
save(fig, "fig1_stream_structure")

# ----------------------------------------------------------------------------
# Fig 2: class balance per concept
# ----------------------------------------------------------------------------
fig, axes = plt.subplots(1, len(streams), figsize=(11, 4.5), sharey=True)
for ax, (n, st) in zip(axes, streams.items()):
    rates = [st["y"][st["c"] == c].mean() for c in st["ids"]]
    bars = ax.bar([str(c) for c in st["ids"]], rates, color="lightgray", edgecolor="black")
    for b, h, r in zip(bars, HATCH * 2, rates):
        b.set_hatch(h)
        ax.text(b.get_x() + b.get_width() / 2, r + 0.015, f"{r:.2f}", ha="center", fontsize=9)
    ax.axhline(0.5, color="black", lw=0.8, ls="--")
    ax.set_ylim(0, 1)
    ax.set_title(n)
    ax.set_xlabel("concept id")
axes[0].set_ylabel("positive-class rate")
fig.suptitle("Class balance per concept (dashed line = 0.5)")
save(fig, "fig2_class_balance")

# ----------------------------------------------------------------------------
# Fig 3: feature distributions per concept (is p(X) the same across concepts?)
# ----------------------------------------------------------------------------
PICK = {"STAGGER": None, "SEA": None, "Agrawal": ["salary", "age", "loan"]}
fig, axes = plt.subplots(len(streams), 3, figsize=(11, 8))
for r, (n, st) in enumerate(streams.items()):
    feats = PICK[n] or list(st["X"].columns[:3])
    for col, f in enumerate(feats[:3]):
        ax = axes[r, col]
        vals = st["X"][f].to_numpy(dtype=float)
        discrete = len(np.unique(vals)) <= 10
        bins = np.arange(vals.min() - 0.5, vals.max() + 1.5, 1) if discrete else 25
        for k, c in enumerate(st["ids"]):
            v = vals[st["c"] == c]
            ax.hist(v, bins=bins, weights=np.ones(len(v)) / len(v), histtype="step",
                    color=COLORS[k], ls=LINES[k], lw=1.6, label=f"concept {c}")
        if vals.max() > 10000:
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
        ax.set_title(f"{n}: {f if isinstance(f, str) else 'feature ' + str(f)}")
        if col == 0:
            ax.set_ylabel("fraction of observations")
    axes[r, 0].legend(loc="best")
fig.suptitle("Feature distributions by concept (overlapping curves = p(X) does not change)")
save(fig, "fig3_feature_dists")

# ----------------------------------------------------------------------------
# Fig 4: rolling prequential accuracy of a non-adaptive tree
# ----------------------------------------------------------------------------
fig, axes = plt.subplots(len(streams), 1, figsize=(11, 8))
for ax, (n, st) in zip(axes, streams.items()):
    roll = np.convolve(st["correct"], np.ones(WIN) / WIN, mode="valid")
    ax.plot(np.arange(WIN - 1, len(st["correct"])), roll, color="black", lw=1.2)
    for k, s0 in enumerate(np.arange(len(st["order"])) * SEG_LEN):
        if k > 0:
            ax.axvline(s0, color="gray", ls=":", lw=0.8)
        ax.text(s0 + SEG_LEN / 2, 1.02, f"c{st['order'][k]}", ha="center", fontsize=8)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("accuracy")
    ax.set_title(f"{n}: single Hoeffding tree, rolling accuracy (window {WIN}); dotted lines = drift points")
axes[-1].set_xlabel("observation index")
save(fig, "fig4_prequential_acc")

# ----------------------------------------------------------------------------
# Fig 5: accuracy by occurrence number
# ----------------------------------------------------------------------------
fig, axes = plt.subplots(1, len(streams), figsize=(11, 4.5), sharey=True)
w = 0.38
print("\nAccuracy by occurrence (non-adaptive tree):")
for ax, (n, st) in zip(axes, streams.items()):
    first, whole = {k: [] for k in range(1, REPS + 1)}, {k: [] for k in range(1, REPS + 1)}
    for k, c in enumerate(st["order"]):
        occ = st["order"][: k + 1].count(c)
        seg_c = st["correct"][st["seg"] == k]
        first[occ].append(seg_c[:WIN].mean())
        whole[occ].append(seg_c.mean())
    occs = np.arange(1, REPS + 1)
    f = [np.mean(first[o]) for o in occs]
    a = [np.mean(whole[o]) for o in occs]
    ax.bar(occs - w / 2, f, w, color="lightgray", edgecolor="black", hatch="//", label=f"first {WIN} obs")
    ax.bar(occs + w / 2, a, w, color="white", edgecolor="black", label="whole segment")
    for o, v1, v2 in zip(occs, f, a):
        ax.text(o - w / 2, v1 + 0.01, f"{v1:.2f}", ha="center", fontsize=8)
        ax.text(o + w / 2, v2 + 0.01, f"{v2:.2f}", ha="center", fontsize=8)
    ax.set_xticks(occs)
    ax.set_xlabel("occurrence number of a concept")
    ax.set_title(n)
    ax.set_ylim(0, 1.1)
    print(f"  {n}: first-{WIN} {np.round(f, 3)}  whole {np.round(a, 3)}")
axes[0].set_ylabel("mean accuracy")
axes[0].legend(loc="lower left")
fig.suptitle("Does recurrence help a model with no memory of past concepts?")
save(fig, "fig5_accuracy_by_occ")

# ----------------------------------------------------------------------------
# Fig 6 and 7: frozen per-concept models -> cross-concept accuracy + labels needed
# ----------------------------------------------------------------------------
print("\nTraining one frozen model per concept and running identification tests ...")
cross, needed = {}, {}
for n, cfg in CONFIG.items():
    ids = cfg["ids"]
    models = []
    for c in ids:
        m = tree.HoeffdingTreeClassifier()
        for _, (x, y) in zip(range(TRAIN_N), cfg["make"](c, 1000 + c)):
            m.learn_one(x, int(y))
        models.append(m)
    mat = np.zeros((len(ids), len(ids)))   # rows: true concept, columns: model
    for i, c in enumerate(ids):
        data = [(x, int(y)) for _, (x, y) in zip(range(CROSS_N), cfg["make"](c, 9000 + c))]
        for j, m in enumerate(models):
            mat[i, j] = np.mean([m.predict_one(x) == y for x, y in data])
    cross[n] = mat

    res = []
    for i, c in enumerate(ids):
        for s in range(N_TEST_SEG):
            data = [(x, int(y)) for _, (x, y) in zip(range(TEST_N), cfg["make"](c, 5000 + 100 * c + s))]
            corr = np.array([[m.predict_one(x) == y for m in models] for x, y in data], dtype=int)
            cum = corr.cumsum(axis=0)
            winners = cum == cum.max(axis=1, keepdims=True)
            ok = winners[:, i] & (winners.sum(axis=1) == 1)   # true model is the unique best
            bad = np.where(~ok)[0]
            res.append(1 if len(bad) == 0 else bad[-1] + 2)   # TEST_N + 1 = not resolved
    needed[n] = np.array(res)

fig, axes = plt.subplots(1, len(streams), figsize=(11, 4.2))
for ax, (n, mat) in zip(axes, cross.items()):
    im = ax.imshow(mat, vmin=0, vmax=1, cmap="Greys")
    ids = CONFIG[n]["ids"]
    ax.set_xticks(range(len(ids)), [str(c) for c in ids])
    ax.set_yticks(range(len(ids)), [str(c) for c in ids])
    for i in range(len(ids)):
        for j in range(len(ids)):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center",
                    color="white" if mat[i, j] > 0.55 else "black", fontsize=9)
    ax.set_xlabel("model trained on concept")
    ax.set_title(n)
    ax.grid(False)
axes[0].set_ylabel("tested on concept")
fig.suptitle("Frozen model accuracy: strong diagonal = concepts are easy to tell apart")
save(fig, "fig6_cross_concept")

fig, ax = plt.subplots(figsize=(8.5, 5.5))
print("\nLabels needed to identify the right stored model:")
for k, (n, arr) in enumerate(needed.items()):
    xs = np.sort(arr)
    ys = np.arange(1, len(xs) + 1) / len(xs)
    ax.step(xs, ys, where="post", color=COLORS[k], ls=LINES[k], lw=2,
            label=f"{n} (median {np.median(arr):.0f})")
    unresolved = (arr > TEST_N).mean() * 100
    print(f"  {n}: median {np.median(arr):.0f}, p90 {np.percentile(arr, 90):.0f}, "
          f"mean {arr.mean():.1f}, unresolved {unresolved:.1f}%")
ax.set_xscale("log")
ax.set_xlabel(f"consecutive labels needed (log scale; {TEST_N + 1} = not resolved)")
ax.set_ylabel("fraction of test segments")
ax.set_title("How many labels does it take to pick the right stored model?")
ax.legend(loc="lower right")
save(fig, "fig7_labels_needed")

print(f"\nDone. Figures are in ./{OUT}/")