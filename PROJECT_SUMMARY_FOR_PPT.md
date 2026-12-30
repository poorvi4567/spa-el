# Online Learning Under Recurring Concept Drift
## Complete Project Summary & PPT Preparation Guide

**Author:** Poorvi, RV College of Engineering, Bengaluru (7th Sem / SPA EL)  
**Title:** *A Recurrence Benchmark and Label-Efficient Model Selection (`RC-Gen` & `LESS`)*

---

## 1. Elevator Pitch
Most streaming ML models suffer from **catastrophic forgetting**: when a past data pattern (concept) returns, they must relearn it from scratch. Existing recurring-drift methods (e.g., SELeCT) assume true labels arrive immediately at every step and rely on baseline-dependent metrics. This project delivers:
1. **`RC-Gen`:** A configurable recurring concept drift benchmark generator with ground-truth concept tags.
2. **Baseline-Free Recurrence Metrics:** Warm-Start Accuracy $W(c,k)$, Recovery Time $R(c,k)$, and Recurrence Gain $G(c)$.
3. **`LESS` (Label-Efficient State Selection):** A Bayesian state-repository selector that queries scarce labels only when the top-2 posterior gap is ambiguous, with retroactive correction for delayed feedback.
4. **Interactive Web Lab:** A live streaming simulator, EDA/Figures gallery, and benchmark results explorer.

---

## 2. Problem Statement & Research Gaps

| Gap | Description | Our Response |
| :--- | :--- | :--- |
| **G1** | Baseline-dependent evaluation hides whether models truly reuse past knowledge. | Baseline-free metrics ($W$, $R$, $G$) + Kappa and C-F1. |
| **G2** | Weak benchmarks (small streams, fixed loops, unclear recurrence). | `RC-Gen` with configurable transitions, schedulers, similarity, and noise. |
| **G3** | Immediate-label assumption in continuous selection (e.g., SELeCT). | Budgeted querying (1%–100%) + delayed-label retroactive correction. |
| **G4** | Stream active learning spends labels on training, not state selection. | `LESS` spends labels strictly on top-2 posterior ambiguity. |

---

## 3. Tech Stack & Dependencies

| Layer | Tools / Libraries | Role |
| :--- | :--- | :--- |
| **Language** | Python 3.14 (`venv`) | Core implementation, testing, and web server |
| **Stream ML** | `river` (0.26.1) | `HoeffdingTreeClassifier`, `ADWIN`, `STAGGER`, `SEA`, `Agrawal` |
| **Data & Stats** | `numpy`, `pandas`, `scipy` (1.18.1) | Numerical computing, CSV logging, Friedman & Nemenyi tests |
| **Visualization** | `matplotlib` | Publication-grade PNG/PDF figures (EDA, Phase 1, Phase 2–4) |
| **Web Lab** | Python stdlib `http.server` + HTML/CSS/Canvas JS | Zero-dependency interactive streaming simulator & gallery |
| **Testing** | Python `unittest` | 14 unit tests covering generator, metrics, models, LESS, and stats |

---

## 4. System Architecture & 4 Phases Completed

```text
RC-Gen Stream (x, y + hidden concept_id, occurrence, is_transition)
        │
        ▼
Prequential Evaluator (Test-Then-Train)
        │
        ├── Phase 1: Lower Bound (Non-Adaptive HT) & Upper Bound (Concept Oracle)
        ├── Phase 2: Baselines — ADWIN-HT, RCD, CPF, FiCSUM, SELeCT
        └── Phase 3: LESS — Ambiguity Query Policy + Delayed Label Queue + Retroactive Update
        │
        ▼
Phase 4: Metrics (Acc, Kappa, C-F1, W, R, G) + Friedman/Nemenyi Tests + Figures
        │
        ▼
Interactive Web Lab (app.py + web/index.html)
```

### Phase-by-Phase File Map
* **Phase 1 — Foundation & Benchmark**
  * `src/rcgen/`: `base.py`, `concepts.py`, `schedulers.py`, `transitions.py`, `generator.py`, `benchmarks.py`
  * `src/metrics/`: `recurrence.py`, `stream_metrics.py`, `evaluator.py`
  * `run_phase1.py` → outputs to `output/phase1/{tables,figures}/`
* **Phase 2 — State Repository & Baselines**
  * `src/models/state.py`: `ConceptState` $S_i = (m_i, \zeta_i)$ (Hoeffding Tree + rolling accuracy + Welford feature means)
  * `src/models/baselines.py`: `AdaptiveADWINHT`, `RCDSelector`, `CPFSelector`, `FiCSUMSelector`, `SELeCTSelector`
* **Phase 3 — LESS & Active Query Policies**
  * `src/models/query_policies.py`: `RandomQueryPolicy`, `UncertaintyQueryPolicy`, `DriftAlarmQueryPolicy`, `AmbiguityQueryPolicy`
  * `src/models/less.py`: `LESSSelector` (budget enforcement + delayed label queue + retroactive posterior correction)
* **Phase 4 — Statistical Testing & Experiments**
  * `src/metrics/stats.py`: `friedman_nemenyi_test` ($\alpha = 0.05$)
  * `run_project.py` → outputs to `output/phase2_4/{tables,figures}/`
* **Testing & Verification**
  * `tests/test_rcgen.py`, `tests/test_metrics.py`, `tests/test_models_and_less.py` (**14/14 passing**)
* **Interactive Web Lab**
  * `app.py` (REST API + static file server) & `web/index.html` (3-tab UI)

---

## 5. Key Formulas (Good for Slides)

1. **Warm-Start Accuracy:**
   $$W(c, k) = \text{mean accuracy on first } N_{\text{warm}} \text{ observations of occurrence } k \text{ of concept } c$$
2. **Recurrence Gain:**
   $$G(c) = \left(\frac{1}{K_c - 1}\sum_{k=2}^{K_c} W(c, k)\right) - W(c, 1)$$
   *($G > 0$: exploits recurrence; $G < 0$: catastrophic forgetting.)*
3. **Gradual Sigmoid Transition:**
   $$P(\text{Concept B}) = \frac{1}{1 + \exp\left(-s \cdot \frac{t - t_{\text{mid}}}{W}\right)}$$
4. **Hoeffding Bound (Split & State Selection):**
   $$\epsilon = \sqrt{\frac{R^2 \ln(1/\delta)}{2n}}$$
5. **LESS Ambiguity Query Trigger:**
   $$\Delta = P_{(1)} - P_{(2)} < \tau \quad \text{and budget remains}$$

---

## 6. Key Experimental Results

### Phase 1 — Floor vs. Ceiling (`run_phase1.py`, `seg_len=3000`, 3 reps)
| Stream | Non-Adaptive HT Acc | HT $\bar{G}$ | Concept Oracle Acc | Oracle $\bar{G}$ |
| :--- | :---: | :---: | :---: | :---: |
| **Agrawal** | 67.18% | +0.0750 | **86.48%** | **+0.0963** |
| **SEA** | 92.57% | -0.0056 | **95.44%** | **+0.0359** |
| **STAGGER** | 71.53% | -0.0696 | **96.28%** | **+0.1238** |
| **Hyperplane (Abrupt)** | 75.49% | +0.0875 | **98.89%** | **+0.0259** |
| **Hyperplane (Gradual)** | 74.97% | -0.0271 | **98.75%** | **+0.0237** |

### Phase 2 — Full-Label Baselines (`run_project.py --quick`, `seg_len=800`, seeds `[42, 43]`)
| Stream | Non-Adaptive HT (LB) | ADWIN-HT | FiCSUM | CPF | RCD | SELeCT | Oracle (UB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Agrawal** | 0.6205 | 0.7245 | 0.7385 | 0.7335 | 0.7451 | **0.7542** | 0.8094 |
| **Hyperplane_Abrupt** | 0.7058 | **0.9504** | 0.8982 | 0.9285 | 0.9314 | 0.9068 | 0.9793 |
| **Hyperplane_Gradual** | 0.7126 | **0.9379** | 0.9102 | 0.9234 | 0.9323 | 0.9078 | 0.9803 |
| **SEA** | 0.9144 | 0.9254 | 0.9307 | 0.9292 | 0.9292 | **0.9319** | 0.9491 |
| **STAGGER** | 0.6144 | 0.8321 | 0.8771 | **0.9049** | 0.9006 | 0.9010 | 0.9258 |

* **Friedman Test (Phase 2):** $\chi^2_F = 26.44$, **$p = 0.000073$ (significant)**, Nemenyi CD $= 2.384$.  
  Average ranks (lower = better): `RCD` (2.2), `SELeCT` (2.5), `CPF` (3.1), `ADWIN-HT` (3.4), `FiCSUM` (3.8), `Non-Adaptive HT (LB)` (6.0).

### Phase 3 — Label-Budget & Delay Ablation (`run_project.py --quick`)
* **Mean Accuracy Across `Agrawal`, `SEA`, `Hyperplane_Abrupt`:**
  * `1%`: Random `0.6552`, **LESS `0.6524`**, Drift-Alarm `0.6394`, Uncertainty `0.6234`
  * `5%`: Random `0.7147`, **LESS `0.7118`**, Drift-Alarm `0.7073`, Uncertainty `0.6965`
  * `10%`: Uncertainty `0.7316`, **LESS `0.7314`**, Random `0.7217`, Drift-Alarm `0.7081`
  * `100%`: All policies `0.8806`
* **Best low-budget average rank (1%–10%):** **`LESS (Ambiguity)` = 2.222** (ahead of Uncertainty `2.333`, Random `2.667`, Drift-Alarm `2.778`).
* **Delayed labels (`Hyperplane_Abrupt`, 200-step delay, 10% budget):** Retroactive correction improved accuracy (`0.6549` vs. `0.6447`) and Kappa (`0.3076` vs. `0.2752`).
* **Takeaway / Limitation:** Low-budget Friedman test in the quick 800-step run was not yet significant ($p = 0.519$); longer segments and more seeds (via `run_project.py`) are recommended for the final paper run.

---

## 7. Interactive Web Lab Features (`app.py` + `web/index.html`)
Start with `./venv/bin/python app.py --port 8765` → open **`http://127.0.0.1:8765`**.

1. **Live Stream Lab:** Configure stream, transition, model, query policy, label budget, delay, and segment length; use `Play/Pause`, `Step +1`, `Step +25`, and **Inject 100-Step Noise Burst**. Shows live rolling accuracy vs. Non-Adaptive HT, drift lines, label-query ticks, True Concept vs. Selected State strips, live Bayesian posterior bars, and raw `StreamItem` JSON packets.
2. **EDA & Figures:** Browse all **19 saved PNG figures** (7 EDA, 9 Phase 1, 3 Phase 2–4) with stage filters and click-to-zoom lightbox.
3. **Benchmark Results:** View saved Phase 2, Phase 3, and Phase 4 CSV tables directly in the browser.

---

## 8. Suggested 10-Slide PPT Outline

| Slide | Title | What to Put / Which Figure to Include |
| :---: | :--- | :--- |
| **1** | Title Slide | Project title, name, RVCE, 7th Sem SPA EL |
| **2** | Problem & Motivation | Concept drift vs. recurring drift; catastrophic forgetting (seasons analogy) |
| **3** | Literature & Research Gaps | Table of Gaps G1–G4 vs. our response |
| **4** | Preliminary EDA | `eda/eda_figures/fig3_feature_dists.png` & `fig7_labels_needed.png` |
| **5** | System Architecture | 4-phase diagram + `RC-Gen` knobs (transitions, schedulers, similarity, noise) |
| **6** | Proposed Method: LESS | Flowchart + ambiguity trigger ($\Delta < \tau$) + retroactive correction |
| **7** | Phase 1 Results (Bounds) | `output/phase1/figures/Agrawal_warm_start_comparison.png` + Phase 1 table |
| **8** | Phase 2 & 3 Results | `output/phase2_4/figures/phase2_recurrence_gain_bars.png` & `label_efficiency_curves.png` |
| **9** | Delay Ablation & Stats | `output/phase2_4/figures/delay_retroactive_ablation.png` + Friedman $p = 0.000073$ |
| **10** | Live Demo & Conclusion | Screenshot/live demo of `http://127.0.0.1:8765`, key takeaways, future work |

---

## 9. Quick Commands
```bash
./venv/bin/python -m unittest discover tests   # Run 14 unit tests
./venv/bin/python run_phase1.py --quick        # Run Phase 1
./venv/bin/python run_project.py --quick       # Run Phases 2–4 (quick)
./venv/bin/python run_project.py               # Run Phases 2–4 (full 3-seed grid)
./venv/bin/python app.py --port 8765           # Launch Interactive Web Lab
```
