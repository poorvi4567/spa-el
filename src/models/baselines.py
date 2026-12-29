"""
Phase 2 Baselines for Recurring Concept Drift:
- AdaptiveADWINHT: Single Hoeffding Tree with ADWIN drift reset.
- SELeCTSelector: Continuous Bayesian posterior + transition prior + Hoeffding selection test.
- FiCSUMSelector: Fingerprint-based (supervised + unsupervised) repository selection.
- RCDSelector: Drift-triggered repository comparison via Hoeffding bound.
- CPFSelector: Concept Profiling Framework (drift-triggered repository reuse).
"""
from collections import deque
from typing import Dict, Any, List, Optional
import numpy as np
from river import tree, drift
from .state import ConceptState


def hoeffding_bound(n: int, delta: float = 0.01, r_range: float = 1.0) -> float:
    """Computes Hoeffding bound epsilon = sqrt((R^2 * ln(1/delta)) / (2n))."""
    if n <= 0:
        return float("inf")
    return float(np.sqrt((r_range ** 2 * np.log(1.0 / delta)) / (2.0 * n)))


class AdaptiveADWINHT:
    """Single Hoeffding Tree with ADWIN drift detector that resets on drift."""

    def __init__(self, delta: float = 0.002):
        self.model = tree.HoeffdingTreeClassifier()
        self.detector = drift.ADWIN(delta=delta)
        self.active_state_id: int = 0
        self._last_pred: int = 0

    def predict_one(self, x: Dict[Any, float]) -> int:
        pred = self.model.predict_one(x)
        self._last_pred = 0 if pred is None else int(pred)
        return self._last_pred

    def learn_one(self, x: Dict[Any, float], y: int) -> None:
        err = int(self._last_pred != int(y))
        self.detector.update(err)
        if self.detector.drift_detected:
            self.model = tree.HoeffdingTreeClassifier()
            self.active_state_id += 1
        self.model.learn_one(x, int(y))


class SELeCTSelector:
    """
    Continuous Bayesian state selection modeled after SELeCT (Halstead et al., 2024):
    - Repository R of ConceptStates S_i = (m_i, zeta_i), capped at max_states.
    - Bayesian posterior P(S_i | D) proportional to P(D | S_i) * P(S_i | S_prev).
    - Background learner continuously trains on recent data to detect novel concepts.
    - Hoeffding-bound selection test switches active state when a candidate beats active_state.
    """

    def __init__(
        self,
        max_states: int = 12,
        window_size: int = 100,
        delta: float = 0.01,
        prior_smoothing: float = 1.0,
        new_state_grace: int = 150,
    ):
        self.max_states = max_states
        self.window_size = window_size
        self.delta = delta
        self.prior_smoothing = prior_smoothing
        self.new_state_grace = new_state_grace

        self.states: Dict[int, ConceptState] = {0: ConceptState(0, window_size=window_size)}
        self.active_state_id: int = 0
        self.next_state_id: int = 1
        self.step: int = 0

        # Background learner for novel concepts + drift detector on active state
        self.bg_state = ConceptState(-1, window_size=window_size)
        self._active_drift = drift.ADWIN(delta=0.005)
        self._bg_active: bool = False

        # Transition counts T[from_id][to_id]
        self.transitions: Dict[int, Dict[int, float]] = {0: {0: 1.0}}
        self.posteriors: Dict[int, float] = {0: 1.0}
        self._last_preds: Dict[int, int] = {}
        self._last_bg_pred: int = 0

    def _transition_prior(self, from_id: int, to_id: int) -> float:
        row = self.transitions.get(from_id, {})
        total = sum(row.values()) + self.prior_smoothing * len(self.states)
        count = row.get(to_id, 0.0) + self.prior_smoothing
        if to_id == from_id:
            # Persistence prior boost
            count += self.prior_smoothing * 2.0
            total += self.prior_smoothing * 2.0
        return count / total if total > 0 else 1.0 / max(1, len(self.states))

    def _update_posteriors(self) -> None:
        scores = {}
        for sid, st in self.states.items():
            # Binomial / Gaussian-smoothed likelihood from recent window accuracy
            acc = st.window_accuracy
            n = max(1, st.window_n)
            # Log-likelihood proxy: n * (acc * log(p) + (1-acc) * log(1-p))
            # Using bounded accuracy as likelihood score
            p = np.clip(acc, 0.05, 0.95)
            log_lik = min(n, 30) * (p * np.log(p) + (1.0 - p) * np.log(1.0 - p) + np.log(2.0))
            prior = self._transition_prior(self.active_state_id, sid)
            scores[sid] = np.exp(np.clip(log_lik, -20.0, 20.0)) * prior

        total = sum(scores.values())
        if total <= 0:
            n_st = len(self.states)
            self.posteriors = {sid: 1.0 / n_st for sid in self.states}
        else:
            self.posteriors = {sid: v / total for sid, v in scores.items()}

    def _evict_if_needed(self) -> None:
        while len(self.states) > self.max_states:
            candidates = [sid for sid in self.states if sid != self.active_state_id]
            if not candidates:
                break
            # Evict least recently used
            lru_id = min(candidates, key=lambda sid: self.states[sid].last_used_step)
            del self.states[lru_id]
            self.posteriors.pop(lru_id, None)

    def predict_one(self, x: Dict[Any, float]) -> int:
        self._last_preds = {sid: st.predict_one(x) for sid, st in self.states.items()}
        self._last_bg_pred = self.bg_state.predict_one(x)
        return self._last_preds[self.active_state_id]

    def learn_one(self, x: Dict[Any, float], y: int) -> None:
        y_int = int(y)
        self.step += 1

        # 1. Record outcome for every stored state and background learner
        for sid, st in self.states.items():
            pred = self._last_preds.get(sid, st.predict_one(x))
            st.record_outcome(int(pred == y_int))
        self.bg_state.record_outcome(int(self._last_bg_pred == y_int))

        # 2. Update Bayesian posteriors
        self._update_posteriors()

        # 3. Train active state; only train background learner when drift is suspected
        active_st = self.states[self.active_state_id]
        active_err = int(self._last_preds.get(self.active_state_id, 0) != y_int)
        self._active_drift.update(active_err)
        if self._active_drift.drift_detected:
            self.bg_state = ConceptState(-1, window_size=self.window_size)
            self._bg_active = True

        active_st.learn_one(x, y_int, step=self.step)
        if self._bg_active:
            self.bg_state.learn_one(x, y_int, step=self.step)

        # 4. Hoeffding-bound selection test against stored states
        best_sid = max(self.posteriors, key=lambda sid: self.posteriors[sid])
        if best_sid != self.active_state_id:
            cand_st = self.states[best_sid]
            n_eff = min(active_st.window_n, cand_st.window_n)
            if n_eff >= 25:
                eps = hoeffding_bound(n_eff, delta=self.delta)
                if cand_st.window_accuracy - active_st.window_accuracy > eps * 0.5:
                    self._switch_active(best_sid)
                    self.bg_state = ConceptState(-1, window_size=self.window_size)
                    self._bg_active = False
                    return

        # 5. Check if background learner outperforms active state (novel concept)
        if self._bg_active and self.bg_state.seen_count >= min(self.new_state_grace, 60):
            n_eff = min(active_st.window_n, self.bg_state.window_n)
            if n_eff >= 25:
                eps = hoeffding_bound(n_eff, delta=self.delta)
                if self.bg_state.window_accuracy - active_st.window_accuracy > eps * 0.5:
                    new_id = self.next_state_id
                    self.next_state_id += 1
                    self.bg_state.state_id = new_id
                    self.states[new_id] = self.bg_state
                    self._switch_active(new_id)
                    self.bg_state = ConceptState(-1, window_size=self.window_size)
                    self._bg_active = False
                    self._evict_if_needed()

    def _switch_active(self, new_sid: int) -> None:
        prev = self.active_state_id
        if prev not in self.transitions:
            self.transitions[prev] = {}
        self.transitions[prev][new_sid] = self.transitions[prev].get(new_sid, 0.0) + 1.0
        self.active_state_id = new_sid
        self.states[new_sid].last_used_step = self.step


class FiCSUMSelector(SELeCTSelector):
    """
    Fingerprint-based Concept Selection (FiCSUM-style baseline):
    Combines supervised accuracy with unsupervised feature-distribution similarity
    when scoring stored states.
    """

    def __init__(self, max_states: int = 12, window_size: int = 100, fp_weight: float = 0.25):
        super().__init__(max_states=max_states, window_size=window_size)
        self.fp_weight = fp_weight
        self.recent_x: deque[Dict[Any, float]] = deque(maxlen=window_size)

    def _recent_feature_means(self) -> Dict[Any, float]:
        if not self.recent_x:
            return {}
        sums: Dict[Any, float] = {}
        counts: Dict[Any, int] = {}
        for row in self.recent_x:
            for k, v in row.items():
                try:
                    val = float(v)
                except (TypeError, ValueError):
                    continue
                sums[k] = sums.get(k, 0.0) + val
                counts[k] = counts.get(k, 0) + 1
        return {k: sums[k] / counts[k] for k in sums}

    def predict_one(self, x: Dict[Any, float]) -> int:
        self.recent_x.append(x)
        return super().predict_one(x)

    def _update_posteriors(self) -> None:
        recent_means = self._recent_feature_means()
        scores = {}
        for sid, st in self.states.items():
            acc = st.window_accuracy
            dist = st.feature_distance(recent_means)
            fp_sim = np.exp(-self.fp_weight * dist)
            prior = self._transition_prior(self.active_state_id, sid)
            scores[sid] = (acc ** 2 + 1e-4) * fp_sim * prior

        total = sum(scores.values())
        if total <= 0:
            n_st = len(self.states)
            self.posteriors = {sid: 1.0 / n_st for sid in self.states}
        else:
            self.posteriors = {sid: v / total for sid, v in scores.items()}


class RCDSelector:
    """
    Recurring Concept Drift (RCD-style baseline):
    Uses ADWIN drift detection on the active model. On drift, evaluates stored
    models on a recent buffer of labelled observations; reuses best if significantly
    better than a fresh learner, otherwise stores a new state.
    """

    def __init__(self, max_states: int = 12, buffer_size: int = 100, adwin_delta: float = 0.002):
        self.max_states = max_states
        self.buffer_size = buffer_size
        self.detector = drift.ADWIN(delta=adwin_delta)
        self.states: Dict[int, ConceptState] = {0: ConceptState(0, window_size=buffer_size)}
        self.active_state_id: int = 0
        self.next_state_id: int = 1
        self.step: int = 0
        self.buffer: deque[tuple] = deque(maxlen=buffer_size)
        self._last_pred: int = 0

    def predict_one(self, x: Dict[Any, float]) -> int:
        self._last_pred = self.states[self.active_state_id].predict_one(x)
        return self._last_pred

    def learn_one(self, x: Dict[Any, float], y: int) -> None:
        y_int = int(y)
        self.step += 1
        self.buffer.append((x, y_int))
        err = int(self._last_pred != y_int)
        self.detector.update(err)

        if self.detector.drift_detected and len(self.buffer) >= 30:
            # Evaluate all stored states on the recent buffer
            best_sid = None
            best_acc = -1.0
            for sid, st in self.states.items():
                if sid == self.active_state_id:
                    continue
                acc = np.mean([int(st.predict_one(bx) == by) for bx, by in self.buffer])
                if acc > best_acc:
                    best_acc = float(acc)
                    best_sid = sid

            curr_acc = float(np.mean([
                int(self.states[self.active_state_id].predict_one(bx) == by)
                for bx, by in self.buffer
            ]))

            if best_sid is not None and best_acc > curr_acc + 0.05:
                self.active_state_id = best_sid
                self.states[best_sid].last_used_step = self.step
            else:
                new_id = self.next_state_id
                self.next_state_id += 1
                new_st = ConceptState(new_id, window_size=self.buffer_size)
                for bx, by in self.buffer:
                    new_st.learn_one(bx, by, step=self.step)
                self.states[new_id] = new_st
                self.active_state_id = new_id
                if len(self.states) > self.max_states:
                    cands = [s for s in self.states if s != self.active_state_id]
                    if cands:
                        lru = min(cands, key=lambda s: self.states[s].last_used_step)
                        del self.states[lru]

        self.states[self.active_state_id].learn_one(x, y_int, step=self.step)


class CPFSelector(RCDSelector):
    """
    Concept Profiling Framework (CPF-style baseline):
    Tracks each stored state's historical accuracy profile and switches on drift
    if a stored model achieves >= 85% of its historical accuracy on the drift buffer.
    """

    def __init__(self, max_states: int = 12, buffer_size: int = 100, adwin_delta: float = 0.002):
        super().__init__(max_states=max_states, buffer_size=buffer_size, adwin_delta=adwin_delta)
        self.peak_acc: Dict[int, float] = {0: 0.5}

    def learn_one(self, x: Dict[Any, float], y: int) -> None:
        y_int = int(y)
        self.step += 1
        self.buffer.append((x, y_int))
        err = int(self._last_pred != y_int)
        self.detector.update(err)

        # Update peak accuracy profile for active state
        if len(self.buffer) >= 30:
            curr_acc = float(np.mean([
                int(self.states[self.active_state_id].predict_one(bx) == by)
                for bx, by in self.buffer
            ]))
            prev_peak = self.peak_acc.get(self.active_state_id, 0.5)
            if curr_acc > prev_peak:
                self.peak_acc[self.active_state_id] = curr_acc

        if self.detector.drift_detected and len(self.buffer) >= 30:
            best_sid = None
            best_score = -1.0
            for sid, st in self.states.items():
                if sid == self.active_state_id:
                    continue
                acc = float(np.mean([int(st.predict_one(bx) == by) for bx, by in self.buffer]))
                peak = max(0.5, self.peak_acc.get(sid, 0.5))
                if acc >= 0.85 * peak and acc > best_score:
                    best_score = acc
                    best_sid = sid

            if best_sid is not None:
                self.active_state_id = best_sid
                self.states[best_sid].last_used_step = self.step
            else:
                new_id = self.next_state_id
                self.next_state_id += 1
                new_st = ConceptState(new_id, window_size=self.buffer_size)
                for bx, by in self.buffer:
                    new_st.learn_one(bx, by, step=self.step)
                self.states[new_id] = new_st
                self.peak_acc[new_id] = 0.5
                self.active_state_id = new_id
                if len(self.states) > self.max_states:
                    cands = [s for s in self.states if s != self.active_state_id]
                    if cands:
                        lru = min(cands, key=lambda s: self.states[s].last_used_step)
                        del self.states[lru]
                        self.peak_acc.pop(lru, None)

        self.states[self.active_state_id].learn_one(x, y_int, step=self.step)
