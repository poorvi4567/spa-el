"""
LESS: Label-Efficient State Selection (Phase 3).
Builds on SELeCT's state repository, Bayesian posterior, and Hoeffding selection test,
adding:
1. Configurable active label query policy (posterior ambiguity by default).
2. Strict label budget enforcement.
3. Delayed label handling with Retroactive Posterior Correction.
"""
from collections import deque
from typing import Dict, Any, Optional, Tuple
import numpy as np
from river import drift
from .state import ConceptState
from .baselines import SELeCTSelector, hoeffding_bound
from .query_policies import BaseQueryPolicy, AmbiguityQueryPolicy


class LESSSelector(SELeCTSelector):
    """
    Label-Efficient State Selection (LESS) for recurring concept drift
    under scarce and/or delayed labels.
    """

    def __init__(
        self,
        query_policy: Optional[BaseQueryPolicy] = None,
        label_delay: int = 0,
        retroactive_correction: bool = True,
        max_states: int = 12,
        window_size: int = 100,
        delta: float = 0.01,
        new_state_grace: int = 100,
    ):
        super().__init__(
            max_states=max_states,
            window_size=window_size,
            delta=delta,
            new_state_grace=new_state_grace,
        )
        self.query_policy = query_policy or AmbiguityQueryPolicy(budget=0.05)
        self.label_delay = max(0, int(label_delay))
        self.retroactive_correction = retroactive_correction

        self.queries_used: int = 0
        self.total_seen: int = 0

        # Queue of pending delayed labels: (arrival_step, x, true_y, snapshot_preds, snapshot_bg_pred, chosen_state_at_t)
        self._pending_labels: deque = deque()
        # Lightweight unsupervised/confidence drift detector on active state's margin
        self._conf_detector = drift.ADWIN(delta=0.005)
        self._last_active_proba: Dict[int, float] = {0: 0.5, 1: 0.5}

    @property
    def query_rate(self) -> float:
        return self.queries_used / max(1, self.total_seen)

    def predict_one(self, x: Dict[Any, float]) -> int:
        self._last_preds = {sid: st.predict_one(x) for sid, st in self.states.items()}
        self._last_bg_pred = self.bg_state.predict_one(x)
        self._last_active_proba = self.states[self.active_state_id].predict_proba_one(x)
        return self._last_preds[self.active_state_id]

    def step_stream(self, x: Dict[Any, float], true_y: int) -> Tuple[int, bool]:
        """
        Full prequential step with budgeted & potentially delayed label arrival:
        1. Predict y_hat = predict_one(x).
        2. Process any delayed labels that arrive at this step.
        3. Consult query_policy to decide whether to query true_y.
        4. If queried, schedule (or immediately process) the label.
        Returns (y_hat, queried_flag).
        """
        self.total_seen += 1
        self.step += 1

        # 1. Predict
        y_hat = self.predict_one(x)

        # Unsupervised confidence drop signal for drift alarm
        conf = max(self._last_active_proba.values())
        self._conf_detector.update(1.0 - conf)
        drift_alarm = bool(self._conf_detector.drift_detected)

        # 2. Process any delayed labels arriving now
        while self._pending_labels and self._pending_labels[0][0] <= self.step:
            _, lx, ly, snap_preds, snap_bg, snap_sid = self._pending_labels.popleft()
            self._apply_label(lx, ly, snap_preds, snap_bg, snap_sid, is_delayed=(self.label_delay > 0))

        # 3. Query decision
        queried = self.query_policy.should_query(
            step=self.step,
            queries_used=self.queries_used,
            posteriors=self.posteriors,
            active_proba=self._last_active_proba,
            drift_alarm=drift_alarm,
        )

        if queried:
            self.queries_used += 1
            if self.label_delay == 0:
                self._apply_label(
                    x,
                    int(true_y),
                    dict(self._last_preds),
                    self._last_bg_pred,
                    self.active_state_id,
                    is_delayed=False,
                )
            else:
                self._pending_labels.append((
                    self.step + self.label_delay,
                    x,
                    int(true_y),
                    dict(self._last_preds),
                    self._last_bg_pred,
                    self.active_state_id,
                ))

        if drift_alarm and not self._bg_active:
            self.bg_state = ConceptState(-1, window_size=self.window_size)
            self._bg_active = True

        return y_hat, queried

    def learn_one(self, x: Dict[Any, float], y: int) -> None:
        """Standard River-compatible interface (uses step_stream)."""
        # If called after predict_one, avoid double-counting if used directly:
        # Here we delegate to _apply_label directly when called via PrequentialEvaluator
        # with full labels, OR users can call step_stream for budgeted evaluation.
        self.total_seen += 1
        self.step += 1
        conf = max(self._last_active_proba.values())
        self._conf_detector.update(1.0 - conf)
        drift_alarm = bool(self._conf_detector.drift_detected)

        while self._pending_labels and self._pending_labels[0][0] <= self.step:
            _, lx, ly, snap_preds, snap_bg, snap_sid = self._pending_labels.popleft()
            self._apply_label(lx, ly, snap_preds, snap_bg, snap_sid, is_delayed=(self.label_delay > 0))

        queried = self.query_policy.should_query(
            step=self.step,
            queries_used=self.queries_used,
            posteriors=self.posteriors,
            active_proba=self._last_active_proba,
            drift_alarm=drift_alarm,
        )
        if queried:
            self.queries_used += 1
            if self.label_delay == 0:
                self._apply_label(
                    x,
                    int(y),
                    dict(self._last_preds),
                    self._last_bg_pred,
                    self.active_state_id,
                    is_delayed=False,
                )
            else:
                self._pending_labels.append((
                    self.step + self.label_delay,
                    x,
                    int(y),
                    dict(self._last_preds),
                    self._last_bg_pred,
                    self.active_state_id,
                ))

    def _apply_label(
        self,
        x: Dict[Any, float],
        y_int: int,
        snap_preds: Dict[int, int],
        snap_bg_pred: int,
        snap_sid: int,
        is_delayed: bool,
    ) -> None:
        """
        Applies a newly revealed label (immediate or delayed).
        When retroactive_correction=True and is_delayed=True, updates posteriors
        using the snapshot predictions from when x was observed, and trains the
        state that actually best explains (x, y) rather than blindly reinforcing
        a stale choice.
        """
        # 1. Update outcome histories
        for sid, st in self.states.items():
            pred = snap_preds.get(sid, st.predict_one(x))
            st.record_outcome(int(pred == y_int))
        self.bg_state.record_outcome(int(snap_bg_pred == y_int))

        # 2. Retroactive posterior update
        if not is_delayed or self.retroactive_correction:
            self._update_posteriors()

        # 3. Determine which state to train
        active_st = self.states[self.active_state_id]
        active_err = int(snap_preds.get(self.active_state_id, 0) != y_int)
        self._active_drift.update(active_err)
        if self._active_drift.drift_detected:
            self.bg_state = ConceptState(-1, window_size=self.window_size)
            self._bg_active = True

        if is_delayed and self.retroactive_correction:
            # Train the posterior-best state on the late label to avoid polluting a wrong state
            target_sid = max(self.posteriors, key=lambda sid: self.posteriors[sid])
        else:
            target_sid = self.active_state_id

        self.states[target_sid].learn_one(x, y_int, step=self.step)
        if self._bg_active:
            self.bg_state.learn_one(x, y_int, step=self.step)

        # 4. Hoeffding-bound selection test (relaxed n_eff=8 for low-budget regimes)
        best_sid = max(self.posteriors, key=lambda sid: self.posteriors[sid])
        if best_sid != self.active_state_id:
            cand_st = self.states[best_sid]
            n_eff = min(active_st.window_n, cand_st.window_n)
            if n_eff >= 8:
                eps = hoeffding_bound(n_eff, delta=max(self.delta, 0.05)) * 0.4
                if cand_st.window_accuracy - active_st.window_accuracy > eps:
                    self._switch_active(best_sid)
                    self.bg_state = ConceptState(-1, window_size=self.window_size)
                    self._bg_active = False
                    return

        # 5. Novel concept creation from background learner
        if self._bg_active and self.bg_state.seen_count >= min(self.new_state_grace, 20):
            n_eff = min(active_st.window_n, self.bg_state.window_n)
            if n_eff >= 8:
                eps = hoeffding_bound(n_eff, delta=max(self.delta, 0.05)) * 0.4
                if self.bg_state.window_accuracy - active_st.window_accuracy > eps:
                    new_id = self.next_state_id
                    self.next_state_id += 1
                    self.bg_state.state_id = new_id
                    self.states[new_id] = self.bg_state
                    self._switch_active(new_id)
                    self.bg_state = ConceptState(-1, window_size=self.window_size)
                    self._bg_active = False
                    self._evict_if_needed()
