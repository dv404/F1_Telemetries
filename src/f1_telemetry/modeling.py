"""Ensemble model wrappers and race-level probability calibration utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq


class BlendedRegressor:
    """Weighted ensemble of regression estimators."""

    def __init__(self, estimators: list[tuple[str, float, object]], target_kind: str = "raw"):
        self.estimators = estimators
        self.target_kind = target_kind

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        total_w = sum(w for _, w, _ in self.estimators)
        pred = np.zeros(len(X), dtype=float)
        for _, w, est in self.estimators:
            pred += (w / total_w) * np.asarray(est.predict(X), dtype=float)
        return pred

    def predict_finish_position(self, X: pd.DataFrame, field_sizes: np.ndarray | pd.Series) -> np.ndarray:
        """Convert predicted finish_pct in [0, 1] back to 1..field_size positions."""
        pct = np.clip(self.predict(X), 0.0, 1.0)
        fs = np.asarray(field_sizes, dtype=float)
        return 1.0 + pct * np.maximum(fs - 1.0, 1.0)

    def predict_points(self, X: pd.DataFrame) -> np.ndarray:
        """Predict modern 25-point-scale points, clipped to [0, 26]."""
        return np.clip(self.predict(X), 0.0, 26.0)


class BlendedClassifier:
    """Weighted ensemble of binary classifiers with optional race-level calibration."""

    def __init__(self, estimators: list[tuple[str, float, object]], temperature: float = 1.0):
        self.estimators = estimators
        self.temperature = float(temperature)

    def predict_raw_proba(self, X: pd.DataFrame) -> np.ndarray:
        total_w = sum(w for _, w, _ in self.estimators)
        prob = np.zeros(len(X), dtype=float)
        for _, w, est in self.estimators:
            prob += (w / total_w) * np.asarray(est.predict_proba(X)[:, 1], dtype=float)
        return np.clip(prob, 1e-6, 1.0 - 1e-6)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = self.predict_raw_proba(X)
        return np.column_stack([1.0 - p, p])

    def predict_race_win_probs(self, X: pd.DataFrame, race_ids: np.ndarray | pd.Series) -> np.ndarray:
        """Normalize win probabilities per race via temperature-scaled softmax (sum = 1.0)."""
        p = self.predict_raw_proba(X)
        logits = np.log(p / (1.0 - p))
        return race_softmax(logits, np.asarray(race_ids), temp=self.temperature, target_sum=1.0)

    def predict_race_podium_probs(self, X: pd.DataFrame, race_ids: np.ndarray | pd.Series) -> np.ndarray:
        """Calibrate podium probabilities per race so expected podiums sum to ~min(3, field_size)."""
        p = self.predict_raw_proba(X)
        logits = np.log(p / (1.0 - p))
        return calibrate_race_expected_count(logits, np.asarray(race_ids), target_sum=3.0)


class DeltaQ3Regressor:
    """Predicts Q3 lap time as Q2 + predicted (Q3 - Q2) delta."""

    def __init__(self, delta_regressor: BlendedRegressor):
        self.delta_regressor = delta_regressor

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        delta = self.delta_regressor.predict(X)
        return np.asarray(X["q2_sec"], dtype=float) + delta


def race_softmax(
    logits: np.ndarray, race_ids: np.ndarray, temp: float = 1.0, target_sum: float = 1.0
) -> np.ndarray:
    """Apply temperature-scaled softmax independently within each race group."""
    out = np.zeros(len(logits), dtype=float)
    s = pd.Series(np.arange(len(logits)))
    for _, idxs in s.groupby(race_ids):
        arr = idxs.values
        vals = (logits[arr] / max(temp, 1e-3))
        vals = vals - np.max(vals)
        exp_v = np.exp(vals)
        probs = target_sum * exp_v / np.sum(exp_v)
        out[arr] = np.clip(probs, 1e-6, 1.0 - 1e-6)
    return out


def calibrate_race_expected_count(
    logits: np.ndarray, race_ids: np.ndarray, target_sum: float = 3.0
) -> np.ndarray:
    """Shift logits per race by a scalar offset so sum(sigmoid(logit + b)) = min(target_sum, n)."""
    out = np.zeros(len(logits), dtype=float)
    s = pd.Series(np.arange(len(logits)))
    for _, idxs in s.groupby(race_ids):
        arr = idxs.values
        n = len(arr)
        goal = min(target_sum, float(n) - 1e-3)
        if n <= 1:
            out[arr] = np.clip(1.0 / (1.0 + np.exp(-logits[arr])), 1e-6, 1.0 - 1e-6)
            continue
        l_group = logits[arr]

        def diff(b: float) -> float:
            return float(np.sum(1.0 / (1.0 + np.exp(-(l_group + b)))) - goal)

        try:
            b_opt = brentq(diff, -20.0, 20.0)
        except ValueError:
            b_opt = 0.0
        out[arr] = np.clip(1.0 / (1.0 + np.exp(-(l_group + b_opt))), 1e-6, 1.0 - 1e-6)
    return out
