"""Tests for saved model artifacts, schema consistency, and out-of-sample quality gates."""

import json

import joblib

from f1_telemetry.config import METADATA_PATH, METRICS_PATH, MODELS_DIR, PRE_QUALI_MODELS_DIR


def test_saved_artifacts_and_metrics_thresholds():
    assert METRICS_PATH.exists()
    assert METADATA_PATH.exists()

    with open(METRICS_PATH) as f:
        metrics = json.load(f)

    post = metrics["post_qualifying"]
    assert post["win"]["Ensemble_Calibrated"]["roc_auc"] > 0.95
    assert post["podium"]["Ensemble_Calibrated"]["roc_auc"] > 0.93
    assert post["points"]["Ensemble"]["r2"] > 0.63
    assert post["race_level"]["winner_top1_acc"] > 0.55
    assert post["race_level"]["spearman_rank_corr"] > 0.68

    q3 = metrics["qualifying_q3"]["Ensemble"]
    assert q3["r2"] > 0.98
    assert q3["mae"] < 0.5

    for name in ("finish_position", "points", "podium", "win", "quali_q3"):
        b = joblib.load(MODELS_DIR / f"{name}.joblib")
        assert "model" in b and "features" in b and len(b["features"]) > 0

    for name in ("finish_position", "points", "podium", "win", "grid_position"):
        b = joblib.load(PRE_QUALI_MODELS_DIR / f"{name}.joblib")
        assert "model" in b and "features" in b and len(b["features"]) > 0
