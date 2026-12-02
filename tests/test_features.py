"""Tests for leakage-free feature engineering and post-last-race state computation."""

import numpy as np
import pandas as pd

from f1_telemetry.config import DATA_DIR, POST_QUALI_FEATURES, resolve_features_path
from f1_telemetry.features import compute_post_last_race_states, enrich_features


def _load_recent_slice(min_year: int = 2022) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(resolve_features_path())
    circuits = pd.read_csv(DATA_DIR / "circuits.csv")
    return df[df["year"] >= min_year].copy(), circuits


def test_zero_target_leakage_within_and_before_race():
    """Perturbing a race's outcome must NOT alter any feature on that race or any earlier race."""
    sub, circuits = _load_recent_slice(2023)
    target_race = int(sub[sub["year"] == 2024]["raceId"].iloc[10])

    clean = enrich_features(sub, circuits=circuits)

    perturbed = sub.copy()
    mask_target = perturbed["raceId"] == target_race
    perturbed.loc[mask_target, "positionOrder"] = 20
    perturbed.loc[mask_target, "points"] = 0.0
    perturbed.loc[mask_target, "podium"] = 0
    perturbed.loc[mask_target, "win"] = 0
    dirty = enrich_features(perturbed, circuits=circuits)

    # Sort identically
    sort_cols = ["year", "round", "raceId", "driverId"]
    clean = clean.sort_values(sort_cols).reset_index(drop=True)
    dirty = dirty.sort_values(sort_cols).reset_index(drop=True)

    target_date = clean.loc[clean["raceId"] == target_race, ["year", "round"]].iloc[0]
    check_mask = (clean["year"] < target_date["year"]) | (
        (clean["year"] == target_date["year"]) & (clean["round"] <= target_date["round"])
    )

    for col in POST_QUALI_FEATURES:
        s1 = clean.loc[check_mask, col].reset_index(drop=True)
        s2 = dirty.loc[check_mask, col].reset_index(drop=True)
        pd.testing.assert_series_equal(s1, s2, check_exact=False, rtol=1e-10, atol=1e-10)


def test_grid_zero_and_prior_standing_zero_sanitized():
    """grid==0 (pit-lane start) must map to field_size+1, and prior_standing==0 to NaN."""
    sub, circuits = _load_recent_slice(2024)
    # Force one row to grid=0 and one to prior_standing=0
    sub.iloc[0, sub.columns.get_loc("grid")] = 0
    sub.iloc[0, sub.columns.get_loc("driver_prior_standing")] = 0

    enriched = enrich_features(sub, circuits=circuits)
    row = enriched[
        (enriched["raceId"] == sub.iloc[0]["raceId"])
        & (enriched["driverId"] == sub.iloc[0]["driverId"])
    ].iloc[0]

    assert row["is_pit_lane_start"] == 1
    assert row["grid_clean"] == row["field_size"] + 1
    assert row["grid_pct"] > 1.0
    assert pd.isna(row["driver_prior_standing_clean"])


def test_post_last_race_state_updates_and_resets_season():
    """Latest states must include the final race and reset prior points at a new season."""
    sub, circuits = _load_recent_slice(2025)
    max_yr = int(sub["year"].max())
    states_next = compute_post_last_race_states(sub, circuits, target_year=max_yr + 1, target_round=1)

    # Check a driver who raced in the slice
    sample_did = int(sub[sub["year"] == max_yr]["driverId"].iloc[0])
    expected_count = int((sub["driverId"] == sample_did).sum())
    assert states_next["driver_states"][sample_did]["drv_races"] == expected_count
    assert states_next["driver_states"][sample_did]["driver_prior_points"] == 0.0
    assert np.isnan(states_next["driver_states"][sample_did]["driver_prior_standing_clean"])
