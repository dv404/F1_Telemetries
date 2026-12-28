"""Central paths, era constants, and feature specifications."""

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
PRE_QUALI_MODELS_DIR = MODELS_DIR / "pre_quali"

FEATURES_PATH = DATA_DIR / "features.csv"
LEGACY_FEATURES_PATH = PROJECT_ROOT / "features.csv"
METRICS_PATH = MODELS_DIR / "metrics.json"
METADATA_PATH = MODELS_DIR / "metadata.json"

TEST_YEARS = 3

MODERN_POINTS_TABLE = {
    1: 25.0,
    2: 18.0,
    3: 15.0,
    4: 12.0,
    5: 10.0,
    6: 8.0,
    7: 6.0,
    8: 4.0,
    9: 2.0,
    10: 1.0,
}


def resolve_features_path() -> Path:
    """Return the active features.csv path, preferring data/features.csv."""
    if FEATURES_PATH.exists():
        return FEATURES_PATH
    if LEGACY_FEATURES_PATH.exists():
        return LEGACY_FEATURES_PATH
    return FEATURES_PATH


def season_max_points(year: int) -> float:
    """Return P1 race points for a given F1 championship season."""
    if year <= 1960:
        return 8.0
    if year <= 1990:
        return 9.0
    if year <= 2009:
        return 10.0
    return 25.0


POST_QUALI_FEATURES = [
    "grid_clean",
    "grid_pct",
    "is_pit_lane_start",
    "field_size",
    "q1_gap_pct",
    "q2_gap_pct",
    "q_best_gap_pct",
    "made_q2",
    "made_q3",
    "teammate_grid_clean",
    "grid_vs_teammate",
    "teammate_q_gap_pct",
    "grid_x_cir_corr",
    "grid_minus_con_ewma",
    "grid_minus_drv_ewma",
    "q_best_gap_pct_z",
    "drv_ewma_pos_pct_z",
    "con_ewma_pos_pct_z",
    "combined_ewma_pos_pct_z",
    "drv_minus_con_form",
    "driver_prior_points_norm",
    "driver_prior_standing_clean",
    "driver_prior_wins",
    "constructor_prior_points_norm",
    "constructor_prior_standing_clean",
    "constructor_prior_wins",
    "is_season_opener",
    "round",
    "year",
    "drv_races",
    "drv_days_since_last",
    "drv_ewma_pos",
    "drv_ewma_pos_pct",
    "drv_recent3_pos",
    "drv_recent10_pos",
    "drv_ewma_pts_norm",
    "drv_recent5_pod_rate",
    "drv_recent10_pod_rate",
    "drv_career_pod_rate",
    "drv_recent10_win_rate",
    "drv_career_win_rate",
    "drv_ewma_grid_pct",
    "drv_recent5_grid",
    "drv_recent10_grid_delta",
    "driver_career_dnf_rate",
    "driver_age",
    "driver_prior_avg_pit_ms",
    "drv_season_avg_pos_pct",
    "drv_season_avg_grid_pct",
    "drv_tm_pos_delta_ewma",
    "drv_tm_grid_delta_ewma",
    "drv_cir_races",
    "drv_cir_avg_pos_pct",
    "drv_cir_avg_grid_pct",
    "con_races",
    "con_ewma_pos_pct",
    "con_ewma_best_pos_pct",
    "con_recent3_pos_pct",
    "con_recent10_pos_pct",
    "con_ewma_grid_pct",
    "con_ewma_best_grid_pct",
    "con_ewma_pts_norm",
    "con_recent10_pod_rate",
    "con_recent10_win_rate",
    "con_season_pos_pct",
    "con_season_grid_pct",
    "con_cir_avg_pos_pct",
    "drv_form_rank",
    "con_form_rank",
    "drv_pts_rank",
    "con_pts_rank",
    "combined_ewma_pos_pct",
    "cir_prior_grid_corr",
    "alt",
]

PRE_QUALI_ONLY_EXCLUDED = {
    "grid_clean",
    "grid_pct",
    "is_pit_lane_start",
    "q1_gap_pct",
    "q2_gap_pct",
    "q_best_gap_pct",
    "made_q2",
    "made_q3",
    "teammate_grid_clean",
    "grid_vs_teammate",
    "teammate_q_gap_pct",
    "grid_x_cir_corr",
    "grid_minus_con_ewma",
    "grid_minus_drv_ewma",
    "q_best_gap_pct_z",
}

PRE_QUALI_FEATURES = [f for f in POST_QUALI_FEATURES if f not in PRE_QUALI_ONLY_EXCLUDED]

QUALI_Q3_FEATURES = [
    "q1_sec",
    "q2_sec",
    "q2_minus_q1",
    "q2_over_q1",
    "q1_gap_pct",
    "q2_gap_pct",
    "q1_rank",
    "q2_rank",
    "cir_prior_q3_med",
    "drv_ewma_grid_pct",
    "con_ewma_grid_pct",
    "drv_tm_grid_delta_ewma",
    "drv_cir_avg_grid_pct",
    "drv_races",
    "driver_age",
    "year",
]
