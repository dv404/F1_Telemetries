"""Leakage-free feature engineering from Ergast/Jolpica F1 tables."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .config import DATA_DIR, FEATURES_PATH, resolve_features_path, season_max_points

REQUIRED_RAW_CSVS = (
    "races.csv",
    "results.csv",
    "drivers.csv",
    "constructors.csv",
    "circuits.csv",
    "qualifying.csv",
    "driver_standings.csv",
    "constructor_standings.csv",
    "pit_stops.csv",
    "status.csv",
)


def time_to_seconds(t) -> float:
    """Convert 'M:SS.sss' or 'SS.sss' strings (and Ergast '\\N' nulls) to float seconds."""
    if pd.isna(t) or t in ("\\N", ""):
        return np.nan
    s = str(t).strip()
    try:
        if ":" in s:
            mins, secs = s.split(":", 1)
            return float(mins) * 60.0 + float(secs)
        return float(s)
    except ValueError:
        return np.nan


def _classified_status_ids(status_df: pd.DataFrame) -> set[int]:
    """Identify statusIds representing classified finishes (Finished or +N Laps)."""
    classified_mask = (
        status_df["status"].astype(str).str.strip().eq("Finished")
        | status_df["status"].astype(str).str.match(r"^\+\d+\s+Lap", na=False)
    )
    return set(pd.to_numeric(status_df.loc[classified_mask, "statusId"], errors="coerce").dropna().astype(int))


def load_raw(data_dir: Path = DATA_DIR) -> dict[str, pd.DataFrame]:
    """Load the 10 raw Ergast CSVs, raising a helpful error if any are missing."""
    data_dir = Path(data_dir)
    missing = [name for name in REQUIRED_RAW_CSVS if not (data_dir / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing raw Ergast CSV(s) in {data_dir}: {missing}. "
            "Either place the full Ergast CSV dump in data/, use the prebuilt "
            f"{FEATURES_PATH.name}, or run `f1-sync` to append seasons via Jolpica."
        )

    tables = {name[:-4]: pd.read_csv(data_dir / name) for name in REQUIRED_RAW_CSVS}
    for key in ("results", "qualifying", "races"):
        tables[key] = tables[key].replace("\\N", np.nan)

    tables["races"]["date"] = pd.to_datetime(tables["races"]["date"], errors="coerce")

    dupe_res = tables["results"].duplicated(subset=["raceId", "driverId"]).sum()
    if dupe_res:
        tables["results"] = (
            tables["results"]
            .sort_values("resultId")
            .drop_duplicates(subset=["raceId", "driverId"], keep="first")
        )

    dupe_q = tables["qualifying"].duplicated(subset=["raceId", "driverId"]).sum()
    if dupe_q:
        sort_col = "qualifyId" if "qualifyId" in tables["qualifying"].columns else "position"
        tables["qualifying"] = (
            tables["qualifying"]
            .sort_values(sort_col)
            .drop_duplicates(subset=["raceId", "driverId"], keep="first")
        )
    return tables


def shift_standings_to_prior_race(
    standings: pd.DataFrame, races: pd.DataFrame, id_col: str
) -> pd.DataFrame:
    """Shift post-race standings forward by 1 round within each season."""
    merged = standings.merge(races[["raceId", "year", "round"]], on="raceId", how="left")
    merged = merged.sort_values([id_col, "year", "round", "raceId"]).reset_index(drop=True)

    prior = merged.groupby([id_col, "year"])[["points", "position", "wins"]].shift(1)
    prior.columns = [f"prior_{c}" for c in prior.columns]
    out = pd.concat([merged[["raceId", id_col]], prior], axis=1)
    out["prior_points"] = out["prior_points"].fillna(0.0)
    out["prior_wins"] = out["prior_wins"].fillna(0.0)
    return out


def rolling_driver_form(
    results: pd.DataFrame, races: pd.DataFrame, classified_ids: set[int]
) -> pd.DataFrame:
    """Strict prior-race driver career/recent averages and true DNF rate."""
    r = results.merge(races[["raceId", "year", "round", "date"]], on="raceId", how="left")
    r["positionOrder"] = pd.to_numeric(r["positionOrder"], errors="coerce")
    r["points"] = pd.to_numeric(r["points"], errors="coerce")
    r["statusId"] = pd.to_numeric(r["statusId"], errors="coerce")
    r["dnf"] = (~r["statusId"].isin(classified_ids)).astype(float)
    r = r.sort_values(["driverId", "year", "round", "raceId"]).reset_index(drop=True)

    g = r.groupby("driverId", group_keys=False)
    s_pos = g["positionOrder"].shift(1)
    s_pts = g["points"].shift(1)
    s_dnf = g["dnf"].shift(1)

    r["driver_career_avg_finish"] = s_pos.groupby(r["driverId"]).expanding().mean().reset_index(level=0, drop=True)
    r["driver_recent5_avg_finish"] = s_pos.groupby(r["driverId"]).rolling(5, min_periods=1).mean().reset_index(level=0, drop=True)
    r["driver_recent5_avg_points"] = s_pts.groupby(r["driverId"]).rolling(5, min_periods=1).mean().reset_index(level=0, drop=True)
    r["driver_career_dnf_rate"] = s_dnf.groupby(r["driverId"]).expanding().mean().reset_index(level=0, drop=True)
    r["driver_races_so_far"] = g.cumcount()

    return r[
        [
            "raceId",
            "driverId",
            "driver_career_avg_finish",
            "driver_recent5_avg_finish",
            "driver_recent5_avg_points",
            "driver_career_dnf_rate",
            "driver_races_so_far",
        ]
    ]


def rolling_constructor_form(results: pd.DataFrame, races: pd.DataFrame) -> pd.DataFrame:
    """Aggregate constructor finish per race BEFORE shifting so teammates never leak."""
    r = results.merge(races[["raceId", "year", "round"]], on="raceId", how="left")
    r["positionOrder"] = pd.to_numeric(r["positionOrder"], errors="coerce")

    per_race = (
        r.groupby(["raceId", "constructorId", "year", "round"], as_index=False)["positionOrder"]
        .mean()
        .sort_values(["constructorId", "year", "round", "raceId"])
        .reset_index(drop=True)
    )
    shifted = per_race.groupby("constructorId")["positionOrder"].shift(1)
    per_race["constructor_career_avg_finish"] = (
        shifted.groupby(per_race["constructorId"]).expanding().mean().reset_index(level=0, drop=True)
    )
    per_race["constructor_recent5_avg_finish"] = (
        shifted.groupby(per_race["constructorId"]).rolling(5, min_periods=1).mean().reset_index(level=0, drop=True)
    )
    return per_race[
        ["raceId", "constructorId", "constructor_career_avg_finish", "constructor_recent5_avg_finish"]
    ]


def rolling_driver_quali_form(qualifying: pd.DataFrame, races: pd.DataFrame) -> pd.DataFrame:
    """Strict prior-race expanding qualifying position average per driver."""
    q = qualifying.merge(races[["raceId", "year", "round"]], on="raceId", how="left")
    q["position"] = pd.to_numeric(q["position"], errors="coerce")
    q = q.sort_values(["driverId", "year", "round", "raceId"]).reset_index(drop=True)
    shifted = q.groupby("driverId")["position"].shift(1)
    q["driver_career_avg_quali_pos"] = (
        shifted.groupby(q["driverId"]).expanding().mean().reset_index(level=0, drop=True)
    )
    return q[["raceId", "driverId", "driver_career_avg_quali_pos"]]


def rolling_pit_form(pit_stops: pd.DataFrame, races: pd.DataFrame) -> pd.DataFrame:
    """Prior-race expanding average pit-stop duration per driver."""
    per_race = (
        pit_stops.groupby(["raceId", "driverId"], as_index=False)
        .agg(avg_pit_ms=("milliseconds", "mean"))
        .merge(races[["raceId", "year", "round"]], on="raceId", how="left")
        .sort_values(["driverId", "year", "round", "raceId"])
        .reset_index(drop=True)
    )
    shifted_ms = per_race.groupby("driverId")["avg_pit_ms"].shift(1)
    per_race["driver_prior_avg_pit_ms"] = (
        shifted_ms.groupby(per_race["driverId"]).expanding().mean().reset_index(level=0, drop=True)
    )
    return per_race[["raceId", "driverId", "driver_prior_avg_pit_ms"]]


def build_base_from_raw(
    data_dir: Path = DATA_DIR, output_path: Path = FEATURES_PATH
) -> pd.DataFrame:
    """Build leakage-free base features.csv from raw Ergast CSV tables."""
    d = load_raw(data_dir)
    races, results = d["races"], d["results"]
    classified_ids = _classified_status_ids(d["status"])

    df = results.merge(races[["raceId", "year", "round", "date", "circuitId"]], on="raceId", how="left")
    df = df.merge(
        d["circuits"][["circuitId", "name", "country"]],
        on="circuitId",
        how="left",
        suffixes=("", "_circuit"),
    )
    df = df.merge(
        d["drivers"][["driverId", "driverRef", "forename", "surname", "dob"]],
        on="driverId",
        how="left",
    )
    df = df.merge(
        d["constructors"][["constructorId", "constructorRef", "name"]],
        on="constructorId",
        how="left",
        suffixes=("", "_constructor"),
    )

    q = d["qualifying"][["raceId", "driverId", "q1", "q2", "q3"]].copy()
    for col in ("q1", "q2", "q3"):
        q[f"{col}_sec"] = q[col].apply(time_to_seconds)
    df = df.merge(q[["raceId", "driverId", "q1_sec", "q2_sec", "q3_sec"]], on=["raceId", "driverId"], how="left")

    ds = shift_standings_to_prior_race(d["driver_standings"], races, "driverId")
    cs = shift_standings_to_prior_race(d["constructor_standings"], races, "constructorId")
    df = df.merge(ds, on=["raceId", "driverId"], how="left")
    df = df.merge(cs, on=["raceId", "constructorId"], how="left")

    df = df.merge(rolling_driver_form(results, races, classified_ids), on=["raceId", "driverId"], how="left")
    df = df.merge(rolling_constructor_form(results, races), on=["raceId", "constructorId"], how="left")
    df = df.merge(rolling_driver_quali_form(d["qualifying"], races), on=["raceId", "driverId"], how="left")
    df = df.merge(rolling_pit_form(d["pit_stops"], races), on=["raceId", "driverId"], how="left")

    df["dob"] = pd.to_datetime(df["dob"], errors="coerce")
    df["driver_age"] = (df["date"] - df["dob"]).dt.days / 365.25
    df["grid"] = pd.to_numeric(df["grid"], errors="coerce")
    df["positionOrder"] = pd.to_numeric(df["positionOrder"], errors="coerce")
    df["points"] = pd.to_numeric(df["points"], errors="coerce")
    df["podium"] = (df["positionOrder"] <= 3).astype(int)
    df["win"] = (df["positionOrder"] == 1).astype(int)

    df = df.rename(
        columns={
            "prior_points_x": "driver_prior_points",
            "prior_position_x": "driver_prior_standing",
            "prior_wins_x": "driver_prior_wins",
            "prior_points_y": "constructor_prior_points",
            "prior_position_y": "constructor_prior_standing",
            "prior_wins_y": "constructor_prior_wins",
        }
    )

    fill_zero = {
        "driver_prior_points": 0.0,
        "driver_prior_wins": 0.0,
        "constructor_prior_points": 0.0,
        "constructor_prior_wins": 0.0,
        "driver_recent5_avg_points": 0.0,
        "driver_career_dnf_rate": 0.0,
        "driver_races_so_far": 0,
    }
    df = df.fillna(fill_zero)

    keep_cols = [
        "raceId", "driverId", "constructorId", "circuitId", "year", "round", "date",
        "driverRef", "surname", "constructorRef", "name_constructor", "country",
        "grid", "q1_sec", "q2_sec", "q3_sec",
        "driver_prior_points", "driver_prior_standing", "driver_prior_wins",
        "constructor_prior_points", "constructor_prior_standing", "constructor_prior_wins",
        "driver_career_avg_finish", "driver_recent5_avg_finish", "driver_recent5_avg_points",
        "driver_career_dnf_rate", "driver_races_so_far",
        "constructor_career_avg_finish", "constructor_recent5_avg_finish",
        "driver_career_avg_quali_pos", "driver_prior_avg_pit_ms", "driver_age",
        "positionOrder", "points", "podium", "win",
    ]
    df = df[keep_cols].sort_values(["year", "round", "raceId", "driverId"]).reset_index(drop=True)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def add_within_race_features(df: pd.DataFrame, group_col: str = "raceId") -> pd.DataFrame:
    """Compute within-race relative qualifying, teammate, ranking, and z-score features.

    Shared identically between training (`enrich_features`) and live inference (`predict_race`)
    to prevent train/serving skew.
    """
    out = df.copy()

    # Qualifying pace relative to session fastest
    if {"q1_sec", "q2_sec", "q3_sec"}.issubset(out.columns):
        out["q_best_sec"] = out[["q1_sec", "q2_sec", "q3_sec"]].min(axis=1)
    elif {"q1_sec", "q2_sec"}.issubset(out.columns):
        out["q_best_sec"] = out[["q1_sec", "q2_sec"]].min(axis=1)
    else:
        out["q_best_sec"] = np.nan

    q1_min = out.groupby(group_col)["q1_sec"].transform("min")
    q2_min = out.groupby(group_col)["q2_sec"].transform("min")
    qb_min = out.groupby(group_col)["q_best_sec"].transform("min")

    out["q1_gap_pct"] = np.where(q1_min > 0, (out["q1_sec"] - q1_min) / q1_min, np.nan)
    out["q2_gap_pct"] = np.where(q2_min > 0, (out["q2_sec"] - q2_min) / q2_min, np.nan)
    out["q_best_gap_pct"] = np.where(qb_min > 0, (out["q_best_sec"] - qb_min) / qb_min, np.nan)
    out["q2_minus_q1"] = out["q2_sec"] - out["q1_sec"]
    out["q2_over_q1"] = np.where(out["q1_sec"] > 0, out["q2_sec"] / out["q1_sec"], np.nan)
    out["made_q2"] = out["q2_sec"].notna().astype(int)
    out["made_q3"] = out["q3_sec"].notna().astype(int) if "q3_sec" in out.columns else 0
    out["q1_rank"] = out.groupby(group_col)["q1_sec"].rank(method="min")
    out["q2_rank"] = out.groupby(group_col)["q2_sec"].rank(method="min")

    # Teammate grid & quali within the same race
    t_cnt = out.groupby([group_col, "constructorId"])["driverId"].transform("count")
    t_grid_sum = out.groupby([group_col, "constructorId"])["grid_clean"].transform("sum")
    out["teammate_grid_clean"] = np.where(
        (t_cnt > 1) & out["grid_clean"].notna(),
        (t_grid_sum - out["grid_clean"]) / (t_cnt - 1),
        np.nan,
    )
    out["grid_vs_teammate"] = out["grid_clean"] - out["teammate_grid_clean"]

    t_qgap_sum = out.groupby([group_col, "constructorId"])["q_best_gap_pct"].transform("sum")
    t_qgap_cnt = out.groupby([group_col, "constructorId"])["q_best_gap_pct"].transform("count")
    out["teammate_q_gap_pct"] = np.where(
        (t_qgap_cnt > 1) & out["q_best_gap_pct"].notna(),
        (t_qgap_sum - out["q_best_gap_pct"]) / (t_qgap_cnt - 1),
        np.nan,
    )

    # Interactions with track overtaking difficulty & form
    out["grid_x_cir_corr"] = out["grid_pct"] * out["cir_prior_grid_corr"].fillna(0.65)
    out["grid_minus_con_ewma"] = out["grid_pct"] - out["con_ewma_pos_pct"]
    out["grid_minus_drv_ewma"] = out["grid_pct"] - out["drv_ewma_pos_pct"]
    out["drv_minus_con_form"] = out["drv_ewma_pos_pct"] - out["con_ewma_pos_pct"]

    # Pre-race relative standings/form ranks within the race
    out["drv_form_rank"] = out.groupby(group_col)["drv_ewma_pos_pct"].rank(method="min")
    out["con_form_rank"] = out.groupby(group_col)["con_ewma_pos_pct"].rank(method="min")
    out["drv_pts_rank"] = out.groupby(group_col)["driver_prior_points"].rank(ascending=False, method="min")
    out["con_pts_rank"] = out.groupby(group_col)["constructor_prior_points"].rank(ascending=False, method="min")
    out["combined_ewma_pos_pct"] = (
        0.45 * out["drv_ewma_pos_pct"].fillna(0.5) + 0.55 * out["con_ewma_pos_pct"].fillna(0.5)
    )

    for col in ("drv_ewma_pos_pct", "con_ewma_pos_pct", "combined_ewma_pos_pct", "q_best_gap_pct"):
        mu = out.groupby(group_col)[col].transform("mean")
        sd = out.groupby(group_col)[col].transform("std").replace(0, np.nan)
        out[f"{col}_z"] = ((out[col] - mu) / sd).fillna(0.0)

    return out


def _prepare_base_clean(df: pd.DataFrame, circuits: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Normalize raw columns, merge circuit altitude, and sanitize zero-encoded fields."""
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out = out.sort_values(["year", "round", "raceId", "driverId"]).reset_index(drop=True)

    if circuits is not None and "alt" not in out.columns:
        c_cols = circuits[["circuitId", "lat", "lng", "alt"]].copy()
        c_cols["alt"] = pd.to_numeric(c_cols["alt"], errors="coerce")
        out = out.merge(c_cols, on="circuitId", how="left")
    elif "alt" not in out.columns:
        out["lat"] = np.nan
        out["lng"] = np.nan
        out["alt"] = np.nan

    out["field_size"] = out.groupby("raceId")["driverId"].transform("count")
    out["is_pit_lane_start"] = ((out["grid"] == 0) | out["grid"].isna()).astype(int)
    out["grid_clean"] = np.where(
        (out["grid"] == 0) | out["grid"].isna(), out["field_size"] + 1, out["grid"]
    )
    out["grid_pct"] = (out["grid_clean"] - 1.0) / np.maximum(out["field_size"] - 1.0, 1.0)

    out["is_season_opener"] = (out["round"] == 1).astype(int)
    out["driver_prior_standing_clean"] = np.where(
        out["driver_prior_standing"] == 0, np.nan, out["driver_prior_standing"]
    )
    out["constructor_prior_standing_clean"] = np.where(
        out["constructor_prior_standing"] == 0, np.nan, out["constructor_prior_standing"]
    )

    out["points_scale"] = out["year"].astype(int).map(season_max_points)
    out["points_norm"] = out["points"] / out["points_scale"]
    out["points_modern"] = out["points_norm"] * 25.0
    out["finish_pct"] = (out["positionOrder"] - 1.0) / np.maximum(out["field_size"] - 1.0, 1.0)
    out["grid_delta"] = out["grid_clean"] - out["positionOrder"]

    rounds_elapsed = np.maximum(out["round"] - 1.0, 1.0)
    out["driver_prior_points_norm"] = out["driver_prior_points"] / (out["points_scale"] * rounds_elapsed)
    out["constructor_prior_points_norm"] = out["constructor_prior_points"] / (
        2.0 * out["points_scale"] * rounds_elapsed
    )
    return out


def enrich_features(
    df: pd.DataFrame, circuits: Optional[pd.DataFrame] = None
) -> pd.DataFrame:
    """Compute full set of leakage-free historical, teammate, circuit, and relative features."""
    out = _prepare_base_clean(df, circuits=circuits)

    # 1. Driver strict prior-race rolling/EWMA features
    out = out.sort_values(["driverId", "year", "round", "raceId"]).reset_index(drop=True)
    g = out.groupby("driverId", group_keys=False)

    s_pos = g["positionOrder"].shift(1)
    s_pos_pct = g["finish_pct"].shift(1)
    s_pts_norm = g["points_norm"].shift(1)
    s_pod = g["podium"].shift(1)
    s_win = g["win"].shift(1)
    s_grid = g["grid_clean"].shift(1)
    s_grid_pct = g["grid_pct"].shift(1)
    s_delta = g["grid_delta"].shift(1)

    out["drv_races"] = g.cumcount()
    out["drv_days_since_last"] = (out["date"] - g["date"].shift(1)).dt.days
    out["drv_ewma_pos"] = s_pos.groupby(out["driverId"]).transform(lambda s: s.ewm(halflife=5, min_periods=1).mean())
    out["drv_ewma_pos_pct"] = s_pos_pct.groupby(out["driverId"]).transform(lambda s: s.ewm(halflife=5, min_periods=1).mean())
    out["drv_recent3_pos"] = s_pos.groupby(out["driverId"]).transform(lambda s: s.rolling(3, min_periods=1).mean())
    out["drv_recent10_pos"] = s_pos.groupby(out["driverId"]).transform(lambda s: s.rolling(10, min_periods=1).mean())
    out["drv_ewma_pts_norm"] = s_pts_norm.groupby(out["driverId"]).transform(lambda s: s.ewm(halflife=5, min_periods=1).mean())
    out["drv_recent5_pod_rate"] = s_pod.groupby(out["driverId"]).transform(lambda s: s.rolling(5, min_periods=1).mean())
    out["drv_recent10_pod_rate"] = s_pod.groupby(out["driverId"]).transform(lambda s: s.rolling(10, min_periods=1).mean())
    out["drv_career_pod_rate"] = s_pod.groupby(out["driverId"]).transform(lambda s: s.expanding(min_periods=1).mean())
    out["drv_recent10_win_rate"] = s_win.groupby(out["driverId"]).transform(lambda s: s.rolling(10, min_periods=1).mean())
    out["drv_career_win_rate"] = s_win.groupby(out["driverId"]).transform(lambda s: s.expanding(min_periods=1).mean())
    out["drv_ewma_grid_pct"] = s_grid_pct.groupby(out["driverId"]).transform(lambda s: s.ewm(halflife=5, min_periods=1).mean())
    out["drv_recent5_grid"] = s_grid.groupby(out["driverId"]).transform(lambda s: s.rolling(5, min_periods=1).mean())
    out["drv_recent10_grid_delta"] = s_delta.groupby(out["driverId"]).transform(lambda s: s.rolling(10, min_periods=1).mean())

    gs = out.groupby(["driverId", "year"], group_keys=False)
    out["drv_season_avg_pos_pct"] = (
        gs["finish_pct"].shift(1).groupby([out["driverId"], out["year"]]).transform(lambda s: s.expanding(min_periods=1).mean())
    )
    out["drv_season_avg_grid_pct"] = (
        gs["grid_pct"].shift(1).groupby([out["driverId"], out["year"]]).transform(lambda s: s.expanding(min_periods=1).mean())
    )

    # 2. Constructor race-level (leakage-free!) features
    c_race = (
        out.groupby(["raceId", "constructorId", "year", "round", "date"], as_index=False)
        .agg(
            c_mean_pos_pct=("finish_pct", "mean"),
            c_best_pos_pct=("finish_pct", "min"),
            c_mean_grid_pct=("grid_pct", "mean"),
            c_best_grid_pct=("grid_pct", "min"),
            c_pts_norm=("points_norm", "sum"),
            c_pods=("podium", "sum"),
            c_wins=("win", "sum"),
            c_cars=("driverId", "count"),
        )
        .sort_values(["constructorId", "year", "round", "raceId"])
        .reset_index(drop=True)
    )
    gc = c_race.groupby("constructorId", group_keys=False)
    c_race["con_races"] = gc.cumcount()
    c_race["con_ewma_pos_pct"] = gc["c_mean_pos_pct"].shift(1).groupby(c_race["constructorId"]).transform(lambda s: s.ewm(halflife=5, min_periods=1).mean())
    c_race["con_ewma_best_pos_pct"] = gc["c_best_pos_pct"].shift(1).groupby(c_race["constructorId"]).transform(lambda s: s.ewm(halflife=5, min_periods=1).mean())
    c_race["con_recent3_pos_pct"] = gc["c_mean_pos_pct"].shift(1).groupby(c_race["constructorId"]).transform(lambda s: s.rolling(3, min_periods=1).mean())
    c_race["con_recent10_pos_pct"] = gc["c_mean_pos_pct"].shift(1).groupby(c_race["constructorId"]).transform(lambda s: s.rolling(10, min_periods=1).mean())
    c_race["con_ewma_grid_pct"] = gc["c_mean_grid_pct"].shift(1).groupby(c_race["constructorId"]).transform(lambda s: s.ewm(halflife=5, min_periods=1).mean())
    c_race["con_ewma_best_grid_pct"] = gc["c_best_grid_pct"].shift(1).groupby(c_race["constructorId"]).transform(lambda s: s.ewm(halflife=5, min_periods=1).mean())
    c_race["con_ewma_pts_norm"] = gc["c_pts_norm"].shift(1).groupby(c_race["constructorId"]).transform(lambda s: s.ewm(halflife=5, min_periods=1).mean())
    c_race["con_recent10_pod_rate"] = (
        (gc["c_pods"].shift(1) / gc["c_cars"].shift(1)).groupby(c_race["constructorId"]).transform(lambda s: s.rolling(10, min_periods=1).mean())
    )
    c_race["con_recent10_win_rate"] = gc["c_wins"].shift(1).groupby(c_race["constructorId"]).transform(lambda s: s.rolling(10, min_periods=1).mean())

    c_race["con_season_pos_pct"] = (
        c_race.groupby(["constructorId", "year"])["c_mean_pos_pct"]
        .shift(1)
        .groupby([c_race["constructorId"], c_race["year"]])
        .transform(lambda s: s.expanding(min_periods=1).mean())
    )
    c_race["con_season_grid_pct"] = (
        c_race.groupby(["constructorId", "year"])["c_mean_grid_pct"]
        .shift(1)
        .groupby([c_race["constructorId"], c_race["year"]])
        .transform(lambda s: s.expanding(min_periods=1).mean())
    )
    con_cols = [
        "raceId", "constructorId", "con_races",
        "con_ewma_pos_pct", "con_ewma_best_pos_pct", "con_recent3_pos_pct", "con_recent10_pos_pct",
        "con_ewma_grid_pct", "con_ewma_best_grid_pct", "con_ewma_pts_norm",
        "con_recent10_pod_rate", "con_recent10_win_rate",
        "con_season_pos_pct", "con_season_grid_pct",
    ]
    out = out.merge(c_race[con_cols], on=["raceId", "constructorId"], how="left")

    # 3. Teammate relative performance (prior races only)
    t_sum_pos = out.groupby(["raceId", "constructorId"])["finish_pct"].transform("sum")
    t_sum_grid = out.groupby(["raceId", "constructorId"])["grid_pct"].transform("sum")
    t_cnt = out.groupby(["raceId", "constructorId"])["driverId"].transform("count")

    other_pos = np.where(t_cnt > 1, (t_sum_pos - out["finish_pct"]) / (t_cnt - 1), np.nan)
    other_grid = np.where(t_cnt > 1, (t_sum_grid - out["grid_pct"]) / (t_cnt - 1), np.nan)
    out["_tm_pos_delta"] = out["finish_pct"] - other_pos
    out["_tm_grid_delta"] = out["grid_pct"] - other_grid

    out = out.sort_values(["driverId", "year", "round", "raceId"]).reset_index(drop=True)
    out["drv_tm_pos_delta_ewma"] = (
        out.groupby("driverId")["_tm_pos_delta"].shift(1).groupby(out["driverId"]).transform(lambda s: s.ewm(halflife=8, min_periods=1).mean())
    )
    out["drv_tm_grid_delta_ewma"] = (
        out.groupby("driverId")["_tm_grid_delta"].shift(1).groupby(out["driverId"]).transform(lambda s: s.ewm(halflife=8, min_periods=1).mean())
    )
    out = out.drop(columns=["_tm_pos_delta", "_tm_grid_delta"])

    # 4. Driver-at-circuit & Constructor-at-circuit (prior races only)
    out = out.sort_values(["driverId", "circuitId", "year", "round", "raceId"]).reset_index(drop=True)
    gdc = out.groupby(["driverId", "circuitId"], group_keys=False)
    out["drv_cir_races"] = gdc.cumcount()
    out["drv_cir_avg_pos_pct"] = (
        gdc["finish_pct"].shift(1).groupby([out["driverId"], out["circuitId"]]).transform(lambda s: s.expanding(min_periods=1).mean())
    )
    out["drv_cir_avg_grid_pct"] = (
        gdc["grid_pct"].shift(1).groupby([out["driverId"], out["circuitId"]]).transform(lambda s: s.expanding(min_periods=1).mean())
    )

    cc_race = (
        out.groupby(["raceId", "constructorId", "circuitId", "year", "round"], as_index=False)
        .agg(cc_pos_pct=("finish_pct", "mean"))
        .sort_values(["constructorId", "circuitId", "year", "round", "raceId"])
        .reset_index(drop=True)
    )
    cc_race["con_cir_avg_pos_pct"] = (
        cc_race.groupby(["constructorId", "circuitId"])["cc_pos_pct"]
        .shift(1)
        .groupby([cc_race["constructorId"], cc_race["circuitId"]])
        .transform(lambda s: s.expanding(min_periods=1).mean())
    )
    out = out.merge(cc_race[["raceId", "constructorId", "con_cir_avg_pos_pct"]], on=["raceId", "constructorId"], how="left")

    # 5. Circuit historical stats (prior races only)
    cir_race = (
        out.groupby(["raceId", "circuitId", "year", "round"], as_index=False)
        .agg(
            cir_q3_med=("q3_sec", "median"),
            cir_grid_pos_corr=(
                "grid_clean",
                lambda s: s.corr(out.loc[s.index, "positionOrder"], method="spearman"),
            ),
        )
        .sort_values(["circuitId", "year", "round", "raceId"])
        .reset_index(drop=True)
    )
    cir_race["cir_prior_q3_med"] = (
        cir_race.groupby("circuitId")["cir_q3_med"].shift(1).groupby(cir_race["circuitId"]).transform(lambda s: s.ewm(halflife=3, min_periods=1).mean())
    )
    cir_race["cir_prior_grid_corr"] = (
        cir_race.groupby("circuitId")["cir_grid_pos_corr"].shift(1).groupby(cir_race["circuitId"]).transform(lambda s: s.expanding(min_periods=1).mean())
    )
    out = out.merge(cir_race[["raceId", "cir_prior_q3_med", "cir_prior_grid_corr"]], on="raceId", how="left")

    # 6. Within-race relative features
    out = out.sort_values(["year", "round", "raceId", "driverId"]).reset_index(drop=True)
    out = add_within_race_features(out, group_col="raceId")
    return out


def compute_post_last_race_states(
    raw_df: pd.DataFrame,
    circuits: pd.DataFrame,
    target_year: Optional[int] = None,
    target_round: Optional[int] = None,
    target_date: Optional[str | pd.Timestamp] = None,
) -> dict:
    """Compute unshifted (up-to-and-including last recorded race) driver, constructor,
    and circuit state dictionaries for predicting a future race.

    Fixes two critical bugs from the legacy script:
      1. Driver state includes their latest recorded race (not shifted before it).
      2. Constructor state is keyed by constructorId independently of driverId.
    """
    base = _prepare_base_clean(raw_df, circuits=circuits)
    max_year = int(base["year"].max())
    max_date = pd.to_datetime(base["date"]).max()

    if target_year is None:
        target_year = max_year + 1
    if target_round is None:
        if target_year > max_year:
            target_round = 1
        else:
            last_r = int(base.loc[base["year"] == target_year, "round"].max())
            target_round = last_r + 1
    if target_date is None:
        target_ts = max_date + pd.Timedelta(days=90 if target_year > max_year else 14)
    else:
        target_ts = pd.to_datetime(target_date)

    # Compute teammate deltas on full history (unshifted)
    t_sum_pos = base.groupby(["raceId", "constructorId"])["finish_pct"].transform("sum")
    t_sum_grid = base.groupby(["raceId", "constructorId"])["grid_pct"].transform("sum")
    t_cnt = base.groupby(["raceId", "constructorId"])["driverId"].transform("count")
    base["_tm_pos_delta"] = base["finish_pct"] - np.where(t_cnt > 1, (t_sum_pos - base["finish_pct"]) / (t_cnt - 1), np.nan)
    base["_tm_grid_delta"] = base["grid_pct"] - np.where(t_cnt > 1, (t_sum_grid - base["grid_pct"]) / (t_cnt - 1), np.nan)

    # Driver states (inclusive of their latest race)
    driver_states: dict[int, dict] = {}
    for drv_id, grp in base.sort_values(["year", "round", "raceId"]).groupby("driverId"):
        pos = grp["positionOrder"]
        pos_pct = grp["finish_pct"]
        pts_norm = grp["points_norm"]
        pod = grp["podium"]
        win = grp["win"]
        grd = grp["grid_clean"]
        grd_pct = grp["grid_pct"]
        delta = grp["grid_delta"]

        last_row = grp.iloc[-1]
        same_season = int(last_row["year"]) == int(target_year) and int(target_round) > 1
        if same_season:
            yr_grp = grp[grp["year"] == target_year]
            season_pos_pct = float(yr_grp["finish_pct"].mean())
            season_grid_pct = float(yr_grp["grid_pct"].mean())
            prior_pts = float(last_row["driver_prior_points"] + last_row["points"])
            prior_wins = float(last_row["driver_prior_wins"] + last_row["win"])
            prior_pts_norm = prior_pts / (season_max_points(target_year) * max(target_round - 1, 1))
        else:
            season_pos_pct = np.nan
            season_grid_pct = np.nan
            prior_pts = 0.0
            prior_wins = 0.0
            prior_pts_norm = 0.0

        # Estimate post-last-race DNF rate safely
        n_races = len(grp)
        prev_dnf = float(last_row["driver_career_dnf_rate"]) if pd.notna(last_row["driver_career_dnf_rate"]) else 0.0
        prev_cnt = float(last_row["driver_races_so_far"]) if pd.notna(last_row["driver_races_so_far"]) else max(n_races - 1, 0)
        last_dnf_est = 1.0 if (pd.notna(last_row["points"]) and last_row["positionOrder"] >= 16 and last_row["points"] == 0) else 0.0
        dnf_rate = (prev_dnf * prev_cnt + last_dnf_est) / max(prev_cnt + 1.0, 1.0)

        days_since = (target_ts - last_row["date"]).days if pd.notna(last_row["date"]) else np.nan
        tm_pos_s = grp["_tm_pos_delta"].dropna()
        tm_grd_s = grp["_tm_grid_delta"].dropna()

        driver_states[int(drv_id)] = {
            "drv_races": int(n_races),
            "drv_days_since_last": float(days_since) if pd.notna(days_since) else np.nan,
            "drv_ewma_pos": float(pos.ewm(halflife=5, min_periods=1).mean().iloc[-1]),
            "drv_ewma_pos_pct": float(pos_pct.ewm(halflife=5, min_periods=1).mean().iloc[-1]),
            "drv_recent3_pos": float(pos.tail(3).mean()),
            "drv_recent10_pos": float(pos.tail(10).mean()),
            "drv_ewma_pts_norm": float(pts_norm.ewm(halflife=5, min_periods=1).mean().iloc[-1]),
            "drv_recent5_pod_rate": float(pod.tail(5).mean()),
            "drv_recent10_pod_rate": float(pod.tail(10).mean()),
            "drv_career_pod_rate": float(pod.mean()),
            "drv_recent10_win_rate": float(win.tail(10).mean()),
            "drv_career_win_rate": float(win.mean()),
            "drv_ewma_grid_pct": float(grd_pct.ewm(halflife=5, min_periods=1).mean().iloc[-1]),
            "drv_recent5_grid": float(grd.tail(5).mean()),
            "drv_recent10_grid_delta": float(delta.tail(10).mean()),
            "driver_career_dnf_rate": float(dnf_rate),
            "driver_prior_avg_pit_ms": float(last_row["driver_prior_avg_pit_ms"]) if pd.notna(last_row["driver_prior_avg_pit_ms"]) else np.nan,
            "drv_season_avg_pos_pct": season_pos_pct,
            "drv_season_avg_grid_pct": season_grid_pct,
            "drv_tm_pos_delta_ewma": float(tm_pos_s.ewm(halflife=8, min_periods=1).mean().iloc[-1]) if len(tm_pos_s) else np.nan,
            "drv_tm_grid_delta_ewma": float(tm_grd_s.ewm(halflife=8, min_periods=1).mean().iloc[-1]) if len(tm_grd_s) else np.nan,
            "driver_prior_points": prior_pts,
            "driver_prior_points_norm": prior_pts_norm,
            "driver_prior_wins": prior_wins,
            "driver_prior_standing_clean": np.nan,  # filled below if same_season
        }

    # If mid-season, rank drivers by current cumulative season points
    if int(target_year) <= max_year and int(target_round) > 1:
        yr_drivers = [did for did, st in driver_states.items() if did in set(base.loc[base["year"] == target_year, "driverId"])]
        yr_drivers_sorted = sorted(yr_drivers, key=lambda did: (-driver_states[did]["driver_prior_points"], -driver_states[did]["driver_prior_wins"]))
        for rank, did in enumerate(yr_drivers_sorted, start=1):
            driver_states[did]["driver_prior_standing_clean"] = float(rank)

    # Constructor race-level states (inclusive of latest race, independent of driver)
    c_race = (
        base.groupby(["raceId", "constructorId", "year", "round", "date"], as_index=False)
        .agg(
            c_mean_pos_pct=("finish_pct", "mean"),
            c_best_pos_pct=("finish_pct", "min"),
            c_mean_grid_pct=("grid_pct", "mean"),
            c_best_grid_pct=("grid_pct", "min"),
            c_pts_norm=("points_norm", "sum"),
            c_pts=("points", "sum"),
            c_pods=("podium", "sum"),
            c_wins=("win", "sum"),
            c_cars=("driverId", "count"),
            c_prior_pts=("constructor_prior_points", "max"),
            c_prior_wins=("constructor_prior_wins", "max"),
        )
        .sort_values(["constructorId", "year", "round", "raceId"])
        .reset_index(drop=True)
    )
    constructor_states: dict[int, dict] = {}
    for con_id, grp in c_race.groupby("constructorId"):
        last_row = grp.iloc[-1]
        same_season = int(last_row["year"]) == int(target_year) and int(target_round) > 1
        if same_season:
            yr_grp = grp[grp["year"] == target_year]
            con_season_pos = float(yr_grp["c_mean_pos_pct"].mean())
            con_season_grid = float(yr_grp["c_mean_grid_pct"].mean())
            prior_pts = float(last_row["c_prior_pts"] + last_row["c_pts"])
            prior_wins = float(last_row["c_prior_wins"] + last_row["c_wins"])
            prior_pts_norm = prior_pts / (2.0 * season_max_points(target_year) * max(target_round - 1, 1))
        else:
            con_season_pos = np.nan
            con_season_grid = np.nan
            prior_pts = 0.0
            prior_wins = 0.0
            prior_pts_norm = 0.0

        constructor_states[int(con_id)] = {
            "con_races": int(len(grp)),
            "con_ewma_pos_pct": float(grp["c_mean_pos_pct"].ewm(halflife=5, min_periods=1).mean().iloc[-1]),
            "con_ewma_best_pos_pct": float(grp["c_best_pos_pct"].ewm(halflife=5, min_periods=1).mean().iloc[-1]),
            "con_recent3_pos_pct": float(grp["c_mean_pos_pct"].tail(3).mean()),
            "con_recent10_pos_pct": float(grp["c_mean_pos_pct"].tail(10).mean()),
            "con_ewma_grid_pct": float(grp["c_mean_grid_pct"].ewm(halflife=5, min_periods=1).mean().iloc[-1]),
            "con_ewma_best_grid_pct": float(grp["c_best_grid_pct"].ewm(halflife=5, min_periods=1).mean().iloc[-1]),
            "con_ewma_pts_norm": float(grp["c_pts_norm"].ewm(halflife=5, min_periods=1).mean().iloc[-1]),
            "con_recent10_pod_rate": float((grp["c_pods"] / grp["c_cars"]).tail(10).mean()),
            "con_recent10_win_rate": float(grp["c_wins"].tail(10).mean()),
            "con_season_pos_pct": con_season_pos,
            "con_season_grid_pct": con_season_grid,
            "constructor_prior_points": prior_pts,
            "constructor_prior_points_norm": prior_pts_norm,
            "constructor_prior_wins": prior_wins,
            "constructor_prior_standing_clean": np.nan,
        }

    if int(target_year) <= max_year and int(target_round) > 1:
        yr_cons = [cid for cid in constructor_states if cid in set(base.loc[base["year"] == target_year, "constructorId"])]
        yr_cons_sorted = sorted(yr_cons, key=lambda cid: (-constructor_states[cid]["constructor_prior_points"], -constructor_states[cid]["constructor_prior_wins"]))
        for rank, cid in enumerate(yr_cons_sorted, start=1):
            constructor_states[cid]["constructor_prior_standing_clean"] = float(rank)

    # Driver-at-circuit and Constructor-at-circuit states
    drv_cir_states: dict[tuple[int, int], dict] = {}
    for (did, cir_id), grp in base.groupby(["driverId", "circuitId"]):
        drv_cir_states[(int(did), int(cir_id))] = {
            "drv_cir_races": int(len(grp)),
            "drv_cir_avg_pos_pct": float(grp["finish_pct"].mean()),
            "drv_cir_avg_grid_pct": float(grp["grid_pct"].mean()),
        }

    con_cir_states: dict[tuple[int, int], dict] = {}
    for (cid, cir_id), grp in base.groupby(["constructorId", "circuitId"]):
        con_cir_states[(int(cid), int(cir_id))] = {
            "con_cir_avg_pos_pct": float(grp["finish_pct"].mean()),
        }

    # Circuit historical states
    cir_race = (
        base.groupby(["raceId", "circuitId", "year", "round"], as_index=False)
        .agg(
            cir_q3_med=("q3_sec", "median"),
            cir_grid_pos_corr=(
                "grid_clean",
                lambda s: s.corr(base.loc[s.index, "positionOrder"], method="spearman"),
            ),
        )
        .sort_values(["circuitId", "year", "round", "raceId"])
    )
    circuit_states: dict[int, dict] = {}
    for cir_id, grp in cir_race.groupby("circuitId"):
        q3_s = grp["cir_q3_med"].dropna()
        corr_s = grp["cir_grid_pos_corr"].dropna()
        circuit_states[int(cir_id)] = {
            "cir_prior_q3_med": float(q3_s.ewm(halflife=3, min_periods=1).mean().iloc[-1]) if len(q3_s) else np.nan,
            "cir_prior_grid_corr": float(corr_s.mean()) if len(corr_s) else 0.65,
        }

    return {
        "target_year": int(target_year),
        "target_round": int(target_round),
        "target_date": target_ts,
        "driver_states": driver_states,
        "constructor_states": constructor_states,
        "drv_cir_states": drv_cir_states,
        "con_cir_states": con_cir_states,
        "circuit_states": circuit_states,
    }


def main():
    parser = argparse.ArgumentParser(description="Build base features.csv from raw Ergast CSVs.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output", type=Path, default=resolve_features_path())
    args = parser.parse_args()
    df = build_base_from_raw(args.data_dir, args.output)
    print(f"Built {len(df):,} rows x {df.shape[1]} cols -> {args.output}")


if __name__ == "__main__":
    main()
