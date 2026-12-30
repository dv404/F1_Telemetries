"""Future-race prediction CLI and library API (Pre-Qualifying & Post-Qualifying)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd

from .config import (
    DATA_DIR,
    MODELS_DIR,
    PRE_QUALI_MODELS_DIR,
    resolve_features_path,
    season_max_points,
)
from .features import add_within_race_features, compute_post_last_race_states


def load_models(mode: str = "post_qualifying") -> dict:
    """Load either the post-qualifying or pre-qualifying model bundle."""
    base_dir = MODELS_DIR if mode == "post_qualifying" else PRE_QUALI_MODELS_DIR
    names = ["finish_position", "points", "podium", "win"]
    if mode == "pre_qualifying":
        names.append("grid_position")
    bundle = {n: joblib.load(base_dir / f"{n}.joblib") for n in names}
    bundle["quali_q3"] = joblib.load(MODELS_DIR / "quali_q3.joblib")
    return bundle


def load_reference_data(data_dir: Path = DATA_DIR):
    features = pd.read_csv(resolve_features_path())
    drivers = pd.read_csv(Path(data_dir) / "drivers.csv")
    constructors = pd.read_csv(Path(data_dir) / "constructors.csv")
    circuits = pd.read_csv(Path(data_dir) / "circuits.csv")
    return features, drivers, constructors, circuits


def _lookup_id(
    df: pd.DataFrame,
    id_col: str,
    name_cols: list[str],
    query: str,
    recency_features: Optional[pd.DataFrame] = None,
) -> int:
    """Resolve an entity ID case-insensitively with recency tie-breaking."""
    q = query.strip().lower()

    def resolve(hits: pd.DataFrame) -> int:
        if len(hits) == 1:
            return int(hits.iloc[0][id_col])
        if recency_features is not None and id_col in recency_features.columns:
            ids = hits[id_col].tolist()
            rec = recency_features[recency_features[id_col].isin(ids)].groupby(id_col)["year"].max()
            if len(rec):
                # If multiple share the latest year, prefer highest id (newest entry)
                max_yr = rec.max()
                top_ids = rec[rec == max_yr].index.tolist()
                return int(max(top_ids))
        return int(hits.iloc[-1][id_col])

    exact_idx = pd.Index([])
    if "forename" in df.columns and "surname" in df.columns:
        full_name = (df["forename"].astype(str) + " " + df["surname"].astype(str)).str.lower()
        exact_idx = exact_idx.union(df[full_name == q].index)
    for col in name_cols:
        if col in df.columns:
            exact_idx = exact_idx.union(df[df[col].astype(str).str.lower() == q].index)
    if len(exact_idx):
        return resolve(df.loc[exact_idx])

    sub_idx = pd.Index([])
    for col in name_cols:
        if col in df.columns:
            sub_idx = sub_idx.union(
                df[df[col].astype(str).str.lower().str.contains(q, regex=False, na=False)].index
            )
    if len(sub_idx):
        return resolve(df.loc[sub_idx])

    raise ValueError(f"Could not find '{query}' in columns {name_cols}")


def get_driver_id(drivers: pd.DataFrame, name: str, features: Optional[pd.DataFrame] = None) -> int:
    return _lookup_id(drivers, "driverId", ["driverRef", "surname", "code"], name, recency_features=features)


def get_constructor_id(
    constructors: pd.DataFrame, name: str, features: Optional[pd.DataFrame] = None
) -> int:
    return _lookup_id(
        constructors, "constructorId", ["constructorRef", "name"], name, recency_features=features
    )


def get_circuit_id(
    circuits: pd.DataFrame, name: str, features: Optional[pd.DataFrame] = None
) -> int:
    return _lookup_id(
        circuits, "circuitId", ["circuitRef", "name", "location", "country"], name, recency_features=features
    )


def _compute_driver_age(drivers: pd.DataFrame, driver_id: int, target_date: pd.Timestamp) -> float:
    row = drivers[drivers["driverId"] == driver_id]
    if len(row) and pd.notna(row.iloc[0].get("dob")):
        dob = pd.to_datetime(row.iloc[0]["dob"], errors="coerce")
        if pd.notna(dob):
            return float((target_date - dob).days / 365.25)
    return 24.0


def predict_race(
    entries: list[dict],
    circuit_name: str,
    target_year: Optional[int] = None,
    target_round: Optional[int] = None,
    target_date: Optional[str | pd.Timestamp] = None,
    allow_rookie: bool = True,
    models: Optional[dict] = None,
    features: Optional[pd.DataFrame] = None,
    drivers: Optional[pd.DataFrame] = None,
    constructors: Optional[pd.DataFrame] = None,
    circuits: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Predict finishing order, points, podium/win probabilities, and Q3/grid for a future race.

    Automatically selects:
      - `post_qualifying` mode when `grid` is provided on entries
      - `pre_qualifying` mode when `grid` is omitted (predicts expected grid too)
    """
    if not entries:
        raise ValueError("entries must be a non-empty list of driver/constructor dicts.")

    if features is None or drivers is None or constructors is None or circuits is None:
        features, drivers, constructors, circuits = load_reference_data()

    has_grid = any(e.get("grid") is not None for e in entries)
    mode = "post_qualifying" if has_grid else "pre_qualifying"
    if models is None:
        models = load_models(mode=mode)

    states = compute_post_last_race_states(
        features,
        circuits=circuits,
        target_year=target_year,
        target_round=target_round,
        target_date=target_date,
    )
    yr = states["target_year"]
    rnd = states["target_round"]
    t_date = states["target_date"]

    circuit_id = get_circuit_id(circuits, circuit_name, features=features)
    cir_row = circuits[circuits["circuitId"] == circuit_id].iloc[0]
    cir_alt = pd.to_numeric(cir_row.get("alt"), errors="coerce")
    cir_st = states["circuit_states"].get(circuit_id, {"cir_prior_q3_med": np.nan, "cir_prior_grid_corr": 0.65})

    max_grid_given = max((int(e["grid"]) for e in entries if e.get("grid") is not None), default=0)
    field_size = max(len(entries), max_grid_given, 20 if len(entries) < 16 else len(entries))

    rows: list[dict] = []
    next_rookie_id = -1
    for e in entries:
        try:
            driver_id = get_driver_id(drivers, e["driver"], features=features)
            driver_age = _compute_driver_age(drivers, driver_id, t_date)
        except ValueError:
            if not allow_rookie:
                raise
            driver_id = next_rookie_id
            next_rookie_id -= 1
            driver_age = 20.0

        constructor_id = get_constructor_id(constructors, e["constructor"], features=features)

        drv_st = states["driver_states"].get(driver_id, {})
        con_st = states["constructor_states"].get(constructor_id, {})
        dc_st = states["drv_cir_states"].get((driver_id, circuit_id), {})
        cc_st = states["con_cir_states"].get((constructor_id, circuit_id), {})

        raw_grid = e.get("grid")
        if raw_grid is None:
            is_pit_lane = 0
            grid_clean = np.nan
            grid_pct = np.nan
        elif int(raw_grid) == 0:
            is_pit_lane = 1
            grid_clean = float(field_size + 1)
            grid_pct = 1.0
        else:
            is_pit_lane = 0
            grid_clean = float(raw_grid)
            grid_pct = (grid_clean - 1.0) / max(field_size - 1.0, 1.0)

        q1 = e.get("q1_sec")
        q2 = e.get("q2_sec")
        q3 = e.get("q3_sec")
        has_q1_q2 = (q1 is not None and pd.notna(q1)) and (q2 is not None and pd.notna(q2))

        drv_prior_pts = float(e.get("prior_points", drv_st.get("driver_prior_points", 0.0)))
        drv_prior_wins = float(e.get("prior_wins", drv_st.get("driver_prior_wins", 0.0)))
        drv_prior_std = e.get("prior_standing", drv_st.get("driver_prior_standing_clean", np.nan))
        if drv_prior_std == 0:
            drv_prior_std = np.nan

        con_prior_pts = float(e.get("constructor_prior_points", con_st.get("constructor_prior_points", 0.0)))
        con_prior_wins = float(e.get("constructor_prior_wins", con_st.get("constructor_prior_wins", 0.0)))
        con_prior_std = e.get("constructor_prior_standing", con_st.get("constructor_prior_standing_clean", np.nan))
        if con_prior_std == 0:
            con_prior_std = np.nan

        rounds_elapsed = max(rnd - 1.0, 1.0)
        pts_scale = season_max_points(yr)

        rows.append(
            {
                "raceId": 999999,
                "driverId": driver_id,
                "constructorId": constructor_id,
                "circuitId": circuit_id,
                "driver_name": e["driver"],
                "constructor_name": e["constructor"],
                "_has_q1_q2": bool(has_q1_q2),
                "year": yr,
                "round": rnd,
                "is_season_opener": int(rnd == 1),
                "field_size": field_size,
                "alt": float(cir_alt) if pd.notna(cir_alt) else np.nan,
                "cir_prior_q3_med": cir_st.get("cir_prior_q3_med", np.nan),
                "cir_prior_grid_corr": cir_st.get("cir_prior_grid_corr", 0.65),
                "grid_clean": grid_clean,
                "grid_pct": grid_pct,
                "is_pit_lane_start": is_pit_lane,
                "q1_sec": float(q1) if q1 is not None else np.nan,
                "q2_sec": float(q2) if q2 is not None else np.nan,
                "q3_sec": float(q3) if q3 is not None else np.nan,
                "driver_prior_points": drv_prior_pts,
                "driver_prior_points_norm": drv_prior_pts / (pts_scale * rounds_elapsed),
                "driver_prior_standing_clean": drv_prior_std,
                "driver_prior_wins": drv_prior_wins,
                "constructor_prior_points": con_prior_pts,
                "constructor_prior_points_norm": con_prior_pts / (2.0 * pts_scale * rounds_elapsed),
                "constructor_prior_standing_clean": con_prior_std,
                "constructor_prior_wins": con_prior_wins,
                "drv_races": drv_st.get("drv_races", 0),
                "drv_days_since_last": drv_st.get("drv_days_since_last", np.nan),
                "drv_ewma_pos": drv_st.get("drv_ewma_pos", np.nan),
                "drv_ewma_pos_pct": drv_st.get("drv_ewma_pos_pct", np.nan),
                "drv_recent3_pos": drv_st.get("drv_recent3_pos", np.nan),
                "drv_recent10_pos": drv_st.get("drv_recent10_pos", np.nan),
                "drv_ewma_pts_norm": drv_st.get("drv_ewma_pts_norm", np.nan),
                "drv_recent5_pod_rate": drv_st.get("drv_recent5_pod_rate", np.nan),
                "drv_recent10_pod_rate": drv_st.get("drv_recent10_pod_rate", np.nan),
                "drv_career_pod_rate": drv_st.get("drv_career_pod_rate", np.nan),
                "drv_recent10_win_rate": drv_st.get("drv_recent10_win_rate", np.nan),
                "drv_career_win_rate": drv_st.get("drv_career_win_rate", np.nan),
                "drv_ewma_grid_pct": drv_st.get("drv_ewma_grid_pct", np.nan),
                "drv_recent5_grid": drv_st.get("drv_recent5_grid", np.nan),
                "drv_recent10_grid_delta": drv_st.get("drv_recent10_grid_delta", np.nan),
                "driver_career_dnf_rate": drv_st.get("driver_career_dnf_rate", 0.0),
                "driver_age": driver_age,
                "driver_prior_avg_pit_ms": drv_st.get("driver_prior_avg_pit_ms", np.nan),
                "drv_season_avg_pos_pct": drv_st.get("drv_season_avg_pos_pct", np.nan),
                "drv_season_avg_grid_pct": drv_st.get("drv_season_avg_grid_pct", np.nan),
                "drv_tm_pos_delta_ewma": drv_st.get("drv_tm_pos_delta_ewma", np.nan),
                "drv_tm_grid_delta_ewma": drv_st.get("drv_tm_grid_delta_ewma", np.nan),
                "drv_cir_races": dc_st.get("drv_cir_races", 0),
                "drv_cir_avg_pos_pct": dc_st.get("drv_cir_avg_pos_pct", np.nan),
                "drv_cir_avg_grid_pct": dc_st.get("drv_cir_avg_grid_pct", np.nan),
                "con_races": con_st.get("con_races", 0),
                "con_ewma_pos_pct": con_st.get("con_ewma_pos_pct", np.nan),
                "con_ewma_best_pos_pct": con_st.get("con_ewma_best_pos_pct", np.nan),
                "con_recent3_pos_pct": con_st.get("con_recent3_pos_pct", np.nan),
                "con_recent10_pos_pct": con_st.get("con_recent10_pos_pct", np.nan),
                "con_ewma_grid_pct": con_st.get("con_ewma_grid_pct", np.nan),
                "con_ewma_best_grid_pct": con_st.get("con_ewma_best_grid_pct", np.nan),
                "con_ewma_pts_norm": con_st.get("con_ewma_pts_norm", np.nan),
                "con_recent10_pod_rate": con_st.get("con_recent10_pod_rate", np.nan),
                "con_recent10_win_rate": con_st.get("con_recent10_win_rate", np.nan),
                "con_season_pos_pct": con_st.get("con_season_pos_pct", np.nan),
                "con_season_grid_pct": con_st.get("con_season_grid_pct", np.nan),
                "con_cir_avg_pos_pct": cc_st.get("con_cir_avg_pos_pct", np.nan),
            }
        )

    df = pd.DataFrame(rows)
    df = add_within_race_features(df, group_col="raceId")

    pos_bundle = models["finish_position"]
    pts_bundle = models["points"]
    pod_bundle = models["podium"]
    win_bundle = models["win"]

    df["Predicted_Position"] = pos_bundle["model"].predict_finish_position(
        df[pos_bundle["features"]], df["field_size"]
    )
    df["Predicted_Points"] = pts_bundle["model"].predict_points(df[pts_bundle["features"]])
    df["Win_Prob"] = win_bundle["model"].predict_race_win_probs(
        df[win_bundle["features"]], df["raceId"].values
    )
    df["Podium_Prob"] = pod_bundle["model"].predict_race_podium_probs(
        df[pod_bundle["features"]], df["raceId"].values
    )
    # Coherent probability bound: winning implies finishing on the podium
    df["Podium_Prob"] = np.maximum(df["Podium_Prob"], df["Win_Prob"])

    if mode == "pre_qualifying" and "grid_position" in models:
        g_bundle = models["grid_position"]
        df["Predicted_Grid"] = g_bundle["model"].predict_finish_position(
            df[g_bundle["features"]], df["field_size"]
        )
    else:
        df["Predicted_Grid"] = df["grid_clean"]

    quali_bundle = models["quali_q3"]
    df["Predicted_Q3"] = np.nan
    if df["_has_q1_q2"].any():
        q_pred = quali_bundle["model"].predict(df.loc[df["_has_q1_q2"], quali_bundle["features"]])
        df.loc[df["_has_q1_q2"], "Predicted_Q3"] = q_pred

    df["Prediction_Mode"] = mode
    df = df.sort_values("Predicted_Position").reset_index(drop=True)
    df.insert(0, "Predicted_Rank", range(1, len(df) + 1))

    return df[
        [
            "Predicted_Rank",
            "driver_name",
            "constructor_name",
            "Predicted_Grid",
            "Predicted_Position",
            "Predicted_Points",
            "Podium_Prob",
            "Win_Prob",
            "Predicted_Q3",
            "Prediction_Mode",
        ]
    ]


def print_predictions(df: pd.DataFrame, title: str) -> None:
    mode = df["Prediction_Mode"].iloc[0] if len(df) else "unknown"
    grid_hdr = "Exp.Grid" if mode == "pre_qualifying" else "Grid"
    print(f"\n{title} [mode={mode}]")
    print("=" * 108)
    print(
        f"{'Pos':<5}{'Driver':<18}{'Team':<16}{grid_hdr:<10}"
        f"{'Pred.Fin':<11}{'Pred.Pts':<10}{'Podium%':<10}{'Win%':<9}{'Pred.Q3':<10}"
    )
    print("-" * 108)
    for _, r in df.iterrows():
        q3 = f"{r['Predicted_Q3']:.3f}s" if pd.notna(r["Predicted_Q3"]) else "n/a"
        grid = r["Predicted_Grid"]
        if pd.isna(grid):
            grd = "n/a"
        elif mode == "pre_qualifying":
            grd = f"{grid:.1f}"
        else:
            grd = str(int(round(grid)))
        print(
            f"{r['Predicted_Rank']:<5}{r['driver_name']:<18}{r['constructor_name']:<16}"
            f"{grd:<10}{r['Predicted_Position']:<11.2f}{r['Predicted_Points']:<10.2f}"
            f"{r['Podium_Prob']*100:<10.1f}{r['Win_Prob']*100:<9.1f}{q3:<10}"
        )


DEFAULT_ENTRIES = [
    {"driver": "russell", "constructor": "Mercedes"},
    {"driver": "antonelli", "constructor": "Mercedes"},
    {"driver": "norris", "constructor": "McLaren"},
    {"driver": "piastri", "constructor": "McLaren"},
    {"driver": "leclerc", "constructor": "Ferrari"},
    {"driver": "hamilton", "constructor": "Ferrari"},
    {"driver": "verstappen", "constructor": "Red Bull"},
    {"driver": "hadjar", "constructor": "Red Bull"},
    {"driver": "sainz", "constructor": "Williams"},
    {"driver": "albon", "constructor": "Williams"},
    {"driver": "alonso", "constructor": "Aston Martin"},
    {"driver": "stroll", "constructor": "Aston Martin"},
    {"driver": "gasly", "constructor": "Alpine"},
    {"driver": "colapinto", "constructor": "Alpine"},
    {"driver": "ocon", "constructor": "Haas"},
    {"driver": "bearman", "constructor": "Haas"},
    {"driver": "lawson", "constructor": "RB F1 Team"},
    {"driver": "arvid_lindblad", "constructor": "RB F1 Team"},
    {"driver": "hulkenberg", "constructor": "Audi"},
    {"driver": "bortoleto", "constructor": "Audi"},
    {"driver": "perez", "constructor": "Cadillac"},
    {"driver": "bottas", "constructor": "Cadillac"},
]


def main():
    parser = argparse.ArgumentParser(description="Predict a future Formula 1 Grand Prix.")
    parser.add_argument("--circuit", default="Suzuka", help="Circuit name, ref, or location")
    parser.add_argument("--year", type=int, default=None, help="Target race year")
    parser.add_argument("--round", type=int, default=None, help="Target race round")
    parser.add_argument("--entries-json", type=Path, default=None, help="Optional JSON file with driver/constructor/grid entries")
    args = parser.parse_args()

    entries = DEFAULT_ENTRIES
    if args.entries_json is not None:
        with open(args.entries_json) as f:
            entries = json.load(f)

    preds = predict_race(
        entries,
        circuit_name=args.circuit,
        target_year=args.year,
        target_round=args.round,
    )
    print_predictions(preds, f"Predicted Results — {args.circuit}")


if __name__ == "__main__":
    main()
