"""Sync recent/upcoming F1 seasons from the Jolpica-F1 (Ergast-compatible) API."""

from __future__ import annotations

import argparse
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .config import DATA_DIR, FEATURES_PATH, resolve_features_path
from .features import time_to_seconds

JOLPICA_BASE = "https://api.jolpi.ca/ergast/f1"


def _get_json(url: str, retries: int = 6, pause: float = 0.65) -> dict:
    """Fetch JSON with polite rate-limit pacing and Retry-After handling on 429."""
    for attempt in range(retries):
        time.sleep(pause)
        resp = requests.get(url, timeout=20)
        if resp.status_code == 200:
            return resp.json()
        if resp.status_code == 429:
            retry_after = resp.headers.get("Retry-After")
            wait = float(retry_after) + 1.0 if retry_after else min(30.0, 4.0 * (attempt + 1))
            time.sleep(wait)
            continue
        if resp.status_code == 404:
            return {}
        resp.raise_for_status()
    raise RuntimeError(f"Failed to fetch {url} after {retries} attempts.")


def _fetch_paginated_races(season: int, endpoint: str) -> dict[int, dict]:
    """Fetch all race objects for a season endpoint (`results`, `qualifying`, or `sprint`)."""
    races_by_round: dict[int, dict] = {}
    offset = 0
    limit = 100
    list_key = {
        "results": "Results",
        "qualifying": "QualifyingResults",
        "sprint": "SprintResults",
    }[endpoint]

    while True:
        url = f"{JOLPICA_BASE}/{season}/{endpoint}.json?limit={limit}&offset={offset}"
        payload = _get_json(url)
        if not payload or "MRData" not in payload:
            break
        data = payload["MRData"]
        total = int(data["total"])
        races = data["RaceTable"]["Races"]
        for race in races:
            rnd = int(race["round"])
            if rnd not in races_by_round:
                races_by_round[rnd] = dict(race)
                races_by_round[rnd][list_key] = list(race.get(list_key, []))
            else:
                races_by_round[rnd][list_key].extend(race.get(list_key, []))
        offset += limit
        if offset >= total or not races:
            break
    return races_by_round


def _is_classified_status(status_text: str) -> bool:
    s = str(status_text).strip()
    return s == "Finished" or bool(re.match(r"^\+\d+\s+Lap", s))


def _rank_standings(points_map: dict[str, float], wins_map: dict[str, float]) -> dict[str, tuple[float, float, float]]:
    """Compute (points, standing_pos, wins) for all entities with at least 1 entry."""
    ordered = sorted(points_map.keys(), key=lambda k: (-points_map[k], -wins_map[k], k))
    return {k: (points_map[k], float(i), wins_map[k]) for i, k in enumerate(ordered, start=1)}


def sync_seasons(
    seasons: list[int],
    data_dir: Path = DATA_DIR,
    features_path: Path | None = None,
) -> pd.DataFrame:
    """Fetch race results, qualifying, and sprints for `seasons` and append to local CSVs."""
    data_dir = Path(data_dir)
    if features_path is None:
        features_path = resolve_features_path()

    drivers_df = pd.read_csv(data_dir / "drivers.csv")
    constructors_df = pd.read_csv(data_dir / "constructors.csv")
    circuits_df = pd.read_csv(data_dir / "circuits.csv")
    feat_df = pd.read_csv(features_path)

    drv_map = dict(zip(drivers_df["driverRef"], drivers_df["driverId"]))
    con_map = dict(zip(constructors_df["constructorRef"], constructors_df["constructorId"]))
    cir_map = dict(zip(circuits_df["circuitRef"], circuits_df["circuitId"]))

    next_drv_id = int(drivers_df["driverId"].max()) + 1
    next_con_id = int(constructors_df["constructorId"].max()) + 1
    next_cir_id = int(circuits_df["circuitId"].max()) + 1
    next_race_id = int(feat_df["raceId"].max()) + 1

    existing_race_keys = {
        (int(y), int(r)): int(rid)
        for y, r, rid in feat_df[["year", "round", "raceId"]].drop_duplicates().itertuples(index=False)
    }

    new_drivers: list[dict] = []
    new_constructors: list[dict] = []
    new_circuits: list[dict] = []
    new_rows: list[dict] = []

    for season in sorted(seasons):
        print(f"Syncing season {season} from Jolpica...")
        res_by_rnd = _fetch_paginated_races(season, "results")
        quali_by_rnd = _fetch_paginated_races(season, "qualifying")
        sprint_by_rnd = _fetch_paginated_races(season, "sprint")

        drv_cum_pts: dict[str, float] = defaultdict(float)
        drv_cum_wins: dict[str, float] = defaultdict(float)
        con_cum_pts: dict[str, float] = defaultdict(float)
        con_cum_wins: dict[str, float] = defaultdict(float)

        for rnd in sorted(res_by_rnd):
            race = res_by_rnd[rnd]
            race_key = (season, rnd)

            prev_drv_standings = _rank_standings(drv_cum_pts, drv_cum_wins) if drv_cum_pts else {}
            prev_con_standings = _rank_standings(con_cum_pts, con_cum_wins) if con_cum_pts else {}

            # Accumulate GP + Sprint points for AFTER this round
            for sres in sprint_by_rnd.get(rnd, {}).get("SprintResults", []):
                sd_ref = sres["Driver"]["driverId"]
                sc_ref = sres["Constructor"]["constructorId"]
                s_pts = float(sres.get("points", 0.0))
                drv_cum_pts[sd_ref] += s_pts
                con_cum_pts[sc_ref] += s_pts

            for res in race.get("Results", []):
                d_ref = res["Driver"]["driverId"]
                c_ref = res["Constructor"]["constructorId"]
                pts = float(res.get("points", 0.0))
                pos_order = int(res["position"])
                drv_cum_pts[d_ref] += pts
                con_cum_pts[c_ref] += pts
                if pos_order == 1:
                    drv_cum_wins[d_ref] += 1.0
                    con_cum_wins[c_ref] += 1.0

            if race_key in existing_race_keys:
                continue

            race_id = next_race_id
            next_race_id += 1
            existing_race_keys[race_key] = race_id

            cir_info = race["Circuit"]
            cir_ref = cir_info["circuitId"]
            if cir_ref not in cir_map:
                cir_map[cir_ref] = next_cir_id
                loc = cir_info.get("Location", {})
                new_circuits.append(
                    {
                        "circuitId": next_cir_id,
                        "circuitRef": cir_ref,
                        "name": cir_info.get("circuitName", cir_ref),
                        "location": loc.get("locality", ""),
                        "country": loc.get("country", ""),
                        "lat": float(loc.get("lat", 0.0)),
                        "lng": float(loc.get("long", 0.0)),
                        "alt": "\\N",
                        "url": cir_info.get("url", ""),
                    }
                )
                next_cir_id += 1
            cir_id = cir_map[cir_ref]
            country = cir_info.get("Location", {}).get("country", "")

            q_lookup = {
                qr["Driver"]["driverId"]: qr
                for qr in quali_by_rnd.get(rnd, {}).get("QualifyingResults", [])
            }

            for res in race.get("Results", []):
                d_info = res["Driver"]
                c_info = res["Constructor"]
                d_ref = d_info["driverId"]
                c_ref = c_info["constructorId"]

                if d_ref not in drv_map:
                    drv_map[d_ref] = next_drv_id
                    new_drivers.append(
                        {
                            "driverId": next_drv_id,
                            "driverRef": d_ref,
                            "number": d_info.get("permanentNumber", "\\N"),
                            "code": d_info.get("code", "\\N"),
                            "forename": d_info.get("givenName", ""),
                            "surname": d_info.get("familyName", d_ref),
                            "dob": d_info.get("dateOfBirth", "\\N"),
                            "nationality": d_info.get("nationality", ""),
                            "url": d_info.get("url", ""),
                        }
                    )
                    next_drv_id += 1

                if c_ref not in con_map:
                    con_map[c_ref] = next_con_id
                    new_constructors.append(
                        {
                            "constructorId": next_con_id,
                            "constructorRef": c_ref,
                            "name": c_info.get("name", c_ref),
                            "nationality": c_info.get("nationality", ""),
                            "url": c_info.get("url", ""),
                        }
                    )
                    next_con_id += 1

                d_id = drv_map[d_ref]
                c_id = con_map[c_ref]

                qr = q_lookup.get(d_ref, {})
                q1_sec = time_to_seconds(qr.get("Q1"))
                q2_sec = time_to_seconds(qr.get("Q2"))
                q3_sec = time_to_seconds(qr.get("Q3"))
                q_pos = float(qr["position"]) if "position" in qr else np.nan

                dob_str = d_info.get("dateOfBirth")
                race_date = pd.to_datetime(race["date"], errors="coerce")
                dob_dt = pd.to_datetime(dob_str, errors="coerce") if dob_str else pd.NaT
                age = (race_date - dob_dt).days / 365.25 if pd.notna(dob_dt) and pd.notna(race_date) else np.nan

                d_pts, d_pos, d_wins = prev_drv_standings.get(d_ref, (0.0, 0.0, 0.0))
                c_pts, c_pos, c_wins = prev_con_standings.get(c_ref, (0.0, 0.0, 0.0))
                pos_order = int(res["position"])
                pts = float(res["points"])
                grid = int(res["grid"])
                is_dnf = 0.0 if _is_classified_status(res.get("status", "")) else 1.0

                new_rows.append(
                    {
                        "raceId": race_id,
                        "driverId": d_id,
                        "constructorId": c_id,
                        "circuitId": cir_id,
                        "year": season,
                        "round": rnd,
                        "date": race["date"],
                        "driverRef": d_ref,
                        "surname": d_info.get("familyName", d_ref),
                        "constructorRef": c_ref,
                        "name_constructor": c_info.get("name", c_ref),
                        "country": country,
                        "grid": grid,
                        "q1_sec": q1_sec,
                        "q2_sec": q2_sec,
                        "q3_sec": q3_sec,
                        "driver_prior_points": d_pts,
                        "driver_prior_standing": d_pos,
                        "driver_prior_wins": d_wins,
                        "constructor_prior_points": c_pts,
                        "constructor_prior_standing": c_pos,
                        "constructor_prior_wins": c_wins,
                        "driver_career_avg_finish": np.nan,
                        "driver_recent5_avg_finish": np.nan,
                        "driver_recent5_avg_points": np.nan,
                        "driver_career_dnf_rate": np.nan,
                        "driver_races_so_far": np.nan,
                        "constructor_career_avg_finish": np.nan,
                        "constructor_recent5_avg_finish": np.nan,
                        "driver_career_avg_quali_pos": np.nan,
                        "driver_prior_avg_pit_ms": np.nan,
                        "driver_age": age,
                        "positionOrder": pos_order,
                        "points": pts,
                        "podium": int(pos_order <= 3),
                        "win": int(pos_order == 1),
                        "_is_dnf_tmp": is_dnf,
                        "_q_pos_tmp": q_pos,
                    }
                )

    if new_drivers:
        drivers_df = pd.concat([drivers_df, pd.DataFrame(new_drivers)], ignore_index=True)
        drivers_df.to_csv(data_dir / "drivers.csv", index=False)
    if new_constructors:
        constructors_df = pd.concat([constructors_df, pd.DataFrame(new_constructors)], ignore_index=True)
        constructors_df.to_csv(data_dir / "constructors.csv", index=False)
    if new_circuits:
        circuits_df = pd.concat([circuits_df, pd.DataFrame(new_circuits)], ignore_index=True)
        circuits_df.to_csv(data_dir / "circuits.csv", index=False)

    if not new_rows:
        print("Already up to date; no new races added.")
        return feat_df

    new_df = pd.DataFrame(new_rows)
    min_new_year = int(new_df["year"].min())

    feat_df["_is_dnf_tmp"] = np.nan
    feat_df["_q_pos_tmp"] = np.nan
    combined = pd.concat([feat_df, new_df], ignore_index=True)
    combined = combined.sort_values(["driverId", "year", "round", "raceId"]).reset_index(drop=True)

    mask_new = combined["year"] >= min_new_year
    g_drv = combined.groupby("driverId", group_keys=False)
    s_pos = g_drv["positionOrder"].shift(1)
    s_pts = g_drv["points"].shift(1)
    s_qpos = g_drv["_q_pos_tmp"].shift(1)

    calc_career_fin = s_pos.groupby(combined["driverId"]).expanding().mean().reset_index(level=0, drop=True)
    calc_rec5_fin = s_pos.groupby(combined["driverId"]).rolling(5, min_periods=1).mean().reset_index(level=0, drop=True)
    calc_rec5_pts = s_pts.groupby(combined["driverId"]).rolling(5, min_periods=1).mean().reset_index(level=0, drop=True)
    calc_races = g_drv.cumcount()
    calc_qpos = s_qpos.groupby(combined["driverId"]).expanding().mean().reset_index(level=0, drop=True)

    old_last = (
        feat_df.sort_values(["year", "round", "raceId"])
        .groupby("driverId")
        .last()[["driver_career_dnf_rate", "driver_races_so_far", "driver_prior_avg_pit_ms"]]
    )
    prior_dnf_sum_map = (
        old_last["driver_career_dnf_rate"].fillna(0.0) * old_last["driver_races_so_far"].fillna(0.0)
    ).to_dict()
    pit_map = old_last["driver_prior_avg_pit_ms"].to_dict()

    new_dnf_cum = combined["_is_dnf_tmp"].fillna(0.0).groupby(combined["driverId"]).cumsum().shift(1).fillna(0.0)
    same_drv = combined["driverId"] == combined["driverId"].shift(1)
    new_dnf_cum = np.where(same_drv, new_dnf_cum, 0.0)
    base_dnf_sum = combined["driverId"].map(prior_dnf_sum_map).fillna(0.0)
    calc_dnf = (base_dnf_sum + new_dnf_cum) / np.maximum(calc_races, 1)

    combined.loc[mask_new, "driver_career_avg_finish"] = calc_career_fin.loc[mask_new]
    combined.loc[mask_new, "driver_recent5_avg_finish"] = calc_rec5_fin.loc[mask_new]
    combined.loc[mask_new, "driver_recent5_avg_points"] = calc_rec5_pts.loc[mask_new]
    combined.loc[mask_new, "driver_races_so_far"] = calc_races.loc[mask_new]
    combined.loc[mask_new, "driver_career_dnf_rate"] = calc_dnf[mask_new]
    combined.loc[mask_new, "driver_career_avg_quali_pos"] = calc_qpos.loc[mask_new]
    combined.loc[mask_new, "driver_prior_avg_pit_ms"] = combined.loc[mask_new, "driverId"].map(pit_map)

    c_race = (
        combined.groupby(["raceId", "constructorId", "year", "round"], as_index=False)["positionOrder"]
        .mean()
        .sort_values(["constructorId", "year", "round", "raceId"])
        .reset_index(drop=True)
    )
    c_shift = c_race.groupby("constructorId")["positionOrder"].shift(1)
    c_race["_c_car"] = c_shift.groupby(c_race["constructorId"]).expanding().mean().reset_index(level=0, drop=True)
    c_race["_c_r5"] = c_shift.groupby(c_race["constructorId"]).rolling(5, min_periods=1).mean().reset_index(level=0, drop=True)
    combined = combined.merge(c_race[["raceId", "constructorId", "_c_car", "_c_r5"]], on=["raceId", "constructorId"], how="left")
    combined.loc[mask_new, "constructor_career_avg_finish"] = combined.loc[mask_new, "_c_car"]
    combined.loc[mask_new, "constructor_recent5_avg_finish"] = combined.loc[mask_new, "_c_r5"]

    combined = combined.drop(columns=["_is_dnf_tmp", "_q_pos_tmp", "_c_car", "_c_r5"])
    combined = combined.sort_values(["year", "round", "raceId", "driverId"]).reset_index(drop=True)

    target_out = FEATURES_PATH
    target_out.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(target_out, index=False)
    print(f"Added {len(new_rows)} rows across {seasons}. Total rows: {len(combined):,} -> {target_out}")
    return combined


def main():
    parser = argparse.ArgumentParser(description="Sync F1 seasons from Jolpica API into local CSVs.")
    parser.add_argument("--seasons", type=int, nargs="+", default=[2025, 2026])
    args = parser.parse_args()
    sync_seasons(args.seasons)


if __name__ == "__main__":
    main()
