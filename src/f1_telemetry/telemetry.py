"""FastF1 session telemetry explorer (cleaned & decoupled from ML training)."""

from __future__ import annotations

import argparse
from pathlib import Path

import fastf1
import pandas as pd


def get_session_info(year: int, gp_name: str, session_type: str, cache_dir: str | Path | None = None) -> dict:
    """Load a FastF1 session and print weather, standings, fastest lap, pits, tires, and sectors."""
    if cache_dir is not None:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        fastf1.Cache.enable_cache(str(cache_dir))

    session = fastf1.get_session(year, gp_name, session_type)
    session.load()

    circuit_name = session.event.get("EventName", gp_name)
    location = session.event.get("Country", "")
    start_time = session.date

    if "SessionEndTime" in session.event and pd.notna(session.event["SessionEndTime"]):
        end_time = session.event["SessionEndTime"]
    else:
        delta = pd.Timedelta(hours=2) if session_type.upper() == "R" else pd.Timedelta(hours=1)
        end_time = start_time + delta if pd.notna(start_time) else pd.NaT

    duration = (end_time - start_time) if (pd.notna(end_time) and pd.notna(start_time)) else pd.NaT

    weather = session.weather_data
    temp = float(weather["AirTemp"].mean()) if len(weather) and "AirTemp" in weather else float("nan")
    humidity = float(weather["Humidity"].mean()) if len(weather) and "Humidity" in weather else float("nan")
    wind_speed = float(weather["WindSpeed"].mean()) if len(weather) and "WindSpeed" in weather else float("nan")

    results_cols = [c for c in ["FullName", "TeamName", "Position", "Time", "Status"] if c in session.results.columns]
    results = session.results[results_cols]

    valid_laps = session.laps.dropna(subset=["LapTime"])
    fastest_driver, fastest_time = None, None
    if not valid_laps.empty:
        fastest_lap = valid_laps.loc[valid_laps["LapTime"].idxmin()]
        fastest_driver = fastest_lap["Driver"]
        fastest_time = fastest_lap["LapTime"]

    pit_stops = session.laps.groupby("Driver")["PitInTime"].count()
    tire_usage = session.laps.groupby("Driver")["Compound"].unique()
    best_sectors = session.laps.groupby("Driver")[["Sector1Time", "Sector2Time", "Sector3Time"]].min()

    rc_cols = [c for c in ["Message", "Flag", "Scope"] if c in session.race_control_messages.columns]
    incidents = session.race_control_messages[rc_cols] if rc_cols else pd.DataFrame()

    print(f"🏁 {circuit_name} - {location} ({year})")
    print(f"📅 Start Time: {start_time}, Estimated Duration: {duration}")
    print(f"🌡️ Temp: {temp:.2f}°C, 💧 Humidity: {humidity:.2f}%, 🌬️ Wind: {wind_speed:.2f} km/h\n")
    print("📊 Final Standings:")
    print(results)
    if fastest_driver is not None:
        print(f"\n🚀 Fastest Lap: {fastest_driver} - {fastest_time}")
    print("\n🛠️ Pit Stops:\n", pit_stops)
    print("\n🔄 Tire Usage:\n", tire_usage)
    print("\n⏱️ Best Sector Times:\n", best_sectors)
    if not incidents.empty:
        print("\n🚨 Race Incidents:\n", incidents)

    return {
        "circuit": circuit_name,
        "location": location,
        "results": results,
        "fastest_driver": fastest_driver,
        "fastest_time": fastest_time,
    }


def main():
    parser = argparse.ArgumentParser(description="Inspect live/historical F1 telemetry via FastF1.")
    parser.add_argument("--year", type=int, default=2023)
    parser.add_argument("--gp", default="Monaco")
    parser.add_argument("--session", default="R", help="Session type: R, Q, FP1, FP2, FP3, S")
    parser.add_argument("--cache-dir", default="fastf1_cache")
    args = parser.parse_args()
    get_session_info(args.year, args.gp, args.session, cache_dir=args.cache_dir)


if __name__ == "__main__":
    main()
