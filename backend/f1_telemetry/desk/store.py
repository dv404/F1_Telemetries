"""Small atomic, JSON-only snapshot store and inputs shared by CLI and API."""

import csv
import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from ..config import DATA_DIR, PROJECT_ROOT

CACHE = PROJECT_ROOT / ".runtime"
STATIC = DATA_DIR / "desk"


def utc():
    return datetime.now(UTC).isoformat(timespec="seconds")


def save(name, value):
    CACHE.mkdir(exist_ok=True)
    payload = json.dumps(
        value, allow_nan=False, ensure_ascii=False, separators=(",", ":")
    )
    with tempfile.NamedTemporaryFile(
        "w", dir=CACHE, delete=False, encoding="utf8"
    ) as f:
        f.write(payload)
    os.replace(f.name, CACHE / name)


def read(name, default=None):
    try:
        return json.loads((CACHE / name).read_text(encoding="utf8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def rows(path):
    with Path(path).open(encoding="utf8") as f:
        yield from csv.DictReader(f)


TRACKS = {int(row["circuitId"]): row for row in rows(DATA_DIR / "circuits.csv")}
DRIVERS = {row["driverRef"]: row for row in rows(DATA_DIR / "drivers.csv")}
TEAM_NAMES = {
    "mclaren": "McLaren",
    "rb": "Racing Bulls",
    "red_bull": "Red Bull",
    "aston_martin": "Aston Martin",
    "haas": "Haas",
}


def entry(driver, team, name=None, code=None):
    info = DRIVERS.get(driver, {})
    name = name or info.get("surname") or driver.replace("_", " ").title()
    return {
        "id": driver,
        "team": team,
        "name": name,
        "code": code or info.get("code") or name[:3].upper(),
        "constructor": TEAM_NAMES.get(team, team.replace("_", " ").title()),
    }


def calendar():
    events = [
        {
            "round": i,
            "year": 2027,
            "circuit": int(row["circuitId"]),
            "name": row["name"],
            "date": row["date"],
            "sprint": row["sprint"] == "1",
        }
        for i, row in enumerate(rows(STATIC / "2027.csv"), 1)
    ]
    remote = read("calendar.json", [])
    if remote and (
        remote[0]["year"] > 2027
        or (remote[0]["year"] == 2027 and len(remote) >= len(events))
    ):
        return remote
    return events


def history():
    events = {}
    for x in rows(DATA_DIR / "features.csv"):
        year = int(x["year"])
        key = (year, int(x["round"]))
        race = events.setdefault(
            key,
            {
                "year": year,
                "round": key[1],
                "date": x["date"],
                "circuit": int(x["circuitId"]),
                "results": [],
            },
        )
        race["results"].append(
            {
                "id": x["driverRef"],
                "team": x["constructorRef"],
                "finish": int(float(x["positionOrder"])),
                "grid": int(float(x["grid"] or 0)),
                "points": float(x["points"]),
                "q3": float(x["q3_sec"] or 0),
            }
        )
    finale = json.loads((STATIC / "2026-finale.json").read_text())
    for race in finale + read("results.json", []):
        events[race["year"], race["round"]] = race
    return [events[k] for k in sorted(events)]
