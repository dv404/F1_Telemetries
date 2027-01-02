"""Measured timing and fastest-lap samples from completed public sessions."""

import time
from datetime import UTC, datetime
from statistics import median

from .feeds import OPEN, fetch, slug
from .store import TRACKS, calendar, read, save, utc


def samples(session, driver):
    number = driver["number"]
    name = f"trace-{session['key']}-{number}.json"
    saved = read(name)
    if saved:
        return saved
    start = datetime.fromisoformat(driver["start"]).timestamp()
    # A full driver feed also works for providers without date-range filtering.
    data = fetch(
        OPEN + "car_data", {"session_key": session["key"], "driver_number": number}
    )
    points = []
    for x in data:
        t = datetime.fromisoformat(x["date"]).timestamp() - start
        if 0 <= t <= driver["best"]:
            points.append(
                [
                    round(t, 3),
                    x["speed"],
                    x["throttle"],
                    x["brake"],
                    x["n_gear"],
                    x["rpm"],
                ]
            )
    if len(points) < 20:
        raise ValueError("No full telemetry")
    save(name, points)
    return points


def capture(meta):
    key = int(meta["session_key"])

    def collect(channel):
        time.sleep(0.45)
        return fetch(OPEN + channel, {"session_key": key})

    laps = collect("laps")
    drivers = []
    stints = collect("stints")
    pits = collect("pit")
    for d in collect("drivers"):
        n = d["driver_number"]
        times = [
            x
            for x in laps
            if x["driver_number"] == n
            and x["lap_duration"]
            and x["date_start"]
            and not x["is_pit_out_lap"]
        ]
        if not times:
            continue
        best = min(times, key=lambda x: x["lap_duration"])
        clean = [
            x["lap_duration"]
            for x in times
            if x["lap_duration"] < best["lap_duration"] * 1.08
        ]
        stops = [p for p in pits if p["driver_number"] == n]
        runs = []
        wear = []
        for s in stints:
            if s["driver_number"] != n or not s["lap_end"]:
                continue
            a, b = s["lap_start"], s["lap_end"]
            runs.append([s["compound"], a, b])
            pace = [
                x["lap_duration"]
                for x in times
                if a < x["lap_number"] < b and x["lap_duration"] in clean
            ]
            if len(pace) >= 7:
                wear.append((median(pace[-3:]) - median(pace[:3])) / (len(pace) - 3))
        drivers.append(
            {
                "name": d["last_name"],
                "code": d["name_acronym"],
                "number": n,
                "team": d["team_name"],
                "best": best["lap_duration"],
                "start": best["date_start"],
                "lap": best["lap_number"],
                "sectors": [best[f"duration_sector_{i}"] for i in (1, 2, 3)],
                "times": [[x["lap_number"], x["lap_duration"]] for x in times],
                "pace": round(median(clean), 3),
                "wear": round(median(wear), 4) if wear else None,
                "stints": runs,
                "pits": [
                    [
                        p["lap_number"],
                        p.get("lane_duration") or p.get("pit_duration"),
                        p.get("stop_duration"),
                    ]
                    for p in stops
                ],
            }
        )
    drivers.sort(key=lambda x: x["best"])
    if len(drivers) < 2:
        raise ValueError("No classified laps")
    order = []
    if meta["session_name"] in ("Qualifying", "Sprint"):
        positions = collect("session_result")
        codes = {d["number"]: d["code"] for d in drivers}
        order = [
            codes[x["driver_number"]]
            for x in sorted(
                positions,
                key=lambda p: (
                    int(p["position"]) if str(p.get("position")).isdigit() else 99
                ),
            )
            if x["driver_number"] in codes
        ]
    weather = collect("weather")
    flags = collect("race_control")
    timing = {
        "order": order,
        "key": key,
        "year": meta["year"],
        "country": meta["country_name"],
        "location": meta["location"],
        "kind": meta["session_name"],
        "start": meta["date_start"],
        "end": meta["date_end"],
        "captured": utc(),
        "drivers": drivers,
        "weather": weather[-1] if weather else {},
        "flags": [x["message"] for x in flags if x.get("message")][-8:][::-1],
    }
    save(f"session-{key}.json", timing)
    index = read("sessions.json", {})
    index[str(key)] = {
        k: timing[k]
        for k in ("key", "year", "country", "kind", "start", "end", "location")
    }
    save("sessions.json", index)
    for d in drivers[:2]:
        time.sleep(0.6)
        samples(timing, d)
    return timing


def update_session(key="latest"):
    meta = fetch(OPEN + "sessions", {"session_key": key})[-1]
    if datetime.fromisoformat(meta["date_end"]) >= datetime.now(UTC):
        return "Session pending archive"
    old = read(f"session-{int(meta['session_key'])}.json")
    data = old or capture(meta)
    for driver in data["drivers"][:2]:
        samples(data, driver)
    return f"{data['country']} • {data['kind']}"


def backfill():
    now = datetime.now(UTC)
    upcoming = next(
        (
            e
            for e in calendar()
            if 0 <= (datetime.fromisoformat(e["date"]).date() - now.date()).days <= 4
        ),
        None,
    )
    if not upcoming:
        return "Outside race weekend"
    sessions = fetch(OPEN + "sessions", {"year": upcoming["year"]})
    target = next(
        (
            s
            for s in sessions
            if s["date_start"][:10] == upcoming["date"]
            and s["session_name"] == "Race"
            and not s.get("is_cancelled")
        ),
        None,
    )
    if not target:
        return "Awaiting published sessions"
    available = {}
    for s in sorted(sessions, key=lambda x: x["date_end"]):
        if (
            s["meeting_key"] != target["meeting_key"]
            or datetime.fromisoformat(s["date_end"]) >= now
        ):
            continue
        kind = s["session_name"].split()[0]
        if kind == "Practice" or s["session_name"] in ("Sprint", "Qualifying"):
            available[kind] = s
    for meta in available.values():
        if not read(f"session-{meta['session_key']}.json"):
            capture(meta)
    return ", ".join(available) or "Awaiting practice"


def evidence(event):
    # Only sessions from this weekend, completed before the target race.
    found = {}
    for row in sorted(read("sessions.json", {}).values(), key=lambda x: x["end"]):
        delta = (
            datetime.fromisoformat(event["date"]).date()
            - datetime.fromisoformat(row["start"]).date()
        ).days
        track = TRACKS[event["circuit"]]
        if not 0 <= delta <= 4:
            continue
        if slug(row["location"]) != slug(track["location"]) and slug(
            row["country"]
        ) not in {slug(track["country"]), slug(event["name"])}:
            continue
        if row["kind"] in ("Qualifying", "Sprint") or row["kind"].startswith(
            "Practice"
        ):
            found[row["kind"].split()[0]] = read(f"session-{row['key']}.json")
    return found
