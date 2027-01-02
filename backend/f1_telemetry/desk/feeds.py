"""Public data adapters. Only scheduled or explicit refreshes contact providers."""

import json
import logging
import re
import time
import unicodedata
from collections import Counter
from datetime import UTC, date, datetime
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

from .store import DRIVERS, TRACKS, calendar, entry, history, read, save, utc

LOG = logging.getLogger(__name__)
JOL = "https://api.jolpi.ca/ergast/f1/"
FIA = (
    "https://www.fia.com/documents/championships/fia-formula-one-world-championship-14"
)
F1 = "https://www.formula1.com/en/"
OPEN = "https://api.openf1.org/v1/"
WEATHER = "https://api.open-meteo.com/v1/forecast"
TRACK_IDS = {x["circuitRef"]: k for k, x in TRACKS.items()}
TRACK_IDS.update(las_vegas=80, madrid=81)


def fetch(url, params=None, html=False, binary=False):
    for attempt in range(2):
        with requests.get(
            url,
            params=params,
            headers={"User-Agent": "ApexRaceDesk/1.0"},
            timeout=(4, 14),
            stream=True,
            allow_redirects=False,
        ) as response:
            if response.status_code == 429 and not attempt:
                time.sleep(3)
                continue
            response.raise_for_status()
            if response.status_code != 200:
                raise ValueError("Unexpected response")
            buf = bytearray()
            for chunk in response.iter_content(65536):
                buf.extend(chunk)
                if len(buf) > 18_000_000:
                    raise ValueError("Oversized response")
            if binary:
                return bytes(buf)
            return BeautifulSoup(bytes(buf), "html.parser") if html else json.loads(buf)


def races(path):
    return fetch(JOL + path + "/")["MRData"]["RaceTable"]["Races"]


def update_calendar():
    year = datetime.now(UTC).year
    current = races(str(year))
    if not current or len(current) < 10:
        return "Published calendar retained"
    events = []
    for x in current:
        i = int(x["round"])
        if i != len(events) + 1:
            raise ValueError("Non-contiguous schedule")
        events.append(
            {
                "year": year,
                "round": i,
                "date": x["date"],
                "time": x.get("time"),
                "sprint": "Sprint" in x,
                "name": x["raceName"].removesuffix(" Grand Prix"),
                "circuit": TRACK_IDS[x["Circuit"]["circuitId"]],
            }
        )
    save("calendar.json", events)
    return f"{year} • {len(events)} rounds"


def update_results():
    existing = history()
    saved = read("results.json", [])
    last = existing[-1]
    today = date.today().isoformat()
    for year in range(last["year"], date.today().year + 1):
        ix = last["round"] + 1 if last["year"] == year else 1
        if year == calendar()[0]["year"] and calendar()[0]["date"] > today:
            continue
        while ix <= 32:
            results = races(f"{year}/{ix}/results")
            if not results:
                break
            race = results[0]
            if (
                race["date"] > today
                or len(race["Results"]) < 10
                or int(race["round"]) != ix
            ):
                break
            time.sleep(0.6)
            sprint = races(f"{year}/{ix}/sprint")
            extra = (
                {
                    x["Driver"]["driverId"]: float(x["points"])
                    for x in sprint[0]["SprintResults"]
                }
                if sprint
                else {}
            )
            time.sleep(0.6)
            quali = races(f"{year}/{ix}/qualifying")
            times = {}
            for q in quali[0]["QualifyingResults"] if quali else []:
                if q.get("Q3"):
                    m, s = q["Q3"].split(":")
                    times[q["Driver"]["driverId"]] = int(m) * 60 + float(s)
            rows = []
            for x in race["Results"]:
                d = x["Driver"]["driverId"]
                rows.append(
                    {
                        "id": d,
                        "team": x["Constructor"]["constructorId"],
                        "grid": int(x["grid"]),
                        "finish": int(x["position"]),
                        "points": float(x["points"]) + extra.get(d, 0),
                        "q3": times.get(d, 0),
                    }
                )
            saved.append(
                {
                    "year": year,
                    "round": ix,
                    "circuit": TRACK_IDS[race["Circuit"]["circuitId"]],
                    "date": race["date"],
                    "results": rows,
                }
            )
            save("results.json", saved)
            ix += 1
            time.sleep(0.7)
    return f"Through {history()[-1]['date']}"


def slug(x):
    return re.sub(
        "[^a-z0-9]",
        "",
        unicodedata.normalize("NFKD", x).encode("ascii", "ignore").decode().lower(),
    )


def roster():
    teams = {
        "Red Bull Racing": "red_bull",
        "Racing Bulls": "rb",
        "Haas F1 Team": "haas",
        "Aston Martin": "aston_martin",
    }
    drivers = {slug(row["surname"]): ref for ref, row in DRIVERS.items()}
    drivers.update(
        {
            slug(DRIVERS[x["id"]]["surname"]): x["id"]
            for x in history()[-1]["results"]
            if x["id"] in DRIVERS
        }
    )
    html = fetch(F1 + "drivers", html=True)
    seats = {}
    for a in html.select('a[href^="/en/drivers/"]'):
        key = a["href"].split("/")[-1]
        if key == "hall-of-fame":
            continue
        text = a.get_text(" ", strip=True)
        parts = text.split()
        prefix = key.replace("-", " ")
        if slug(" ".join(parts[: len(prefix.split())])) != slug(prefix):
            continue
        n = len(prefix.split())
        name = parts[n - 1]
        team = " ".join(parts[n:])
        if not team:
            continue
        ref = drivers.get(slug(name), key.replace("-", "_"))
        seats[ref] = entry(ref, teams.get(team, team.lower().replace(" ", "_")), name)
    counts = Counter(d["team"] for d in seats.values())
    if not 20 <= len(seats) <= 26 or set(counts.values()) != {2}:
        raise ValueError("Incomplete driver directory")
    save("roster.json", list(seats.values()))
    return f"{len(seats)} seats"


def headlines(source):
    url = FIA if source == "FIA" else F1 + "latest"
    section = (
        "/system/files/decision-document/" if source == "FIA" else "/en/latest/article/"
    )
    page = fetch(url, html=True)
    found = {}
    for a in page.select("a[href]"):
        href = urljoin(url, a["href"])
        loc = urlparse(href)
        if (
            loc.scheme != "https"
            or loc.netloc != urlparse(url).netloc
            or not loc.path.startswith(section)
        ):
            continue
        title = " ".join(a.stripped_strings)[:220]
        if title:
            found[href] = {"source": source, "title": title, "url": href}
    if not found:
        raise ValueError("No links")
    save(source + ".json", list(found.values())[:100])
    return f"{len(found)} items"


def weather():
    event = next((x for x in calendar() if x["date"] >= date.today().isoformat()), None)
    if not event or (date.fromisoformat(event["date"]) - date.today()).days > 13:
        return "Outside 14-day horizon"
    tr = TRACKS[event["circuit"]]
    daily = fetch(
        WEATHER,
        {
            "latitude": tr["lat"],
            "longitude": tr["lng"],
            "daily": "precipitation_probability_max,temperature_2m_max,wind_speed_10m_max",
            "timezone": "auto",
            "forecast_days": 14,
        },
    )["daily"]
    i = daily["time"].index(event["date"])
    save(
        "weather.json",
        {
            "date": event["date"],
            "rain": int(daily["precipitation_probability_max"][i]),
            "temp": daily["temperature_2m_max"][i],
            "wind": daily["wind_speed_10m_max"][i],
            "issued": utc(),
        },
    )
    return "Open-Meteo daily outlook"


def sprint_results():
    today = date.today()
    for event in calendar():
        if (
            event["sprint"]
            and 0 <= (date.fromisoformat(event["date"]) - today).days <= 2
        ):
            results = races(f"{event['year']}/{event['round']}/sprint")
            if results:
                points = {
                    x["Driver"]["driverId"]: float(x["points"])
                    for x in results[0]["SprintResults"]
                }
                save("sprint.json", {"date": event["date"], "points": points})
                return "Sprint classified"
    return "No pending Sprint result"


def refresh():
    from .bulletins import update_grid
    from .sessions import backfill, update_session

    status = read("status.json", {})
    for name, func in [
        ("Schedule", update_calendar),
        ("Results", update_results),
        ("Entries", roster),
        ("Formula 1", lambda: headlines("F1")),
        ("FIA", lambda: headlines("FIA")),
        ("Grid", update_grid),
        ("Weather", weather),
        ("Sprint", sprint_results),
        ("Timing", update_session),
        ("Weekend", backfill),
    ]:
        try:
            info = func()
            status[name] = {"info": info, "updated": utc(), "error": False}
        except (
            requests.RequestException,
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            AttributeError,
        ) as exc:
            LOG.warning("%s unavailable (%s)", name, exc)
            status[name] = {
                "info": "Unavailable · last snapshot retained",
                "updated": status.get(name, {}).get("updated"),
                "error": True,
            }
        save("status.json", status)
    return status
