"""Free, optional FastF1 recording. Publish only the timing fields the screen needs."""

import ast
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

from .store import CACHE, read, save, utc


def parse(line):
    if len(line) > 1_000_000:
        return None
    try:
        topic, payload, stamp = ast.literal_eval(line)
        if isinstance(payload, str):
            payload = json.loads(payload)
        if isinstance(payload, dict):
            return topic, payload, stamp
    except (ValueError, TypeError, SyntaxError, RecursionError):
        return None


def apply(state, topic, payload):
    if topic == "SessionInfo":
        state["meeting"] = payload.get("Meeting", {}).get(
            "Name", state.get("meeting", "")
        )
        state["session"] = payload.get("Name", state.get("session", ""))
    elif topic == "LapCount":
        state.update(
            lap=payload.get("CurrentLap", state.get("lap")),
            total=payload.get("TotalLaps", state.get("total")),
        )
    elif topic == "TrackStatus":
        state["flag"] = payload.get("Message", "")
    elif topic == "WeatherData":
        state["temp"] = payload.get("TrackTemp", state.get("temp"))
    elif topic in ("TimingData", "DriverList"):
        lines = payload.get("Lines", {}) if topic == "TimingData" else payload
        if not isinstance(lines, dict):
            return
        for number, driver in lines.items():
            if not str(number).isdigit() or not isinstance(driver, dict):
                continue
            row = state.setdefault("drivers", {}).setdefault(number, {})
            for k in ("Position", "Tla", "GapToLeader", "InPit", "Retired"):
                if k in driver:
                    row[k] = driver[k]
    else:
        return
    state["updated"] = utc()


def snapshot():
    data = read("timing.json", {})
    if (
        not data
        or (datetime.now(UTC) - datetime.fromisoformat(data["updated"])).total_seconds()
        > 60
    ):
        return {}
    return data


def record():
    from fastf1.livetiming.client import SignalRClient

    CACHE.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=CACHE) as tmp:
        path = Path(tmp) / "feed.txt"
        path.touch()
        client = SignalRClient(str(path), no_auth=True)
        client.topics = [
            "SessionInfo",
            "TimingData",
            "DriverList",
            "TrackStatus",
            "LapCount",
            "WeatherData",
            "Heartbeat",
        ]
        thread = Thread(target=client.start, daemon=True)
        thread.start()
        state = {}
        with path.open() as stream:
            while thread.is_alive():
                dirty = False
                for line in stream:
                    msg = parse(line)
                    if msg:
                        apply(state, *msg[:2])
                        dirty = True
                if dirty and state.get("updated"):
                    save("timing.json", state)
                time.sleep(2)
        if not state.get("drivers"):
            raise SystemExit(
                "No public timing received. Archived sessions remain available."
            )
