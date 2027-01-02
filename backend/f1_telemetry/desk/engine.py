"""Build a consistent in-memory view from completed results and scoped overrides."""

import json
from datetime import date

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .bulletins import match_grid
from .pace import train
from .sessions import evidence
from .simulation import Scenario, championship, race
from .store import STATIC, TRACKS, calendar, entry, history, read

MAPS = json.loads((STATIC / "maps.json").read_text())


class Seat(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern=r"^[a-z0-9_]{1,60}$")
    team: str = Field(pattern=r"^[a-z0-9_]{1,50}$")
    name: str = Field(max_length=50)
    code: str = Field(pattern=r"^[A-Z]{3}$")


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source: str = Field(min_length=1, max_length=240)
    entries: list[Seat] = Field(default_factory=list, max_length=26)
    scenario: Scenario = Field(default_factory=Scenario)


class Desk:
    def __init__(self):
        self.calendar = calendar()
        self.year = self.calendar[0]["year"]
        self.history = history()
        self.completed = [e for e in self.history if e["year"] == self.year]
        self.remaining = self.calendar[len(self.completed) :]
        self.entries = read("roster.json") or [
            entry(d["id"], d["team"]) for d in self.history[-1]["results"]
        ]
        self.models = train(self.history)
        self.conditions = {}
        self.decisions = {}
        self.sessions = sorted(
            read("sessions.json", {}).values(), key=lambda x: x["start"], reverse=True
        )
        self.official = read("official.json", {})
        self.weather = read("weather.json", {})
        sprint = read("sprint.json", {})
        for e in self.remaining:
            evidence_set = evidence(e)
            if e["date"] == sprint.get("date"):
                evidence_set["sprint_points"] = sprint["points"]
            for s in self.sessions:
                if (
                    s["kind"] == "Race"
                    and s["start"][:10] < e["date"]
                    and any(
                        h["date"] == s["start"][:10] and h["circuit"] == e["circuit"]
                        for h in self.history
                    )
                ):
                    evidence_set["reference"] = read(f"session-{s['key']}.json")
                    break
            self.conditions[e["round"]] = evidence_set
            override = read(f"decision-{self.year}-{e['round']}.json")
            if override:
                self.decisions[e["round"]] = Decision.model_validate(override)
        self.season = championship(
            self.models,
            self.remaining,
            self.entries,
            self.completed,
            lambda e: self.conditions[e["round"]],
            self.setup,
        )
        self.news = read("F1.json", []) + read("FIA.json", [])
        self.status = read("status.json", {})

    def setup(self, event, entries, custom=None):
        decision = self.decisions.get(event["round"])
        if decision and decision.entries:
            entries = [entry(d.id, d.team, d.name, d.code) for d in decision.entries]
        options = decision.scenario if decision else Scenario()
        scenario = options.model_copy()
        if custom:
            scenario = Scenario.model_validate(
                {**options.model_dump(), **custom.model_dump(exclude_unset=True)}
            )
        if scenario.rain is None and self.weather.get("date") == event["date"]:
            scenario.rain = self.weather["rain"]
        if scenario.exclude:
            scenario.grid = [key for key in scenario.grid if key != scenario.driver]
            entries = [d for d in entries if d["id"] != scenario.driver]
        if len(entries) < 2 or len({d["id"] for d in entries}) != len(entries):
            raise ValueError("A unique driver is required in every seat")
        observed = (
            self.conditions[event["round"]].get("Qualifying", {}).get("order", [])
        )
        lookup = {d["code"]: d["id"] for d in entries}
        if not scenario.grid and self.official.get("date") == event["date"]:
            scenario.grid = match_grid(self.official["rows"], entries)
        if not scenario.grid and observed and set(observed) == set(lookup):
            scenario.grid = [lookup[x] for x in observed]
        return entries, scenario

    def view(self, number=0, custom=None):
        if not number:
            number = (
                self.remaining[0]["round"] if self.remaining else len(self.calendar)
            )
        if not 1 <= number <= len(self.calendar):
            raise ValueError("Unknown round")
        event = self.calendar[number - 1]
        circuit = event["circuit"]
        track = TRACKS[circuit]
        forecast = None
        results = []
        if event in self.remaining:
            seats, scenario = self.setup(event, self.entries, custom)
            forecast, _ = race(
                self.models,
                event,
                seats,
                np.random.default_rng(1729),
                5000,
                scenario,
                self.conditions[number],
            )
            forecast["gridSource"] = (
                "Official override"
                if scenario.grid
                and self.decisions.get(number)
                and self.decisions[number].scenario.grid
                else "FIA starting grid"
                if self.official.get("date") == event["date"]
                and scenario.grid
                and match_grid(self.official["rows"], seats)
                else "Qualifying order"
                if scenario.grid
                else "Projected grid"
            )
            forecast["sprintUsed"] = bool(self.conditions[number].get("Sprint"))
            forecast["decision"] = (
                self.decisions[number].source if number in self.decisions else None
            )
            forecast["qualifying"] = (
                self.conditions[number].get("Qualifying", {}).get("order", [])
            )
        else:
            results = [
                {**entry(x["id"], x["team"]), **x}
                for x in sorted(
                    self.completed[number - 1]["results"], key=lambda d: d["finish"]
                )
            ]
        return {
            "event": event,
            "track": track,
            "layout": MAPS.get(str(circuit)),
            "calendar": self.calendar,
            "forecast": forecast,
            "results": results,
            "season": self.season,
            "entries": self.entries,
            "status": self.status,
            "news": self.news,
            "sessions": self.sessions,
            "weather": self.weather
            if self.weather.get("date") == event["date"]
            else None,
            "through": self.history[-1]["date"],
            "completed": len(self.completed),
            "today": date.today().isoformat(),
            "directory": bool(read("roster.json")),
        }
