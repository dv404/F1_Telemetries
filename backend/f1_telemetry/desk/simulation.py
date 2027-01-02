"""Vectorised weekend and season draws. Each row is one possible future."""

from collections import defaultdict
from statistics import median

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from ..config import MODERN_POINTS_TABLE
from .store import entry

POINTS = np.array([0, *MODERN_POINTS_TABLE.values()])


class Scenario(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    rain: int | None = Field(default=None, ge=0, le=100)
    driver: str = Field(default="", max_length=60)
    team: str = Field(default="", max_length=50)
    penalty: int = Field(default=0, ge=0, le=26)
    gain: float = Field(default=0, ge=-1, le=1)
    stops: int = Field(default=0, ge=0, le=3)
    exclude: bool = False
    caution: int = Field(default=30, ge=0, le=100)
    minimum_stops: int = Field(default=1, ge=0, le=3)
    grid: list[str] = Field(default_factory=list, max_length=26)


def ranks(scores):
    return (-scores).argsort(axis=1).argsort(axis=1) + 1


def race(models, event, entries, rng, n, scenario=None, evidence=None, form=None):
    scenario = scenario or Scenario()
    evidence = evidence or {}
    size = len(entries)
    ids = [d["id"] for d in entries]
    teams = [d["team"] for d in entries]
    index = [teams.index(t) for t in teams]
    shape = (n, size)
    estimates = [[model.estimate(d, event) for d in entries] for model in models]
    q, r = [np.array([x["strength"] for x in states]) for states in estimates]
    uncertainty = np.array([x["uncertainty"] for x in estimates[1]])
    gain = np.array([scenario.gain if team == scenario.team else 0.0 for team in teams])
    ranker = models[0].ranker
    signals, grid_coefs = ranker.signals(entries, event["year"])
    if ranker.weights is not None:
        signals -= signals.mean(axis=0)
        q = 0.58 * q + 0.245 * signals[:, 0]
        r = 0.58 * r + 0.245 * signals[:, 1]
    q += gain
    r += gain
    practice = evidence.get("Practice", {}).get("drivers", [])
    for attr, strength, weight in (
        ("best", q, 0.54),
        ("best", r, 0.31),
        ("pace", r, 0.12),
    ):
        order = sorted(practice, key=lambda x: x[attr])
        lookup = {
            d["code"]: 1.5 - 3 * i / max(1, len(order) - 1) for i, d in enumerate(order)
        }
        # A close front pack should have similar strength. Use observed gaps as well as ranks.
        if order and attr == "best":
            fastest = order[0][attr]
            for d in order:
                gap = (d[attr] - fastest) / fastest
                lookup[d["code"]] = 0.5 * lookup[d["code"]] + 0.5 * max(
                    -1.5, 1.65 - 200 * gap
                )
        for j, d in enumerate(entries):
            if d["code"] in lookup:
                strength[j] = (1 - weight) * strength[j] + weight * lookup[d["code"]]
    # Sprints finish before GP qualifying. Never infer them from weekend points.
    sprint_order = evidence.get("Sprint", {}).get("order", [])
    if sprint_order:
        for j, d in enumerate(entries):
            if d["code"] in sprint_order:
                pace = 1.6 - 3.2 * sprint_order.index(d["code"]) / max(
                    1, len(sprint_order) - 1
                )
                r[j] = 0.65 * r[j] + 0.35 * pace
                q[j] = 0.78 * q[j] + 0.22 * pace
    # A recent result carries less incremental evidence once the weekend starts.
    if not practice and not scenario.grid:
        for j, d in enumerate(entries):
            recent = ranker.form["id", d["id"]][-2:]
            reciprocal = sum(v[6] for year, v in recent if year == event["year"]) / 2
            r[j] += 0.80 * reciprocal
            q[j] += 0.32 * reciprocal
    if form is None:
        form = rng.normal(size=shape)
    # Independent driver and constructor effects. Both drivers share one car draw.
    shared = uncertainty * (0.55 * rng.normal(size=shape)[:, index] + 0.4 * form)
    weekend = shared + 0.16 * rng.normal(size=shape)[:, index]
    pole = ranks(q + weekend + 0.41 * rng.normal(size=shape))
    grid = pole.copy()
    if scenario.grid:
        if sorted(scenario.grid) != sorted(ids):
            raise ValueError("Grid must list each active driver once")
        grid[:] = [scenario.grid.index(key) + 1 for key in ids]
    if scenario.driver in ids and scenario.penalty:
        j = ids.index(scenario.driver)
        old = grid[:, j : j + 1].copy()
        target = np.minimum(size, old + scenario.penalty)
        grid -= ((grid > old) & (grid <= target)).astype(int)
        grid[:, j] = target[:, 0]
    rain = 20 if scenario.rain is None else scenario.rain
    wet = rng.random((n, 1)) < rain / 100
    caution = rng.random((n, 1)) < (scenario.caution / 100 + 0.23 * wet)
    past = evidence.get("reference", {}).get("drivers", [])
    pit = [x[1] for d in past for x in d["pits"] if x[1] and 12 < x[1] < 45]
    loss = median(pit) if pit else 22.0
    crew = defaultdict(list)
    for d in past:
        for stop in d["pits"]:
            if stop[2] and stop[2] < 8:
                crew[d["team"].lower()].append(stop[2])
    pit_delta = np.array(
        [median(crew[d["constructor"].lower()] or [2.6]) - 2.6 for d in entries]
    )
    slopes = {d["code"]: d["wear"] for d in practice if d["wear"] is not None}
    wear = np.clip([0.095 + slopes.get(d["code"], 0) for d in entries], 0.035, 0.24)
    laps = max([x[0] for d in past for x in d["times"]], default=58)
    two_stop = np.clip(
        0.4 + 3 * (wear - 0.095) + (22 - loss) * 0.02 + 0.23 * wet, 0.12, 0.9
    )
    stops = 1 + (rng.random(shape) < two_stop).astype(int)
    if scenario.driver in ids and scenario.stops:
        stops[:, ids.index(scenario.driver)] = scenario.stops
    stops = np.maximum(stops, scenario.minimum_stops)
    # Approximate time lost to tire wear by summing a linear slope over equal stints.
    wear_cost = wear * laps * laps / (2 * (stops + 1))
    pit_cost = (
        stops * (loss + pit_delta + rng.normal(0, 1.5, shape)) * (1 - 0.33 * caution)
    )
    history = models[1].hold[event["circuit"]][-120:]
    movement = (sum(history) + 4) / (len(history) + 20)
    grid_weight = np.clip(0.70 - movement, 0.30, 0.68)
    grid_pace = 1.6 - 3.2 * (grid - 1) / (size - 1)
    ability = r + weekend
    score = (1 - grid_weight) * ability + grid_weight * grid_pace
    if ranker.weights is not None:
        grid_logits = (ranker.grid_features(grid.reshape(-1)) @ grid_coefs).reshape(
            shape
        )
        conditional = grid_logits + signals[:, 2]
        # In a known grid the conditional win model is the strongest signal.
        # The projected grid is itself noisy, so rely more on field pace there.
        if scenario.grid:
            score = 0.42 * score + 0.34 * conditional
        else:
            score = 0.80 * score + (0.06 if practice else 0.11) * conditional
    score -= (wear_cost + pit_cost) / (max(35, laps) * 1.3)
    score += rng.normal(size=shape) * (0.31 + 0.19 * wet + 0.085 * caution)
    risk = np.array([x["incidents"] for x in estimates[1]])
    incident = rng.random(shape) < risk * (1 + 0.45 * wet)
    finish = ranks(score - incident * 3)
    points = np.where(finish <= 10, POINTS[np.minimum(finish, 10)], 0)
    sprint = np.zeros(shape)
    if event.get("sprint"):
        sprint = np.maximum(
            0, 9 - ranks(0.65 * ability + 0.35 * q + 0.50 * rng.normal(size=shape))
        )
    if evidence.get("sprint_points"):
        sprint[:] = [evidence["sprint_points"].get(key, 0) for key in ids]
    results = []
    for i, d in enumerate(entries):
        results.append(
            dict(
                **d,
                **estimates[1][i],
                quali=q[i],
                race=r[i],
                pole=float(np.mean(pole[:, i] == 1)),
                grid=float(grid[:, i].mean()),
                win=float(np.mean(finish[:, i] == 1)),
                podium=float(np.mean(finish[:, i] <= 3)),
                finish=float(finish[:, i].mean()),
                points=float(points[:, i].mean()),
                stops=float(stops[:, i].mean()),
                incident=float(incident[:, i].mean()),
                sprint=float(sprint[:, i].mean()),
            )
        )
    return {
        "rows": sorted(results, key=lambda x: -x["win"]),
        "rain": rain,
        "loss": round(loss, 1),
        "laps": laps if past else None,
        "simulations": n,
        "gridKnown": bool(scenario.grid),
        "reference": evidence.get("reference", {}).get("year"),
        "practice": evidence.get("Practice", {}).get("start"),
    }, points + sprint


def championship(models, remaining, entries, completed, conditions, overrides, n=2000):
    rng = np.random.default_rng(47)
    current = defaultdict(float)
    constructors = defaultdict(float)
    drivers = {d["id"]: d for d in entries}
    for e in completed:
        for row in e["results"]:
            current[row["id"]] += row["points"]
            constructors[row["team"]] += row["points"]
            drivers.setdefault(row["id"], entry(row["id"], row["team"]))
    totals = defaultdict(lambda: np.zeros(n))
    teams = defaultdict(lambda: np.zeros(n))
    form = {}

    for event in remaining:
        seats, scenario = overrides(event, entries)
        for d in seats:
            drivers[d["id"]] = d
            if d["id"] not in form:
                form[d["id"]] = rng.normal(size=n)
        _, scores = race(
            models,
            event,
            seats,
            rng,
            n,
            scenario,
            conditions(event),
            np.column_stack([form[d["id"]] for d in seats]),
        )
        for i, d in enumerate(seats):
            totals[d["id"]] += scores[:, i]
            teams[d["team"]] += scores[:, i]

    def table(scores, actual, is_team):
        keys = sorted(set(scores) | set(actual))
        if not keys:
            return []
        points = np.array([scores[k] + actual[k] for k in keys])
        tied = points == points.max(axis=0)
        shares = tied / tied.sum(axis=0)
        output = []
        for i, key in enumerate(keys):
            label = (
                {"name": entry("", key)["constructor"], "team": key}
                if is_team
                else drivers[key]
            )
            output.append(
                dict(
                    **label,
                    current=actual[key],
                    expected=float(points[i].mean()),
                    chance=float(shares[i].mean()),
                    low=int(np.percentile(points[i], 10)),
                    high=int(np.percentile(points[i], 90)),
                )
            )
        return sorted(output, key=lambda x: (-x["chance"], -x["expected"]))

    return {
        "drivers": table(totals, current, False),
        "teams": table(teams, constructors, True),
        "remaining": len(remaining),
        "simulations": n,
    }
