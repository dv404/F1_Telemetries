"""Walk the 2026 calendar using timestamped, locally reproducible evidence."""

import json
from datetime import datetime

import numpy as np

from .pace import train
from .simulation import Scenario, race
from .store import STATIC, entry, history, save, utc


def grid_order(seats, order):
    codes = {d["code"]: d["id"] for d in seats}
    if (
        len(order) < len(seats) - 4
        or len(order) != len(set(order))
        or not set(order) <= set(codes)
    ):
        return []
    return [codes[c] for c in order] + sorted(codes[c] for c in codes if c not in order)


def weekend_inputs(snapshot):
    before_quali = datetime.fromisoformat(snapshot["quali_start"])
    before_race = datetime.fromisoformat(snapshot["start"])
    if (
        not datetime.fromisoformat(snapshot["practice_end"])
        < before_quali
        < datetime.fromisoformat(snapshot["quali_end"])
        < before_race
    ):
        raise ValueError("Invalid practice or qualifying cutoff")
    early = {
        "Practice": {
            "start": snapshot["practice_end"],
            "drivers": [
                {"code": code, "best": v[0], "pace": v[1], "wear": None}
                for code, v in snapshot["practice"].items()
            ],
        }
    }
    if (
        snapshot["sprint"]
        and datetime.fromisoformat(snapshot["sprint_end"]) < before_quali
    ):
        early["Sprint"] = {"order": snapshot["sprint"]}
    published = datetime.fromisoformat(snapshot["published"])
    if not before_quali < published < before_race:
        raise ValueError("Invalid FIA cutoff")
    return early, snapshot["grid"]


def predict(models, event, seats, scenario, evidence):
    forecast, _ = race(
        models, event, seats, np.random.default_rng(1729), 5000, scenario, evidence
    )
    return forecast["rows"]


def score(rows, winner, key="win"):
    pick = max(rows, key=lambda x: x[key])
    return {
        "pick": pick["code"],
        "p": pick[key],
        "hit": pick["code"] == winner,
        "brier": sum((x[key] - int(x["code"] == winner)) ** 2 for x in rows),
    }


def replay():
    events = history()
    prior = [e for e in events if e["year"] <= 2025]
    results = {e["date"]: e for e in events if e["year"] == 2026}
    snapshots = json.loads((STATIC / "weekends-2026.json").read_text())
    models = train(prior)
    records = []
    last = prior[-1]
    for i, s in enumerate(snapshots, 1):
        event = results[s["day"]]
        if last["date"] >= event["date"] or event["round"] != i:
            raise ValueError("Calendar out of sequence")
        # Pass calendar metadata only. Outcomes stay outside all three prediction calls.
        meta = {k: event[k] for k in ("year", "round", "date", "circuit")}
        seats = sorted(
            [entry(ref, team, code=code) for code, (ref, team) in s["seats"].items()],
            key=lambda x: x["id"],
        )
        opening = (
            seats
            if i == 1
            else sorted(
                [entry(d["id"], d["team"]) for d in last["results"]],
                key=lambda x: x["id"],
            )
        )
        initial = predict(models, meta, opening, Scenario(), {})
        evidence, official = weekend_inputs(s)
        practice = predict(models, meta, seats, Scenario(), evidence)
        order = grid_order(seats, official)
        if not order:
            raise ValueError("Grid mismatch")
        final = predict(models, meta, seats, Scenario(grid=order), evidence)

        winner = next(d["id"] for d in event["results"] if d["finish"] == 1)
        actual = next(d["code"] for d in seats if d["id"] == winner)
        pole = s["qualifying"][0]
        records.append(
            {
                "round": i,
                "date": s["day"],
                "venue": s["venue"],
                "trainedThrough": last["date"],
                "winner": actual,
                "qualifying": pole,
                "grid": official[0],
                "early": score(initial, actual),
                "practice": score(practice, actual),
                "pole": score(practice, pole, "pole"),
                "post": score(final, actual),
                "sessions": s["sessions"],
                "url": s["url"],
                "published": s["published"],
                "unlisted": len(seats) - len(official),
                "sprint": bool(s["sprint"]),
                "updates": [
                    u
                    for u in s["updates"]
                    if datetime.fromisoformat(u["issued"])
                    < datetime.fromisoformat(s["published"])
                ],
            }
        )
        print(
            f"R{i:02} {s['venue']}   early {records[-1]['early']['pick']}   practice {records[-1]['practice']['pick']}   grid {records[-1]['post']['pick']}   winner {actual}",
            flush=True,
        )
        for j, m in enumerate(models):
            m.update(event, j == 0)
        models[0].ranker.fit()
        last = event
    metrics = {
        k: {
            "hits": sum(x[k]["hit"] for x in records),
            "brier": round(float(np.mean([x[k]["brier"] for x in records])), 4),
        }
        for k in ("early", "practice", "post", "pole")
    }
    metrics["front"] = sum(x["grid"] == x["winner"] for x in records)
    report = {
        "created": utc(),
        "count": len(records),
        "metrics": metrics,
        "races": records,
    }
    save("replay-2026.json", report)
    return metrics
