"""Sequential backtest. Fit only after issuing predictions for each race."""

import hashlib
import json

import numpy as np

from .. import __version__
from .pace import train
from .simulation import Scenario, race
from .store import entry, history, save, utc


def evaluate(first=2024):
    events = history()
    if first < 2001 or first > events[-1]["year"]:
        raise ValueError("Choose a year from 2001 through the last completed season")
    models = train([e for e in events if e["year"] < first])
    records = []
    previous = None
    for event in events:
        if event["year"] < first:
            previous = event
            continue
        field = sorted(event["results"], key=lambda x: x["id"])
        seats = [entry(x["id"], x["team"]) for x in field]
        grid = [x["id"] for x in sorted(field, key=lambda x: x["grid"] or 99)]
        winner = next(x["id"] for x in field if x["finish"] == 1)
        last = min(previous["results"], key=lambda d: d["finish"])["id"]
        rec = {
            "date": event["date"],
            "winner": winner,
            "previous": last,
            "grid": grid[0],
        }
        for label, options in [("pre", Scenario()), ("post", Scenario(grid=grid))]:
            result, _ = race(
                models, event, seats, np.random.default_rng(1729), 5000, options
            )
            rows = result["rows"]
            rec[label] = rows[0]["id"]
            rec[label + "_brier"] = sum(
                (x["win"] - int(x["id"] == winner)) ** 2 for x in rows
            )
            if label == "pre":
                q3 = [x for x in field if x["q3"] > 0]
                if len(q3) >= 5:
                    rec["qualifying"] = min(q3, key=lambda d: d["q3"])["id"]
                    rec["pole"] = max(rows, key=lambda x: x["pole"])["id"]
        records.append(rec)
        for i, m in enumerate(models):
            m.update(event, i == 0)
        previous = event
    if not records:
        raise ValueError("No races to evaluate")
    metrics = {
        key: sum(x[key] == x["winner"] for x in records) / len(records)
        for key in ["previous", "grid", "pre", "post"]
    }
    for key in ["pre_brier", "post_brier"]:
        metrics[key] = float(np.mean([x[key] for x in records]))
    pole = [x for x in records if "pole" in x]
    metrics["pole_count"] = len(pole)
    metrics["pole_accuracy"] = (
        sum(x["pole"] == x["qualifying"] for x in pole) / len(pole) if pole else None
    )
    report = {
        "count": len(records),
        "start": records[0]["date"],
        "end": records[-1]["date"],
        "version": __version__,
        "timestamp": utc(),
        "data": hashlib.sha256(json.dumps(events, sort_keys=True).encode()).hexdigest(),
        "metrics": metrics,
    }
    save("backtest.json", dict(**report, races=records))
    return report
