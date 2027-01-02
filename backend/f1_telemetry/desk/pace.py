"""Sequential approximate Gaussian inference for relative qualifying and race strength."""

from collections import defaultdict
from dataclasses import dataclass
from math import sqrt
from statistics import mean

from .ranking import Ranker


@dataclass
class Rating:
    value: float
    variance: float
    year: int

    def advance(self, year, car):
        if year > self.year:
            gap = year - self.year
            self.value *= (0.67 if car else 0.93) ** gap
            self.variance = min(0.38, self.variance + gap * (0.14 if car else 0.035))
            self.year = year


def qualifying(rows):
    # Only the final session can decide pole on pace. Grid fills missing ranks.
    times = sorted((x["q3"], x["id"]) for x in rows if x["q3"] > 0)
    leaders = (
        {driver: i + 1 for i, (_, driver) in enumerate(times)}
        if len(times) >= 5
        else {}
    )
    order = sorted(
        rows,
        key=lambda x: leaders.get(x["id"], len(leaders) + (x["grid"] or len(rows))),
    )
    return {x["id"]: i + 1 for i, x in enumerate(order)}


class Pace:
    def __init__(self):
        self.ranker = Ranker()
        self.drivers = {}
        self.cars = {}
        self.fit = defaultdict(list)
        self.starts = defaultdict(int)
        self.risk = defaultdict(list)
        self.hold = defaultdict(list)

    def states(self, row, year):
        driver = self.drivers.setdefault(row["id"], Rating(0, 0.16, year))
        car = self.cars.setdefault(row["team"], Rating(0, 0.32, year))
        driver.advance(year, False)
        car.advance(year, True)
        return driver, car

    def update(self, event, quali):
        year = event["year"]
        circuit = event["circuit"]
        rows = event["results"]
        ranks = qualifying(rows) if quali else {x["id"]: x["finish"] for x in rows}
        if quali:
            self.ranker.observe(event, ranks)
        field = len(rows)
        if field < 2:
            return
        # Freeze both teammates' priors until all residuals have been computed.
        errors = defaultdict(list)
        noise = 0.32 if quali else 0.65
        for row in rows:
            key = row["id"]
            team = row["team"]
            driver, car = self.states(row, year)
            target = 1.6 - 3.2 * (ranks[key] - 1) / (field - 1)
            error = max(-1.9, min(1.9, target - driver.value - car.value))
            errors[team].append(error)
            self.starts[key, year] += 1
            self.risk[team].append(
                row["finish"] >= field - 2 and row["grid"] in range(1, field - 4)
            )
            if row["grid"] > 0:
                self.hold[circuit].append(abs(row["finish"] - row["grid"]) / field)
            self.fit["driver", key, circuit].append(error)
            self.fit["team", team, circuit].append(error)
            gain = driver.variance / (driver.variance + car.variance + noise)
            driver.value += gain * error
            driver.variance = driver.variance * (1 - gain) + 0.002
        for team, values in errors.items():
            car = self.cars[team]
            gain = car.variance / (car.variance + (noise + 0.10) / len(values))
            car.value += gain * mean(values)
            car.variance = car.variance * (1 - gain) + 0.011

    def estimate(self, row, event):
        driver, car = self.states(row, event["year"])

        def local(kind, key):
            past = self.fit[kind, key, event["circuit"]][-5:]
            return sum(past) / (len(past) + 7)

        fit = local("driver", row["id"]) + local("team", row["team"])
        risk = self.risk[row["team"]][-40:]
        return {
            "strength": driver.value + car.value + fit,
            "driver": driver.value,
            "car": car.value,
            "fit": fit,
            "uncertainty": sqrt(driver.variance + car.variance),
            "starts": self.starts[row["id"], event["year"]],
            "incidents": (sum(risk) + 2) / (len(risk) + 25),
        }


def train(events):
    q, r = Pace(), Pace()
    for e in events:
        q.update(e, True)
        r.update(e, False)
    q.ranker.fit()
    return q, r
