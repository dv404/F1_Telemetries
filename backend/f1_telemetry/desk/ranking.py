"""Race-grouped softmax regression fitted from complete, time-ordered fields."""

from collections import defaultdict

import numpy as np


class Ranker:
    def __init__(self):
        self.form = defaultdict(list)
        self.training = []
        self.weights = None

    def features(self, rows, year):
        values = []
        for row in rows:
            parts = []
            for kind in ("id", "team"):
                records = self.form[kind, row[kind]]
                count = 6 if kind == "id" else 12
                recent = [v for _, v in records[-count:]]
                season = [v for y, v in records[-50:] if y == year]
                # Shrink season averages toward neutral until observations arrive.
                for sample in (recent, season):
                    parts.extend(sum(sample, start=np.zeros(8)) / (len(sample) + 1))
                # The most recent event captures step changes in car performance.
                last = records[-count // 6 :]
                parts.extend(
                    sum((v for _, v in last), start=np.zeros(8)) / max(1, len(last))
                )
            values.append(parts)
        return np.array(values)

    @staticmethod
    def grid_features(grid):
        return np.column_stack(
            [grid == 1, grid <= 2, grid <= 4, 1 / np.sqrt(grid), grid / 20]
        )

    def observe(self, event, qualifying):
        rows = event["results"]
        if event["year"] < 2000:
            return
        x = self.features(rows, event["year"])
        grid = np.array([r["grid"] or len(rows) for r in rows])
        winners = np.array(
            [[qualifying[r["id"]] == 1, r["finish"] == 1] for r in rows], float
        )
        if winners.sum(axis=0).min() == 1 and winners.sum() == 2:
            self.training.append((x, self.grid_features(grid), winners))
        for r in rows:
            pos = r["finish"]
            q = qualifying[r["id"]]
            record = (
                event["year"],
                np.array(
                    [
                        1 - pos / len(rows),
                        1 - q / len(rows),
                        pos == 1,
                        q == 1,
                        pos <= 3,
                        q <= 3,
                        1 / pos,
                        1 / q,
                    ]
                ),
            )
            for kind in ("id", "team"):
                self.form[kind, r[kind]].append(record)

    def fit(self):
        if len(self.training) < 40:
            return
        features, grids, labels = zip(*self.training)
        starts = np.cumsum([0] + [len(x) for x in features[:-1]])
        group = np.repeat(np.arange(len(features)), [len(x) for x in features])
        x = np.column_stack([np.vstack(features), np.vstack(grids)])
        y = np.vstack(labels)[:, [0, 1, 1]]
        weights = np.zeros((x.shape[1], 3))
        for step in range(150):
            logits = x @ weights
            exp = np.exp(logits - np.maximum.reduceat(logits, starts, axis=0)[group])
            probs = exp / np.add.reduceat(exp, starts, axis=0)[group]
            grad = (x.T @ (y - probs) - 2 * weights) / len(features)
            weights += grad * (0.48 / (1 + 0.012 * step))
            weights[-5:, :2] = 0
        self.weights = weights

    def signals(self, rows, year):
        if self.weights is None:
            return np.zeros((len(rows), 3)), np.zeros(5)
        return self.features(rows, year) @ self.weights[:-5], self.weights[-5:, 2]
