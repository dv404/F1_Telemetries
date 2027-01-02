import json
from datetime import datetime

import pytest
from f1_telemetry.desk.bulletins import final_grid, match_grid, read_grid
from f1_telemetry.desk.replay import grid_order, weekend_inputs
from f1_telemetry.desk.store import STATIC, entry


def test_archived_evidence_cutoffs():
    events = json.loads((STATIC / "weekends-2026.json").read_text())
    report = json.loads((STATIC / "replay-2026.json").read_text())
    assert len(events) == len(report["races"]) == 23
    for event, record in zip(events, report["races"], strict=True):
        practice, grid = weekend_inputs(event)
        assert "Qualifying" not in practice
        assert grid[0] == record["grid"]
        assert record["trainedThrough"] < event["day"] == record["date"]
        assert all(u["issued"] < record["published"] for u in record["updates"])
        with pytest.raises(ValueError):
            weekend_inputs(dict(event, published=event["start"]))
        with pytest.raises(ValueError):
            weekend_inputs(dict(event, practice_end=event["start"]))


def test_final_grid_publication():
    doc = {"title": "Doc 55 - Final Starting Grid Published on 08.03.26 04:00 CET"}
    assert (
        final_grid([doc], "2026-03-08", datetime.fromisoformat("2026-03-08T02:59:00Z"))
        is None
    )
    assert (
        final_grid([doc], "2026-03-08", datetime.fromisoformat("2026-03-08T03:01:00Z"))
        == doc
    )
    with pytest.raises(ValueError):
        read_grid("https://example.com/anything.pdf")


def test_grid_mapping_and_duplicates():
    seats = [entry("norris", "mclaren"), entry("hamilton", "ferrari")]
    assert match_grid(
        [(44, "Lewis HAMILTON Ferrari"), (1, "Lando NORRIS McLaren")], seats
    ) == ["hamilton", "norris"]
    assert grid_order(seats, ["HAM", "NOR"]) == ["hamilton", "norris"]
    assert not grid_order(seats, ["HAM", "HAM"])
    assert not match_grid([(44, "Lewis Hamilton"), (3, "Lewis Hamilton")], seats)
