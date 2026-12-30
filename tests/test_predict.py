"""Tests for race prediction, entity resolution, team-transfer isolation, and coherence."""

import numpy as np
import pandas as pd
import pytest

from f1_telemetry.features import add_within_race_features, compute_post_last_race_states
from f1_telemetry.predict import (
    get_circuit_id,
    get_constructor_id,
    get_driver_id,
    load_reference_data,
    predict_race,
    print_predictions,
)


@pytest.fixture(scope="module")
def ref_data():
    return load_reference_data()


def test_entity_lookups_resolve_recent_entities(ref_data):
    features, drivers, constructors, circuits = ref_data

    ver_id = get_driver_id(drivers, "verstappen", features=features)
    assert drivers.loc[drivers["driverId"] == ver_id, "driverRef"].iloc[0] == "max_verstappen"

    haas_id = get_constructor_id(constructors, "haas", features=features)
    assert constructors.loc[constructors["constructorId"] == haas_id, "constructorRef"].iloc[0] == "haas"

    rb_id = get_constructor_id(constructors, "RB F1 Team", features=features)
    assert constructors.loc[constructors["constructorId"] == rb_id, "constructorRef"].iloc[0] == "rb"

    audi_id = get_constructor_id(constructors, "Audi", features=features)
    assert constructors.loc[constructors["constructorId"] == audi_id, "constructorRef"].iloc[0] == "audi"

    suz_id = get_circuit_id(circuits, "Suzuka", features=features)
    assert circuits.loc[circuits["circuitId"] == suz_id, "circuitRef"].iloc[0] == "suzuka"


def test_constructor_state_separated_from_driver_history(ref_data):
    """Changing a driver's team must change constructor stats (regression test for old bug)."""
    features, drivers, constructors, circuits = ref_data
    states = compute_post_last_race_states(features, circuits, target_year=2027, target_round=1)

    ferrari_id = get_constructor_id(constructors, "Ferrari", features=features)
    cadillac_id = get_constructor_id(constructors, "Cadillac", features=features)
    assert states["constructor_states"][ferrari_id]["con_ewma_pos_pct"] != states["constructor_states"][cadillac_id]["con_ewma_pos_pct"]

    # Predicting Verstappen in Ferrari vs Cadillac must yield meaningfully better predictions in Ferrari
    p_ferrari = predict_race(
        [
            {"driver": "verstappen", "constructor": "Ferrari", "grid": 3},
            {"driver": "norris", "constructor": "McLaren", "grid": 1},
        ],
        "Suzuka",
        target_year=2027,
        target_round=1,
    )
    p_cadillac = predict_race(
        [
            {"driver": "verstappen", "constructor": "Cadillac", "grid": 3},
            {"driver": "norris", "constructor": "McLaren", "grid": 1},
        ],
        "Suzuka",
        target_year=2027,
        target_round=1,
    )
    ver_fer = p_ferrari[p_ferrari["driver_name"] == "verstappen"].iloc[0]
    ver_cad = p_cadillac[p_cadillac["driver_name"] == "verstappen"].iloc[0]
    assert ver_fer["Predicted_Position"] < ver_cad["Predicted_Position"]


def test_pre_vs_post_qualifying_and_probability_coherence():
    entries_pre = [
        {"driver": "verstappen", "constructor": "Red Bull"},
        {"driver": "norris", "constructor": "McLaren"},
        {"driver": "leclerc", "constructor": "Ferrari"},
        {"driver": "hamilton", "constructor": "Ferrari"},
        {"driver": "russell", "constructor": "Mercedes"},
        {"driver": "antonelli", "constructor": "Mercedes"},
        {"driver": "piastri", "constructor": "McLaren"},
        {"driver": "alonso", "constructor": "Aston Martin"},
    ]
    pre_df = predict_race(entries_pre, "Suzuka", target_year=2027, target_round=1)
    assert (pre_df["Prediction_Mode"] == "pre_qualifying").all()
    assert pre_df["Predicted_Q3"].isna().all()
    assert np.isclose(pre_df["Win_Prob"].sum(), 1.0, atol=1e-3)
    assert (pre_df["Podium_Prob"] >= pre_df["Win_Prob"]).all()
    assert (pre_df["Predicted_Points"] >= 0.0).all() and (pre_df["Predicted_Points"] <= 26.0).all()
    assert list(pre_df["Predicted_Rank"]) == list(range(1, len(entries_pre) + 1))

    entries_post = [
        {"driver": "norris", "constructor": "McLaren", "grid": 1, "q1_sec": 88.2, "q2_sec": 87.8},
        {"driver": "verstappen", "constructor": "Red Bull", "grid": 2, "q1_sec": 88.4, "q2_sec": 87.9},
        {"driver": "leclerc", "constructor": "Ferrari", "grid": 3, "q1_sec": 88.6, "q2_sec": 88.1},
        {"driver": "hamilton", "constructor": "Ferrari", "grid": 4, "q1_sec": 88.8, "q2_sec": 88.3},
        {"driver": "rookie_prospect", "constructor": "Williams", "grid": 18, "q1_sec": 89.9},
    ]
    post_df = predict_race(entries_post, "Suzuka", target_year=2027, target_round=1)
    assert (post_df["Prediction_Mode"] == "post_qualifying").all()
    assert np.isclose(post_df["Win_Prob"].sum(), 1.0, atol=1e-3)
    assert (post_df["Podium_Prob"] >= post_df["Win_Prob"]).all()

    # Drivers with q1_sec & q2_sec get realistic Q3 predictions; rookie without q2 gets NaN
    q3_norris = post_df.loc[post_df["driver_name"] == "norris", "Predicted_Q3"].iloc[0]
    assert 85.0 < q3_norris < 91.0
    assert pd.isna(post_df.loc[post_df["driver_name"] == "rookie_prospect", "Predicted_Q3"].iloc[0])


@pytest.mark.parametrize(
    ("mode", "grid_header", "known_grid"),
    [("post_qualifying", "Grid", "1"), ("pre_qualifying", "Exp.Grid", "1.0")],
)
def test_print_predictions_handles_missing_grid(capsys, mode, grid_header, known_grid):
    common = {
        "Prediction_Mode": mode,
        "Predicted_Position": 2.0,
        "Predicted_Points": 18.0,
        "Podium_Prob": 0.8,
        "Win_Prob": 0.4,
        "Predicted_Q3": np.nan,
    }
    predictions = pd.DataFrame([
        dict(common, Predicted_Rank=1, driver_name="norris",
             constructor_name="McLaren", Predicted_Grid=1.0),
        dict(common, Predicted_Rank=2, driver_name="verstappen",
             constructor_name="Red Bull", Predicted_Grid=np.nan),
    ])

    print_predictions(predictions, "Test race")

    lines = capsys.readouterr().out.splitlines()
    assert any(line[39:49].strip() == grid_header for line in lines)
    norris = next(line for line in lines if "norris" in line)
    verstappen = next(line for line in lines if "verstappen" in line)
    assert norris[39:49].strip() == known_grid
    assert verstappen[39:49].strip() == "n/a"
