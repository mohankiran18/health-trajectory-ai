import pandas as pd
import pytest

from backend.app.services.trajectory import build_feature_row, window_to_feature_vector
from backend.app.services.model_store import ModelStore


def test_build_feature_row_computes_expected_features():
    df = pd.DataFrame([
        {
            "TotalSteps": 1000,
            "Calories": 200,
            "VeryActiveMinutes": 30,
            "SedentaryMinutes": 1320,
            "TotalMinutesAsleep": 400,
            "hr_mean": 70,
            "hr_std": 5,
        }
        for _ in range(5)
    ])

    row = build_feature_row(df)
    assert row["TotalSteps__mean"] == 1000.0
    assert row["hr_mean__slope"] == pytest.approx(0.0)
    assert row["stress_indicator"] == pytest.approx(0.0)
    assert row["activity_decline"] == pytest.approx(0.0)


def test_window_to_feature_vector_respects_feature_cols(monkeypatch):
    monkeypatch.setattr(ModelStore, "feature_cols", ["TotalSteps__mean", "Calories__std"])
    df = pd.DataFrame([
        {
            "TotalSteps": 1200,
            "Calories": 250,
            "VeryActiveMinutes": 40,
            "SedentaryMinutes": 1300,
            "TotalMinutesAsleep": 420,
            "hr_mean": 72,
            "hr_std": 6,
        }
        for _ in range(4)
    ])

    vector = window_to_feature_vector(df)
    assert vector.shape == (1, 2)
    assert vector[0, 0] == 1200.0
    assert vector[0, 1] >= 0.0
