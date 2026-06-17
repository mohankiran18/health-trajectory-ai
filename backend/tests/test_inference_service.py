import numpy as np
import pytest

from backend.app.services.inference import analyze_trajectory
from backend.app.services.model_store import ModelStore


class DummyScaler:
    def transform(self, x):
        return x


class DummyClusterModel:
    n_features_in_ = 3

    def predict(self, x):
        return np.array([4])


class DummyIsoForest:
    def score_samples(self, x):
        return np.array([-0.4])

    def predict(self, x):
        return np.array([1])


class DummyAutoencoder:
    def predict(self, x, verbose=0):
        return x


class DummyPCA:
    n_features_in_ = 3
    n_components_ = 2

    def transform(self, x):
        return np.array([[0.1, -0.2]])


@pytest.fixture(autouse=True)
def reset_model_store():
    original = {
        "scaler": ModelStore.scaler,
        "cluster_model": ModelStore.cluster_model,
        "cluster_input_mode": ModelStore.cluster_input_mode,
        "isolation_forest": ModelStore.isolation_forest,
        "autoencoder": ModelStore.autoencoder,
        "sequence_autoencoder": ModelStore.sequence_autoencoder,
        "sequence_scaler": ModelStore.sequence_scaler,
        "pca": ModelStore.pca,
        "feature_cols": ModelStore.feature_cols,
        "ae_threshold": ModelStore.ae_threshold,
        "cluster_label_map": ModelStore.cluster_label_map,
    }
    yield
    for key, value in original.items():
        setattr(ModelStore, key, value)


def test_analyze_trajectory_returns_valid_response():
    ModelStore.scaler = DummyScaler()
    ModelStore.cluster_model = DummyClusterModel()
    ModelStore.cluster_input_mode = "pca"
    ModelStore.isolation_forest = DummyIsoForest()
    ModelStore.autoencoder = DummyAutoencoder()
    ModelStore.sequence_autoencoder = None
    ModelStore.sequence_scaler = None
    ModelStore.pca = DummyPCA()
    ModelStore.feature_cols = ["TotalSteps__mean", "Calories__std", "hr_mean__mean"]
    ModelStore.ae_threshold = 1.0
    ModelStore.cluster_label_map = {4: 0}

    payload = [
        {
            "user_id": "user_1",
            "date": f"2026-01-0{day + 1}",
            "TotalSteps": 1000 + day,
            "Calories": 200,
            "VeryActiveMinutes": 30,
            "SedentaryMinutes": 1200,
            "TotalMinutesAsleep": 400,
            "hr_mean": 70,
            "hr_std": 5,
        }
        for day in range(7)
    ]

    response = analyze_trajectory(payload)
    assert response.cluster_id == 0
    assert 0.0 <= response.anomaly_score <= 1.0
    assert response.risk_level in {"LOW", "MEDIUM", "HIGH"}
    assert isinstance(response.pattern, str)
    assert isinstance(response.pca_x, float)
    assert isinstance(response.pca_y, float)
