"""Integration tests for the current production backend."""

from pathlib import Path
import sys

import numpy as np
import pytest

backend_root = Path(__file__).parent.parent
sys.path.insert(0, str(backend_root.parent))

from backend.app.app import app
from backend.app.services.inference import analyze_trajectory
from backend.app.services.model_store import ModelStore


def create_sample_window(n_days: int = 7) -> list[dict]:
    rng = np.random.default_rng(42)
    samples = []
    for i in range(n_days):
        samples.append(
            {
                "user_id": "user_test_001",
                "date": f"2024-03-{15 + i:02d}",
                "TotalSteps": float(8000 + rng.normal(0, 1500)),
                "Calories": float(2100 + rng.normal(0, 200)),
                "VeryActiveMinutes": float(35 + rng.normal(0, 4)),
                "SedentaryMinutes": float(650 + rng.normal(0, 60)),
                "TotalMinutesAsleep": float(420 + rng.normal(0, 40)),
                "hr_mean": float(71 + rng.normal(0, 3)),
                "hr_std": float(8 + rng.normal(0, 1.5)),
            }
        )
    return samples


def test_model_store_loads_required_artifacts():
    ModelStore.load()

    assert ModelStore.scaler is not None
    assert ModelStore.pca is not None
    assert ModelStore.cluster_model is not None
    assert ModelStore.isolation_forest is not None
    assert len(ModelStore.feature_cols) == 46
    assert ModelStore.input_dim == 46
    assert ModelStore.sequence_length == 7
    assert ModelStore.cluster_input_mode in {"pca", "scaled"}


def test_inference_produces_valid_response():
    ModelStore.load()

    response = analyze_trajectory(create_sample_window())

    assert isinstance(response.is_anomaly, bool)
    assert 0.0 <= response.anomaly_score <= 1.0
    assert response.risk_level in {"LOW", "MEDIUM", "HIGH"}
    assert 0 <= response.cluster_id < max(ModelStore.best_k, 1)
    assert isinstance(response.pca_x, float)
    assert isinstance(response.pca_y, float)
    assert isinstance(response.pattern, str)


def test_inference_is_deterministic_for_identical_input():
    ModelStore.load()
    window = create_sample_window()

    first = analyze_trajectory(window)
    second = analyze_trajectory(window)

    assert first.cluster_id == second.cluster_id
    assert first.is_anomaly == second.is_anomaly
    assert first.anomaly_score == second.anomaly_score
    assert first.pca_x == second.pca_x
    assert first.pca_y == second.pca_y


def test_inference_requires_exact_sequence_window():
    ModelStore.load()
    with pytest.raises(ValueError):
        analyze_trajectory(create_sample_window(n_days=6))


@pytest.fixture
def client():
    from fastapi.testclient import TestClient

    return TestClient(app)


def test_root_endpoint(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_health_endpoints(client):
    health = client.get("/health")
    ready = client.get("/health/ready")

    assert health.status_code == 200
    assert "models_loaded" in health.json()
    assert "feature_dims" in health.json()

    assert ready.status_code == 200
    assert "models_loaded" in ready.json()
    assert "feature_dims" in ready.json()


def test_analyze_trajectory_api_valid(client):
    response = client.post("/analyze_trajectory", json={"window": create_sample_window()})
    assert response.status_code == 200
    body = response.json()
    assert "cluster_id" in body
    assert "anomaly_score" in body


def test_analyze_trajectory_api_rejects_wrong_window_length(client):
    response = client.post("/analyze_trajectory", json={"window": create_sample_window(n_days=5)})
    assert response.status_code == 422
