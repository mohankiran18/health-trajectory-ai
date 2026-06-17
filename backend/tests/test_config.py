import importlib

import pytest

from backend.app import config


def test_default_paths():
    assert config.settings.model_dir.name == "models"
    assert config.settings.data_dir.name == "processed"
    assert ".csv" in config.settings.allowed_upload_extensions


def test_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("USE_MONGO", "true")

    reloaded = importlib.reload(config)
    assert reloaded.settings.use_mongo is True
    assert reloaded.settings.model_dir == tmp_path / "models"
    assert reloaded.settings.data_dir == tmp_path / "data"
