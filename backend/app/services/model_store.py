import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

try:
    import tensorflow as tf
except Exception:  # pragma: no cover - optional dependency
    tf = None

from backend.app.config import DATA_DIR, MODEL_DIR

log = logging.getLogger("health-trajectory")


class ModelStore:
    scaler: Any = None
    sequence_scaler: Any = None
    pca: Any = None
    cluster_model: Any = None
    isolation_forest: Any = None
    autoencoder: Any = None
    sequence_autoencoder: Any = None

    feature_cols: List[str] = []
    sequence_feature_cols: List[str] = []

    cluster_input_mode: Optional[str] = None
    cluster_model_source: str = ""
    cluster_model_family: str = ""
    cluster_input_dim: Optional[int] = None

    cluster_labels: List[int] = []
    cluster_label_map: Dict[int, int] = {}
    pca_coords: Optional[np.ndarray] = None
    anomaly_flags: List[bool] = []
    anomaly_scores: List[float] = []
    cluster_data: Dict[str, Any] = {}

    ae_threshold: float = 0.7631
    sequence_ae_threshold: float = 1.0
    if_contamination: float = 0.05
    best_k: int = 0
    random_state: int = 42
    input_dim: int = 0
    anomaly_strategy: str = "if_dense_agreement"

    ensemble_weights: Dict[str, float] = {
        "dense_weight": 0.3,
        "lstm_weight": 0.5,
        "if_weight": 0.2,
        "threshold": 0.8,
        "percentile": 97.0,
    }
    source_calibration: Dict[str, Dict[str, float]] = {}
    source_ensemble_config: Optional[Dict[str, Any]] = None
    temporal_filter: Dict[str, Any] = {
        "enabled": True,
        "min_consecutive": 2,
        "window_size": 3,
    }

    silhouette: float = 0.0
    pca_components: int = 2
    cluster_algorithm: str = "Unknown"
    explained_variance: float = 0.0
    bootstrap_error: Optional[str] = None
    constant_feature_cols: List[str] = []
    sequence_length: int = 7

    @classmethod
    def load(cls) -> None:
        cls.bootstrap_error = None
        cls.cluster_data = {}
        cls.cluster_labels = []
        cls.cluster_label_map = {}
        cls.pca_coords = None
        cls.anomaly_flags = []
        cls.anomaly_scores = []
        cls.constant_feature_cols = []

        log.info("Loading model artifacts from %s", MODEL_DIR)

        cls._load_feature_metadata()
        cls._load_core_models()
        cls._load_optional_models()
        cls._load_configuration()
        cls._load_cluster_model()
        _check_readiness(cls)

    @classmethod
    def _load_feature_metadata(cls) -> None:
        feat_path = MODEL_DIR / "feature_cols.json"
        seq_feat_path = MODEL_DIR / "sequence_feature_cols.json"
        cls.feature_cols = json.loads(feat_path.read_text()) if feat_path.exists() else []
        cls.sequence_feature_cols = json.loads(seq_feat_path.read_text()) if seq_feat_path.exists() else []
        cls.input_dim = len(cls.feature_cols)

    @classmethod
    def _load_core_models(cls) -> None:
        cls.scaler = _load_required_joblib("scaler_production.pkl")
        cls.sequence_scaler = _joblib_optional("sequence_scaler.pkl")
        cls.pca = _load_required_joblib("pca_production.pkl")
        cls.isolation_forest = _load_required_joblib("anomaly_model.pkl")

        if cls.pca is not None:
            cls.pca_components = int(getattr(cls.pca, "n_components_", cls.pca_components))

    @classmethod
    def _load_optional_models(cls) -> None:
        cls.autoencoder = _load_tf_model("autoencoder_fixed.h5") or _load_tf_model("autoencoder.h5")
        cls.sequence_autoencoder = _load_tf_model("sequence_autoencoder.h5")

    @classmethod
    def _load_configuration(cls) -> None:
        config_path = MODEL_DIR / "config.json"
        if not config_path.exists():
            config_path = MODEL_DIR / "config_fixed.json"

        if config_path.exists():
            cfg = json.loads(config_path.read_text())
            cls.ae_threshold = float(cfg.get("ae_threshold", cls.ae_threshold))
            cls.sequence_ae_threshold = float(cfg.get("sequence_ae_threshold", cls.sequence_ae_threshold))
            cls.if_contamination = float(cfg.get("if_contamination", cls.if_contamination))
            cls.best_k = int(cfg.get("best_k", cls.best_k or 0))
            cls.random_state = int(cfg.get("random_state", cls.random_state))
            cls.input_dim = int(cfg.get("input_dim", cls.input_dim or 0))
            cls.silhouette = float(cfg.get("silhouette", cls.silhouette))
            cls.pca_components = int(cfg.get("pca_components", cls.pca_components))
            cls.cluster_algorithm = str(cfg.get("cluster_algorithm", cls.cluster_algorithm))
            cls.cluster_model_family = str(cfg.get("cluster_model_family", cls.cluster_model_family or "")).lower()
            cls.explained_variance = float(cfg.get("explained_variance", cls.explained_variance))
            cls.ensemble_weights = cfg.get("ensemble_weights", cls.ensemble_weights)
            cls.source_calibration = cfg.get("source_calibration", cls.source_calibration)
            cls.source_ensemble_config = cfg.get("source_ensemble_config", cls.source_ensemble_config)
            cls.temporal_filter = cfg.get("temporal_filter", cls.temporal_filter)
            cls.sequence_length = int(cfg.get("window_size", cls.sequence_length))

            raw_strategy = str(cfg.get("anomaly_strategy", cls.anomaly_strategy))
            cls.anomaly_strategy = {
                "if_autoencoder_agreement": "if_dense_agreement",
                "autoencoder_if_agreement": "if_dense_agreement",
            }.get(raw_strategy, raw_strategy)

    @classmethod
    def _load_cluster_model(cls) -> None:
        primary_model = _load_required_joblib("clustering_model.pkl")
        if primary_model is not None:
            primary_mode = cls._infer_cluster_input_mode(primary_model)
            if primary_mode is not None:
                cls.cluster_model_source = "clustering_model.pkl"
                cls.cluster_model = primary_model
                cls.cluster_input_mode = primary_mode
                cls.cluster_input_dim = getattr(primary_model, "n_features_in_", None)
                cls.best_k = int(
                    getattr(primary_model, "n_components", getattr(primary_model, "n_clusters", cls.best_k or 0))
                )
                model_name = type(primary_model).__name__
                if cls.cluster_algorithm in {"Unknown", "", None}:
                    cls.cluster_algorithm = model_name
                log.info(
                    "Loaded cluster model %s from %s using %s (k=%s, input_dim=%s)",
                    model_name,
                    cls.cluster_model_source,
                    "PCA" if primary_mode == "pca" else "scaled features",
                    cls.best_k,
                    cls.cluster_input_dim,
                )
                return

        candidates = []

        compatible: list[tuple[str, Any, str]] = []
        for name, model in candidates:
            if model is None:
                continue
            mode = cls._infer_cluster_input_mode(model)
            if mode is None:
                expected = getattr(model, "n_features_in_", None)
                log.warning(
                    "Skipping incompatible cluster model %s (expects %s features, pipeline has %s, PCA=%s)",
                    name,
                    expected,
                    len(cls.feature_cols),
                    getattr(cls.pca, "n_components_", None) if cls.pca is not None else None,
                )
                continue
            compatible.append((name, model, mode))

        preferred = []
        if cls.cluster_model_family == "gmm":
            preferred = ["clustering_model.pkl", "gmm.pkl", "kmeans.pkl"]
        elif cls.cluster_model_family == "kmeans":
            preferred = ["kmeans.pkl", "clustering_model.pkl", "gmm.pkl"]
        else:
            preferred = ["clustering_model.pkl", "gmm.pkl", "kmeans.pkl"]

        compatible.sort(key=lambda item: preferred.index(item[0]) if item[0] in preferred else 999)

        if not compatible:
            cls.cluster_model = None
            cls.cluster_input_mode = None
            cls.cluster_model_source = ""
            cls.cluster_input_dim = None
            cls.bootstrap_error = "No compatible clustering model artifacts found"
            log.error(cls.bootstrap_error)
            return

        cls.cluster_model_source, cls.cluster_model, cls.cluster_input_mode = compatible[0]
        cls.cluster_input_dim = getattr(cls.cluster_model, "n_features_in_", None)
        cls.best_k = int(
            getattr(
                cls.cluster_model,
                "n_components",
                getattr(cls.cluster_model, "n_clusters", cls.best_k or 0),
            )
        )

        model_name = type(cls.cluster_model).__name__
        mode_desc = "PCA" if cls.cluster_input_mode == "pca" else "scaled features"
        if cls.cluster_algorithm in {"Unknown", "", None}:
            cls.cluster_algorithm = model_name
        log.info(
            "Loaded cluster model %s from %s using %s (k=%s, input_dim=%s)",
            model_name,
            cls.cluster_model_source,
            mode_desc,
            cls.best_k,
            cls.cluster_input_dim,
        )

    @classmethod
    def _infer_cluster_input_mode(cls, model: Any) -> Optional[str]:
        expected = getattr(model, "n_features_in_", None)
        if expected is None:
            return None

        if cls.feature_cols and expected == len(cls.feature_cols):
            return "scaled"

        if (
            cls.pca is not None
            and cls.feature_cols
            and getattr(cls.pca, "n_features_in_", None) == len(cls.feature_cols)
            and expected == getattr(cls.pca, "n_components_", None)
        ):
            return "pca"

        return None

    @classmethod
    def transform_cluster_input(cls, scaled: np.ndarray) -> np.ndarray:
        if cls.cluster_model is None or cls.cluster_input_mode is None:
            raise RuntimeError("Clustering model is not available")

        if cls.cluster_input_mode == "scaled":
            return scaled

        if cls.cluster_input_mode == "pca":
            if cls.pca is None:
                raise RuntimeError("PCA model is required for the clustering model")
            return cls.pca.transform(scaled)

        raise RuntimeError(f"Unsupported cluster input mode: {cls.cluster_input_mode}")

    @classmethod
    def normalize_cluster_labels(cls, raw_labels: np.ndarray) -> np.ndarray:
        unique_sorted = sorted({int(label) for label in raw_labels.tolist()})
        cls.cluster_label_map = {original: normalized for normalized, original in enumerate(unique_sorted)}
        return np.array([cls.cluster_label_map[int(label)] for label in raw_labels], dtype=int)

    @classmethod
    def predict_cluster(cls, scaled: np.ndarray) -> int:
        cluster_input = cls.transform_cluster_input(scaled)
        raw_label = int(cls.cluster_model.predict(cluster_input)[0])
        if not cls.cluster_label_map:
            cls.cluster_label_map = {raw_label: 0}
        return int(cls.cluster_label_map.get(raw_label, raw_label))

    @classmethod
    def project_pca(cls, scaled: np.ndarray) -> np.ndarray:
        if cls.pca is None:
            raise RuntimeError("PCA model is not available")
        return cls.pca.transform(scaled)

    @classmethod
    def _validate_reference_distribution(cls, feature_matrix: np.ndarray) -> None:
        if feature_matrix.size == 0:
            raise ValueError("Reference feature matrix is empty")

        total_std = float(np.nanstd(feature_matrix))
        if total_std == 0.0:
            raise ValueError("Invalid feature distribution")

        per_feature_std = np.nanstd(feature_matrix, axis=0)
        cls.constant_feature_cols = [
            cls.feature_cols[index]
            for index, value in enumerate(per_feature_std.tolist())
            if float(value) == 0.0
        ]
        if cls.constant_feature_cols:
            log.warning("Constant feature columns detected: %s", cls.constant_feature_cols)

def _joblib_optional(name: str) -> Any:
    path = MODEL_DIR / name
    if not path.exists():
        return None
    try:
        return joblib.load(path)
    except Exception:
        log.exception("Failed to load artifact %s", path)
        return None


def _load_required_joblib(name: str) -> Any:
    path = MODEL_DIR / name
    if not path.exists():
        log.error("Required artifact missing: %s", path)
        return None
    try:
        return joblib.load(path)
    except Exception:
        log.exception("Failed to load required artifact %s", path)
        return None


def _load_tf_model(name: str) -> Any:
    path = MODEL_DIR / name
    if tf is None or not path.exists():
        return None
    try:
        return tf.keras.models.load_model(str(path), compile=False)
    except Exception:
        log.exception("Failed to load TensorFlow model %s", path)
        return None

def _safe_round(value: Any, digits: int = 0) -> Optional[float]:
    if value is None or pd.isna(value):
        return None
    return round(float(value), digits)


def _check_readiness(store: "ModelStore") -> None:
    missing = []
    if store.scaler is None:
        missing.append("scaler")
    if store.pca is None:
        missing.append("pca")
    if store.cluster_model is None:
        missing.append("cluster_model")
    if store.isolation_forest is None:
        missing.append("anomaly_model")
    if not store.feature_cols:
        missing.append("feature_cols")

    if missing:
        log.warning("Model store is missing: %s", ", ".join(missing))
        return

    log.info(
        "Model store ready: features=%s, k=%s, cluster_source=%s, input_mode=%s, anomaly_strategy=%s",
        len(store.feature_cols),
        store.best_k,
        store.cluster_model_source,
        store.cluster_input_mode,
        store.anomaly_strategy,
    )
