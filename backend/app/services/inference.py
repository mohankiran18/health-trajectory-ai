"""Inference service for clustering, anomaly detection, and trajectory summaries."""

from collections import defaultdict, deque
from typing import Dict, Optional, Tuple

import logging
import numpy as np
import pandas as pd

from backend.app.schemas import AnomalyResponse
from backend.app.services.model_store import ModelStore
from backend.app.services.monitoring import metrics
from backend.app.services.trajectory import window_to_feature_vector, window_to_sequence_array
from backend.app.services.cluster import load_scatter
from backend.app.services.logger import get_logger, log_event

log = get_logger(__name__)

_user_anomaly_history: Dict[str, deque] = defaultdict(lambda: deque(maxlen=10))


def _compute_model_scores(vec_scaled: np.ndarray, seq_scaled: Optional[np.ndarray]) -> dict:
    scores = {
        "if_raw": 0.5,
        "if_anomaly": False,
        "dense_error": 0.0,
        "dense_anomaly": False,
        "lstm_error": 0.0,
        "lstm_anomaly": False,
        "z_score": 0.0,
        "z_score_anomaly": False,
    }
    
    # Calculate Multivariate Z-Score (Euclidean distance in scaled feature space)
    # Since features are standardized, a high distance from the origin indicates anomaly
    z_dist = float(np.sqrt(np.sum(vec_scaled ** 2)))
    # For a standard normal distribution, ~99.7% of data is within 3 std devs.
    # For d dimensions, expected squared distance is roughly d.
    d_dim = vec_scaled.shape[1] if len(vec_scaled.shape) > 1 else len(vec_scaled)
    expected_dist = np.sqrt(d_dim)
    scores["z_score"] = z_dist
    scores["z_score_anomaly"] = z_dist > (expected_dist + 3.0)

    if ModelStore.isolation_forest is not None:
        scores["if_raw"] = float(-ModelStore.isolation_forest.score_samples(vec_scaled)[0])
        scores["if_anomaly"] = bool(ModelStore.isolation_forest.predict(vec_scaled)[0] == -1)

    if ModelStore.autoencoder is not None:
        recon = ModelStore.autoencoder.predict(vec_scaled, verbose=0)
        scores["dense_error"] = float(np.mean((vec_scaled - recon) ** 2))
        scores["dense_anomaly"] = scores["dense_error"] > ModelStore.ae_threshold

    if ModelStore.sequence_autoencoder is not None and seq_scaled is not None:
        recon = ModelStore.sequence_autoencoder.predict(seq_scaled, verbose=0)
        scores["lstm_error"] = float(np.mean((seq_scaled - recon) ** 2))
        scores["lstm_anomaly"] = scores["lstm_error"] > ModelStore.sequence_ae_threshold

    return scores


def _source_calibrate(dense_error: float, lstm_error: float, source_figshare_rate: float) -> Tuple[float, float]:
    calibration = ModelStore.source_calibration
    if not calibration:
        return dense_error, lstm_error

    source_type = "figshare" if source_figshare_rate > 0.5 else "fitbit"
    source_stats = calibration.get(source_type)
    if not source_stats:
        return dense_error, lstm_error

    dense_z = (dense_error - source_stats["dense_mean"]) / max(source_stats["dense_std"], 1e-8)
    lstm_z = (lstm_error - source_stats["lstm_mean"]) / max(source_stats["lstm_std"], 1e-8)
    return max(dense_z, 0.0), max(lstm_z, 0.0)


def _normalize_if_score(raw: float) -> float:
    return float(np.clip(raw, 0.0, 1.0))


def _anomaly_score_ensemble(
    vec_scaled: np.ndarray,
    seq_scaled: Optional[np.ndarray],
    source_figshare_rate: float = 0.0,
    user_id: Optional[str] = None,
) -> Tuple[float, bool, dict]:
    model_scores = _compute_model_scores(vec_scaled, seq_scaled)
    strategy = ModelStore.anomaly_strategy
    weights = ModelStore.ensemble_weights

    details = {
        "if_score": round(_normalize_if_score(model_scores["if_raw"]), 4),
        "dense_score": round(float(np.clip(model_scores["dense_error"] / max(ModelStore.ae_threshold, 1e-8), 0, 1)), 4),
        "lstm_score": round(
            float(np.clip(model_scores["lstm_error"] / max(ModelStore.sequence_ae_threshold, 1e-8), 0, 1)), 4
        ),
        "z_score_normalized": round(float(np.clip(model_scores["z_score"] / max(np.sqrt(vec_scaled.shape[1] if len(vec_scaled.shape)>1 else len(vec_scaled)) + 3.0, 1e-8), 0, 1)), 4),
        "source_type": "figshare" if source_figshare_rate > 0.5 else "fitbit",
        "method_agreement": model_scores["if_anomaly"] and (
            model_scores["dense_anomaly"] or model_scores["lstm_anomaly"] or model_scores["z_score_anomaly"]
        ),
    }

    if strategy in {"weighted_ensemble", "source_calibrated_ensemble", "temporal_filtered_ensemble"}:
        if strategy == "source_calibrated_ensemble" and ModelStore.source_ensemble_config:
            dense_z, lstm_z = _source_calibrate(
                model_scores["dense_error"], model_scores["lstm_error"], source_figshare_rate
            )
            source_cfg = ModelStore.source_ensemble_config
            dense_normalized = float(np.clip(dense_z / 5.0, 0, 1))
            lstm_normalized = float(np.clip(lstm_z / 5.0, 0, 1))
            if_normalized = _normalize_if_score(model_scores["if_raw"])
            fused = (
                source_cfg["dense_weight"] * dense_normalized
                + source_cfg["lstm_weight"] * lstm_normalized
                + source_cfg["if_weight"] * if_normalized
            )
            threshold = source_cfg["threshold"]
        else:
            dense_normalized = float(np.clip(model_scores["dense_error"] / max(ModelStore.ae_threshold, 1e-8), 0, 3))
            lstm_normalized = float(
                np.clip(model_scores["lstm_error"] / max(ModelStore.sequence_ae_threshold, 1e-8), 0, 3)
            )
            if_normalized = _normalize_if_score(model_scores["if_raw"])
            z_normalized = details["z_score_normalized"]
            
            # Incorporate Z-score explicitly into the hybrid ensemble
            fused = (
                weights.get("dense_weight", 0.25) * dense_normalized
                + weights.get("lstm_weight", 0.45) * lstm_normalized
                + weights.get("if_weight", 0.20) * if_normalized
                + weights.get("z_weight", 0.10) * z_normalized
            )
            threshold = weights.get("threshold", 0.8)

        # Normalize score between 0 and 1 strictly
        raw_anomaly = fused > threshold
        ensemble_score = round(float(np.clip(fused / max(threshold * 1.5, 1.0), 0.0, 1.0)), 4)
        details["ensemble_score"] = ensemble_score

        if strategy == "temporal_filtered_ensemble" or (
            strategy in {"weighted_ensemble", "source_calibrated_ensemble"}
            and ModelStore.temporal_filter.get("enabled", False)
        ):
            temporal_cfg = ModelStore.temporal_filter
            if user_id:
                _user_anomaly_history[user_id].append(int(raw_anomaly))
                history = list(_user_anomaly_history[user_id])
                recent = history[-temporal_cfg.get("window_size", 3) :]
                confirmed = sum(recent) >= temporal_cfg.get("min_consecutive", 2)
                details["temporal_raw"] = bool(raw_anomaly)
                details["temporal_confirmed"] = bool(confirmed)
                return ensemble_score, bool(confirmed), details

        details["temporal_confirmed"] = bool(raw_anomaly)
        return ensemble_score, bool(raw_anomaly), details

    if strategy == "lstm_autoencoder":
        score = details["lstm_score"]
        is_anomaly = model_scores["lstm_anomaly"]
    elif strategy == "dense_autoencoder":
        score = details["dense_score"]
        is_anomaly = model_scores["dense_anomaly"]
    elif strategy == "isolation_forest":
        score = details["if_score"]
        is_anomaly = model_scores["if_anomaly"]
    elif strategy == "if_lstm_agreement":
        score = (details["if_score"] + details["lstm_score"]) / 2.0
        is_anomaly = model_scores["if_anomaly"] and model_scores["lstm_anomaly"]
    else:
        score = (details["if_score"] + details["dense_score"]) / 2.0
        is_anomaly = model_scores["if_anomaly"] and model_scores["dense_anomaly"]

    details["ensemble_score"] = round(float(score), 4)
    details["temporal_confirmed"] = bool(is_anomaly)
    return round(float(score), 4), bool(is_anomaly), details


def _risk_level(score: float) -> str:
    # Calibrated thresholds: the Isolation Forest has a baseline score of ~0.38-0.48
    # for perfectly normal (centroid) data due to 5% contamination training.
    # Previous thresholds (0.35/0.65) made LOW risk nearly unreachable.
    if score < 0.50:
        return "LOW"
    if score < 0.72:
        return "MEDIUM"
    return "HIGH"


def _classify_trend(slope: float, std: float, slope_thresh: float = 0.3) -> str:
    if std > abs(slope) * 3 and std > 0.5:
        return "Irregular"
    if slope > slope_thresh:
        return "Improving"
    if slope < -slope_thresh:
        return "Declining"
    return "Stable"


def _describe_pattern(row: dict[str, float]) -> str:
    trends = {
        "steps": _classify_trend(row.get("TotalSteps__slope", 0.0), row.get("TotalSteps__std", 0.0), slope_thresh=150),
        "sleep": _classify_trend(
            row.get("TotalMinutesAsleep__slope", 0.0), row.get("TotalMinutesAsleep__std", 0.0), slope_thresh=5
        ),
        "heart_rate": _classify_trend(-row.get("hr_mean__slope", 0.0), row.get("hr_mean__std", 0.0), slope_thresh=0.3),
    }

    categories = list(trends.values())
    declining = categories.count("Declining")
    improving = categories.count("Improving")
    irregular = categories.count("Irregular")

    if irregular >= 2:
        overall = "Irregular"
    elif declining >= 2:
        overall = "Declining"
    elif improving >= 2:
        overall = "Improving"
    elif declining == 0 and irregular == 0:
        overall = "Stable"
    else:
        overall = "Mixed"

    parts = []
    if trends["steps"] == "Declining":
        parts.append("Activity declining")
    elif trends["steps"] == "Improving":
        parts.append("Activity increasing")
    elif trends["steps"] == "Irregular":
        parts.append("Activity highly variable")

    if trends["sleep"] == "Declining":
        parts.append("Sleep quality dropping")
    elif trends["sleep"] == "Improving":
        parts.append("Sleep quality improving")
    elif trends["sleep"] == "Irregular":
        parts.append("Sleep patterns irregular")

    if trends["heart_rate"] == "Declining":
        parts.append("Heart rate elevated")
    elif trends["heart_rate"] == "Improving":
        parts.append("Heart rate stabilizing")
    elif trends["heart_rate"] == "Irregular":
        parts.append("Heart rate fluctuating")

    if row.get("stress_indicator", 0.0) > 0.5:
        parts.append("Stress elevated")

    description = " | ".join(parts) if parts else "All metrics stable"
    return f"{overall}: {description}"


def _trajectory_details(row: dict[str, float]) -> dict:
    def trend(slope: float, std: float, threshold: float) -> str:
        return _classify_trend(slope, std, threshold)

    return {
        "overall": _describe_pattern(row).split(":")[0].strip(),
        "metrics": {
            "steps": {
                "trend": trend(row.get("TotalSteps__slope", 0.0), row.get("TotalSteps__std", 0.0), 150),
                "slope": round(row.get("TotalSteps__slope", 0.0), 2),
                "mean": round(row.get("TotalSteps__mean", 0.0), 0),
            },
            "sleep": {
                "trend": trend(row.get("TotalMinutesAsleep__slope", 0.0), row.get("TotalMinutesAsleep__std", 0.0), 5),
                "slope": round(row.get("TotalMinutesAsleep__slope", 0.0), 2),
                "mean": round(row.get("TotalMinutesAsleep__mean", 0.0), 0),
            },
            "heart_rate": {
                "trend": trend(-row.get("hr_mean__slope", 0.0), row.get("hr_mean__std", 0.0), 0.3),
                "slope": round(row.get("hr_mean__slope", 0.0), 2),
                "mean": round(row.get("hr_mean__mean", 0.0), 1),
            },
        },
    }


def _safe_load_scatter() -> Optional[dict]:
    try:
        return load_scatter() if ModelStore.cluster_model is not None else None
    except Exception as exc:
        log_event(log, f"Scatter enrichment unavailable: {exc}", level=logging.WARNING)
        return None


def analyze_trajectory(window: list[dict]) -> AnomalyResponse:
    if ModelStore.scaler is None or not ModelStore.feature_cols:
        ModelStore.load()

    if ModelStore.scaler is None:
        raise RuntimeError("Scaler not loaded. Retrain the pipeline to generate compatible artifacts.")
    if not ModelStore.feature_cols:
        raise RuntimeError("Feature metadata not loaded.")

    frame = pd.DataFrame(window)
    raw_vec = window_to_feature_vector(frame)
    if raw_vec.shape[1] != len(ModelStore.feature_cols):
        raise RuntimeError(
            f"Feature vector size mismatch: expected {len(ModelStore.feature_cols)}, got {raw_vec.shape[1]}"
        )
    if float(np.nanstd(raw_vec)) == 0.0:
        raise ValueError("Invalid feature distribution")

    vec_scaled = ModelStore.scaler.transform(raw_vec)

    seq_scaled = None
    if ModelStore.sequence_scaler is not None:
        seq_raw = window_to_sequence_array(frame)
        seq_scaled = ModelStore.sequence_scaler.transform(seq_raw.reshape(-1, seq_raw.shape[-1])).reshape(seq_raw.shape)

    pca_coords = ModelStore.project_pca(vec_scaled)[0] if ModelStore.pca is not None else np.array([0.0, 0.0])
    cluster_id = ModelStore.predict_cluster(vec_scaled) if ModelStore.cluster_model is not None else 0

    if "source_dataset" in frame.columns:
        source_figshare_rate = float((frame["source_dataset"] == "figshare_hrv_sleep").mean())
    elif "user_id" in frame.columns:
        source_figshare_rate = float(frame["user_id"].astype(str).str.startswith("fig_").mean())
    else:
        source_figshare_rate = 0.0

    user_id = None
    if window and isinstance(window[0], dict):
        user_id = window[0].get("user_id")

    anomaly_score, is_anomaly, anomaly_details = _anomaly_score_ensemble(
        vec_scaled,
        seq_scaled,
        source_figshare_rate=source_figshare_rate,
        user_id=user_id,
    )
    metrics.record_inference(is_anomaly, anomaly_score, vec_scaled)
    
    feature_dict = dict(zip(ModelStore.feature_cols, raw_vec[0]))
    trajectory_details = _trajectory_details(feature_dict)
    
    log_event(
        log,
        "Inference complete",
        metrics={
            "is_anomaly": is_anomaly,
            "anomaly_score": anomaly_score,
            "risk_level": _risk_level(anomaly_score),
            "cluster_id": int(cluster_id),
            "trajectory_overall": trajectory_details["overall"],
            "anomaly_breakdown": anomaly_details
        }
    )

    return AnomalyResponse(
        is_anomaly=is_anomaly,
        anomaly_score=anomaly_score,
        risk_level=_risk_level(anomaly_score),
        pattern=_describe_pattern(feature_dict),
        cluster_id=cluster_id,
        pca_x=float(pca_coords[0]),
        pca_y=float(pca_coords[1]),
        method_agreement=anomaly_details.get("method_agreement"),
        if_score=anomaly_details.get("if_score"),
        ae_score=anomaly_details.get("dense_score"),
        dense_score=anomaly_details.get("dense_score"),
        lstm_score=anomaly_details.get("lstm_score"),
        ensemble_score=anomaly_details.get("ensemble_score"),
        source_type=anomaly_details.get("source_type"),
        temporal_confirmed=anomaly_details.get("temporal_confirmed"),
        trajectory_details=_trajectory_details(feature_dict),
        clusters=_safe_load_scatter(),
        cluster_labels=ModelStore.cluster_data.get("labels") if ModelStore.cluster_data else None,
        silhouette=ModelStore.silhouette,
        model=ModelStore.cluster_algorithm,
        k=int(ModelStore.best_k),
        pca_components=int(ModelStore.pca_components),
        features_used=ModelStore.feature_cols,
    )
