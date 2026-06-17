"""Dataset-driven clustering and scatter views."""

from __future__ import annotations

import logging
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from backend.app.services.db import get_latest_completed_job, get_latest_job_for_dataset
from backend.app.services.drift import detect_drift
from backend.app.services.model_store import ModelStore
from backend.app.services.trajectory import WINDOW_SIZE, generate_feature_windows
from backend.app.services.logger import get_logger, log_event

log = get_logger(__name__)

# ── In-memory cache for cluster payloads ──────────────────────────────
# We use functools.lru_cache for efficient caching. The cache is keyed by dataset_id and version.
@lru_cache(maxsize=20)
def _cached_cluster_payload(dataset_id: str, dataset_version: int) -> dict[str, Any]:
    # This wrapper function exists so we can use lru_cache easily.
    # The actual computation happens in _compute_dataset_cluster_payload
    return _compute_dataset_cluster_payload(dataset_id, dataset_version)

def invalidate_cluster_cache(dataset_id: str | None = None) -> None:
    """Clear cached cluster payloads. Pass dataset_id to clear one entry, or None for all."""
    if dataset_id is None:
        _cached_cluster_payload.cache_clear()
    else:
        # lru_cache doesn't support evicting single keys easily, so we clear all for now
        # A more advanced cache like cachetools could be used if precise eviction is needed.
        _cached_cluster_payload.cache_clear()


def _resolve_job(dataset_id: Optional[str] = None, session_id: Optional[str] = None) -> dict[str, Any]:
    if dataset_id:
        job = get_latest_job_for_dataset(dataset_id, session_id=session_id) or get_latest_job_for_dataset(dataset_id)
    else:
        job = get_latest_completed_job(session_id=session_id) or get_latest_completed_job()
    if not job:
        raise RuntimeError("No completed upload dataset is available")
    if job.get("status") != "completed":
        raise RuntimeError("Requested dataset is not ready yet")
    return job


def _load_feature_frame(job: dict[str, Any]) -> pd.DataFrame:
    feature_path = Path(job["feature_path"]) if job.get("feature_path") else None
    frame = pd.DataFrame()
    if feature_path is not None and feature_path.exists():
        frame = pd.read_csv(feature_path)
    if frame.empty or "window_start" not in frame.columns:
        processed_path = Path(job["processed_path"]) if job.get("processed_path") else None
        if processed_path is None or not processed_path.exists():
            raise RuntimeError("Rolling-window feature set is unavailable for this dataset")
        daily_frame = pd.read_csv(processed_path)
        frame = generate_feature_windows(daily_frame, window_size=WINDOW_SIZE, step=1)
    if frame.empty:
        raise RuntimeError("Rolling-window feature set is empty")
    return frame


def _find_optimal_k(cluster_input: np.ndarray, max_k: int = 10) -> tuple[int, np.ndarray, dict]:
    n_samples = len(cluster_input)
    max_k = min(max_k, n_samples - 1)
    if max_k < 2:
        max_k = 2

    best_k = 2
    best_score = -1.0
    best_labels = None
    best_metrics = {}

    for k in range(2, max_k + 1):
        try:
            gmm = GaussianMixture(n_components=k, covariance_type="full", random_state=ModelStore.random_state)
            labels = gmm.fit_predict(cluster_input)
        except Exception:
            km = KMeans(n_clusters=k, random_state=ModelStore.random_state, n_init=10)
            labels = km.fit_predict(cluster_input)
        
        # Ensure we don't have collapsed clusters before computing silhouette
        n_unique = len(np.unique(labels))
        if n_unique > 1:
            score = silhouette_score(cluster_input, labels)
            if score > best_score:
                best_score = score
                best_k = k
                best_labels = labels
                best_metrics = {"silhouette": score, "method": "GMM/KMeans"}
    
    if best_labels is None:
        km = KMeans(n_clusters=2, random_state=ModelStore.random_state, n_init=10)
        best_labels = km.fit_predict(cluster_input)
        best_k = 2
        best_metrics = {"silhouette": 0.0, "method": "fallback_kmeans"}

    return best_k, best_labels, best_metrics

def _normalize_labels(raw_labels: np.ndarray) -> np.ndarray:
    unique_sorted = sorted({int(label) for label in raw_labels.tolist()})
    mapping = {raw: idx for idx, raw in enumerate(unique_sorted)}
    return np.array([mapping[int(label)] for label in raw_labels], dtype=int)


def _cluster_windows(cluster_input: np.ndarray, fallback_input: np.ndarray) -> tuple[np.ndarray, int, dict[str, Any]]:
    n_samples = len(cluster_input)
    if n_samples < 2:
        return np.zeros(n_samples, dtype=int), 1, {"warning": "Insufficient samples for clustering"}

    log_event(log, f"Clustering {n_samples} windows dynamically optimizing K")
    best_k, raw_labels, best_metrics = _find_optimal_k(cluster_input, max_k=10)

    if len(set(raw_labels.tolist())) <= 1 and n_samples >= 4:
        fallback_k = min(2, n_samples - 1) if n_samples > 2 else 1
        if fallback_k >= 2:
            log_event(log, f"Cluster collapse detected. Re-clustering with KMeans k={fallback_k}", level=30)
            km = KMeans(n_clusters=fallback_k, random_state=ModelStore.random_state, n_init=20)
            raw_labels = km.fit_predict(fallback_input)
            best_metrics["collapse_prevented"] = True

    normalized = _normalize_labels(np.asarray(raw_labels))
    used_k = len(set(normalized.tolist()))
    best_metrics["effective_k"] = used_k
    best_metrics["requested_k"] = best_k
    log_event(log, "Clustering complete", metrics={"effective_k": used_k, "distribution": dict(Counter(normalized.tolist())), "requested_k": best_k, "best_metrics": best_metrics})
    return normalized, used_k, best_metrics


def _compute_cluster_summary(frame: pd.DataFrame, labels: np.ndarray) -> list[dict[str, Any]]:
    summary: list[dict[str, Any]] = []
    label_counts = Counter(labels.tolist())
    for cluster_id in sorted(label_counts):
        cluster_frame = frame.loc[labels == cluster_id]
        summary.append(
            {
                "cluster": int(cluster_id),
                "size": int(label_counts[cluster_id]),
                "avg_steps": _safe_mean(cluster_frame, "TotalSteps__mean"),
                "avg_calories": _safe_mean(cluster_frame, "Calories__mean"),
                "avg_sleep": _safe_mean(cluster_frame, "TotalMinutesAsleep__mean"),
                "avg_hr": _safe_mean(cluster_frame, "hr_mean__mean", digits=1),
                "has_hr": round(float(cluster_frame.get("has_hr", pd.Series(dtype=float)).mean()), 3)
                if "has_hr" in cluster_frame
                else None,
                "has_sleep": round(float(cluster_frame.get("has_sleep", pd.Series(dtype=float)).mean()), 3)
                if "has_sleep" in cluster_frame
                else None,
            }
        )
    return summary


def _safe_mean(frame: pd.DataFrame, column: str, digits: int = 0) -> float | None:
    if column not in frame.columns:
        return None
    value = frame[column].mean()
    if pd.isna(value):
        return None
    return round(float(value), digits)


def _compute_dataset_cluster_payload(dataset_id: str, dataset_version: int) -> dict[str, Any]:
    log.info("Computing cluster payload for dataset=%s v%d", dataset_id, dataset_version)
    t_start = time.perf_counter()

    # Retrieve the job from the DB to get feature paths.
    # We do not have session_id here because lru_cache only takes dataset_id/version for broad caching.
    # If session specific caching is needed we can pass session_id to _cached_cluster_payload.
    job = get_latest_job_for_dataset(dataset_id)
    if not job or job.get("status") != "completed":
        raise RuntimeError("Dataset is not ready or does not exist")

    if ModelStore.scaler is None or ModelStore.pca is None or not ModelStore.feature_cols:
        ModelStore.load()
    if ModelStore.scaler is None or ModelStore.pca is None or not ModelStore.feature_cols:
        raise RuntimeError("Model artifacts are not ready")

    frame = _load_feature_frame(job)
    features = frame.reindex(columns=ModelStore.feature_cols, fill_value=0.0)
    if list(features.columns) != ModelStore.feature_cols:
        raise RuntimeError("Feature order mismatch")

    X = features.to_numpy(dtype=float)
    X_scaled = ModelStore.scaler.transform(X)
    pca_coords = ModelStore.project_pca(X_scaled)

    has_hr = frame["has_hr"].to_numpy(dtype=float) if "has_hr" in frame.columns else np.ones(len(frame), dtype=float)
    has_sleep = frame["has_sleep"].to_numpy(dtype=float) if "has_sleep" in frame.columns else np.ones(len(frame), dtype=float)
    missingness = (
        frame["segment_missingness_mean"].to_numpy(dtype=float)
        if "segment_missingness_mean" in frame.columns
        else 1.0 - np.mean(np.column_stack([has_hr, has_sleep]), axis=1)
    )

    local_cluster_input = np.column_stack([pca_coords, has_hr, has_sleep, missingness])
    labels, used_k, metrics = _cluster_windows(local_cluster_input, pca_coords)

    counts = Counter(labels.tolist())
    imbalance = max(counts.values()) / max(len(labels), 1)
    silhouette = None
    db_index = None
    if used_k > 1 and used_k < len(labels):
        silhouette = round(float(silhouette_score(local_cluster_input, labels)), 4)
        db_index = round(float(davies_bouldin_score(local_cluster_input, labels)), 4)

    # ── Batch anomaly scoring (vectorized where possible) ──
    anomaly_flags = []
    anomaly_scores = []
    cluster_window_records = []

    # Batch isolation forest scoring for all windows at once
    if_raw_all = np.zeros(len(frame))
    if ModelStore.isolation_forest is not None:
        if_raw_all = np.clip(-ModelStore.isolation_forest.score_samples(X_scaled), 0.0, 1.0)

    # Batch autoencoder scoring for all windows at once
    dense_scores_all = np.zeros(len(frame))
    dense_flags_all = np.zeros(len(frame), dtype=bool)
    if ModelStore.autoencoder is not None:
        recon_all = ModelStore.autoencoder.predict(X_scaled, verbose=0)
        dense_errors_all = np.mean((X_scaled - recon_all) ** 2, axis=1)
        dense_scores_all = np.clip(dense_errors_all / max(ModelStore.ae_threshold, 1e-8), 0.0, 1.0)
        dense_flags_all = dense_errors_all > ModelStore.ae_threshold

    for idx, row in frame.iterrows():
        cluster_window_records.append(
            {
                "window_index": int(row.get("window_index", idx)),
                "user_id": str(row.get("user_id", "")),
                "window_start": row.get("window_start"),
                "window_end": row.get("window_end"),
                "cluster_id": int(labels[idx]),
                "pca_x": float(pca_coords[idx, 0]),
                "pca_y": float(pca_coords[idx, 1]),
                "has_hr": bool(has_hr[idx] > 0.5),
                "has_sleep": bool(has_sleep[idx] > 0.5),
            }
        )
        anomaly_score = round((float(if_raw_all[idx]) + float(dense_scores_all[idx])) / 2.0, 4)
        anomaly_scores.append(anomaly_score)
        anomaly_flags.append(bool((if_raw_all[idx] >= 0.7) and dense_flags_all[idx]))

    summary = _compute_cluster_summary(frame, labels)

    elapsed = time.perf_counter() - t_start
    log_event(
        log,
        "Cluster payload built",
        metrics={
            "elapsed_s": elapsed,
            "dataset_id": dataset_id,
            "dataset_version": dataset_version,
            "windows": len(frame),
            "k": used_k,
            "silhouette": silhouette
        }
    )

    payload = {
        "dataset_id": dataset_id,
        "dataset_version": dataset_version,
        "method": "pca",
        "x": pca_coords[:, 0].tolist(),
        "y": pca_coords[:, 1].tolist(),
        "labels": labels.tolist(),
        "anomalies": anomaly_flags,
        "anomaly_scores": anomaly_scores,
        "distribution": dict(sorted(counts.items())),
        "k": int(used_k),
        "cluster_summary": summary,
        "metrics": {
            "silhouette": silhouette,
            "davies_bouldin": db_index,
            "imbalance_ratio": round(float(imbalance), 4),
            "collapse_detected": used_k <= 1,
            **metrics,
        },
        "windows": cluster_window_records,
    }
    
    # Try to calculate drift if baseline training data is available
    if hasattr(ModelStore, 'scaler') and ModelStore.scaler is not None:
        try:
            # Reconstruct an approximation of training distribution baseline using scaler mean/var
            # Or if we have X_train saved, but we don't load X_train in production.
            # We will use scaler mean and scale.
            # For a proper PSI, we generate a synthetic baseline from scaler properties
            baseline = np.random.normal(loc=ModelStore.scaler.mean_, scale=ModelStore.scaler.scale_, size=(1000, len(ModelStore.feature_cols)))
            drift_res = detect_drift(baseline, X)
            payload["drift"] = drift_res
        except Exception as e:
            log_event(log, f"Could not calculate drift: {e}", level=30)
            payload["drift"] = {"is_drifting": False, "message": "Failed to compute drift", "drift_level": "UNKNOWN"}

    # Note: no manual cache dict put since we use lru_cache
    return payload


def get_cluster_profiles(dataset_id: Optional[str] = None, session_id: Optional[str] = None) -> list[dict]:
    job = _resolve_job(dataset_id=dataset_id, session_id=session_id)
    payload = _cached_cluster_payload(job["dataset_id"], int(job["dataset_version"]))
    return payload.get("cluster_summary", [])


def load_scatter(method: str = "pca", dataset_id: Optional[str] = None, session_id: Optional[str] = None) -> dict:
    requested = (method or "pca").lower()
    if requested != "pca":
        raise ValueError("Only PCA scatter data is currently available")
    job = _resolve_job(dataset_id=dataset_id, session_id=session_id)
    payload = _cached_cluster_payload(job["dataset_id"], int(job["dataset_version"]))
    return {
        "method": "pca",
        "x": payload["x"],
        "y": payload["y"],
        "labels": payload["labels"],
        "anomalies": payload["anomalies"],
        "anomaly_scores": payload["anomaly_scores"],
        "distribution": payload["distribution"],
        "k": payload["k"],
        "dataset_id": payload["dataset_id"],
        "dataset_version": payload["dataset_version"],
        "cluster_summary": payload["cluster_summary"],
        "metrics": payload["metrics"],
        "windows": payload["windows"],
    }

