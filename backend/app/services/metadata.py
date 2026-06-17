import json
from typing import Any, Dict, List

import pandas as pd

from backend.app.config import DATA_DIR, MODEL_DIR
from backend.app.services.model_store import ModelStore


def load_model_summary() -> dict:
    path = MODEL_DIR / "model_summary.json"
    if not path.exists():
        return {"status": "not_trained", "message": "Run all notebooks first"}
    with open(path) as f:
        summary = json.load(f)

    if ModelStore.cluster_model is not None:
        best_model = summary.get('best_model', {})
        best_model['k'] = int(ModelStore.best_k)
        best_model['n_clusters'] = int(ModelStore.best_k)
        best_model['algo'] = ModelStore.cluster_algorithm
        best_model['pca'] = int(ModelStore.pca_components)
        if ModelStore.silhouette:
            best_model['silhouette'] = float(ModelStore.silhouette)
        summary['best_model'] = best_model
        summary['features_used'] = len(ModelStore.feature_cols)

    return summary


def _extract_best_silhouette(summary: Dict[str, Any]) -> float:
    selected = summary.get("selected_cluster_model", {})
    silhouette = selected.get("Silhouette ?") or selected.get("Silhouette ↑")
    if silhouette is not None:
        return float(silhouette)

    metrics = summary.get("eval_metrics") or []
    best = 0.0
    for row in metrics:
        value = row.get("Silhouette ?") or row.get("Silhouette ↑")
        if value is not None and isinstance(value, (int, float)) and value > best:
            best = float(value)
    return best


def load_dashboard_stats() -> dict:
    summary = load_model_summary()
    total_users = 0
    clusters_found = 0
    best_silhouette = 0.0
    anomalies = 0
    anomaly_rate = 0.0

    if summary.get("status") != "not_trained":
        total_users = summary.get("dataset", {}).get("users") or summary.get("split", {}).get("train_users") or 0
        best_model = summary.get("best_model") or summary.get("selected_cluster_model", {})
        clusters_found = int(best_model.get("k") or best_model.get("n_clusters") or summary.get("n_clusters") or 0)
        best_silhouette = float(best_model.get("silhouette") or _extract_best_silhouette(summary) or 0.0)
        anomalies = int(summary.get("n_anomalies", 0))
        anomaly_rate = float(summary.get("anomaly_rate", 0.0))

    if ModelStore.cluster_model is not None and int(ModelStore.best_k) > 0:
        if clusters_found == 0 or clusters_found != int(ModelStore.best_k):
            clusters_found = int(ModelStore.best_k)
    if best_silhouette == 0.0 and ModelStore.silhouette:
        best_silhouette = float(ModelStore.silhouette)

    return {
        "total_users": int(total_users),
        "clusters_found": int(clusters_found),
        "best_silhouette": best_silhouette,
        "anomalies": anomalies,
        "anomaly_rate": anomaly_rate,
    }


def load_cluster_eval() -> List[dict]:
    path = DATA_DIR / "cluster_eval.csv"
    if not path.exists():
        raise FileNotFoundError("Evaluation CSV not found")
    return pd.read_csv(path).to_dict(orient="records")
