from fastapi import APIRouter, HTTPException

from backend.app.schemas import DashboardStats
from backend.app.services.model_store import ModelStore
from backend.app.services.metadata import load_dashboard_stats
from backend.app.services.monitoring import system_metrics

router = APIRouter()


@router.get("/", tags=["health"])
def root():
    return {"status": "ok", "message": "Health Trajectory AI API is running"}


@router.get("/health", tags=["health"])
def health_check():
    return {
        "status": "ok",
        "models_loaded": bool(
            ModelStore.scaler is not None
            and ModelStore.pca is not None
            and ModelStore.cluster_model is not None
            and ModelStore.isolation_forest is not None
        ),
        "feature_dims": len(ModelStore.feature_cols),
    }


@router.get("/health/ready", tags=["health"])
def readiness_check():
    missing = []
    if ModelStore.scaler is None:
        missing.append("scaler")
    if ModelStore.pca is None:
        missing.append("pca")
    if ModelStore.cluster_model is None:
        missing.append("cluster_model")
    if ModelStore.isolation_forest is None:
        missing.append("isolation_forest")
    if len(ModelStore.feature_cols) == 0:
        missing.append("feature_cols")

    return {
        "status": "ready" if not missing else "degraded",
        "models_loaded": not missing,
        "missing": missing,
        "feature_dims": len(ModelStore.feature_cols),
    }


@router.get("/dashboard_stats", response_model=DashboardStats, tags=["health"])
def dashboard_stats():
    try:
        stats = load_dashboard_stats()
        runtime = system_metrics.get_stats()
        return {
            "dataset_users": stats["total_users"],
            "total_users": stats["total_users"],
            "clusters_found": stats["clusters_found"],
            "best_silhouette": stats["best_silhouette"],
            "training_anomalies": stats["anomalies"],
            "anomalies": stats["anomalies"],
            "anomaly_rate": stats["anomaly_rate"],
            "runtime_anomalies": runtime["runtime_anomalies"],
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to load stats: {str(exc)}")


@router.post("/refresh_dashboard", response_model=DashboardStats, tags=["health"])
def refresh_dashboard():
    stats = load_dashboard_stats()
    runtime = system_metrics.get_stats()
    return {
        "dataset_users": stats["total_users"],
        "total_users": stats["total_users"],
        "clusters_found": stats["clusters_found"],
        "best_silhouette": stats["best_silhouette"],
        "training_anomalies": stats["anomalies"],
        "anomalies": stats["anomalies"],
        "anomaly_rate": stats["anomaly_rate"],
        "runtime_anomalies": runtime["runtime_anomalies"],
    }
