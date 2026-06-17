from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel
from typing import Dict, Any, Optional
import logging

from backend.app.services.gemini import explain_cluster, explain_anomaly

log = logging.getLogger(__name__)

router = APIRouter()

class ClusterExplainRequest(BaseModel):
    cluster_id: int
    cluster_stats: Dict[str, Any]

class AnomalyExplainRequest(BaseModel):
    anomaly_score: float
    risk_level: str
    features: Dict[str, Any]

@router.post("/cluster/explain", tags=["explain"])
def explain_cluster_route(req: ClusterExplainRequest):
    """Generate AI explanation for a cluster's behavior."""
    try:
        explanation = explain_cluster(req.cluster_id, req.cluster_stats)
        return {"cluster_id": req.cluster_id, "explanation": explanation}
    except Exception as exc:
        log.error("Failed to explain cluster: %s", exc)
        raise HTTPException(status_code=500, detail="Failed to generate cluster explanation.")

@router.post("/anomaly/explain", tags=["explain"])
def explain_anomaly_route(req: AnomalyExplainRequest):
    """Generate AI explanation and recommendation for an anomaly."""
    try:
        explanation = explain_anomaly(req.anomaly_score, req.features, req.risk_level)
        return {"anomaly_score": req.anomaly_score, "explanation": explanation}
    except Exception as exc:
        log.error("Failed to explain anomaly: %s", exc)
        raise HTTPException(status_code=500, detail="Failed to generate anomaly explanation.")
