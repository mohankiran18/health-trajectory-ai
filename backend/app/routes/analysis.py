from fastapi import APIRouter, HTTPException, Query
from fastapi.concurrency import run_in_threadpool
import logging
log = logging.getLogger(__name__)

from backend.app.schemas import AnomalyResponse, TrajectoryRequest, DailySample
from backend.app.services.inference import analyze_trajectory
from backend.app.services.monitoring import system_metrics
from backend.app.services.upload import load_processed_dataset
from typing import Optional

router = APIRouter()


@router.post("/analyze_trajectory", response_model=AnomalyResponse, tags=["analysis"])
async def analyze_trajectory_route(req: TrajectoryRequest):
    """Analyze a single 7-day trajectory window for anomalies."""
    try:
        result = await run_in_threadpool(analyze_trajectory, [sample.dict() for sample in req.window])
        if result.is_anomaly:
            system_metrics.record_runtime_anomaly()
        return result
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except (ValueError, KeyError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=f"Invalid input: {str(exc)}")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(exc)}")


@router.get("/get_uploaded_dataset", tags=["analysis"])
def get_uploaded_dataset(
    dataset_id: str = Query(...),
    limit: int = Query(500, ge=1, le=5000),
    session_id: Optional[str] = Query(None),
):
    try:
        return load_processed_dataset(dataset_id, session_id=session_id, limit=limit)
    except HTTPException:
        raise
    except Exception as exc:
        log.error("Failed to retrieve processed dataset: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to retrieve dataset: {str(exc)}")

