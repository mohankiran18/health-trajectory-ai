from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from fastapi.concurrency import run_in_threadpool

from backend.app.services.cluster import get_cluster_profiles, load_scatter

router = APIRouter()


@router.get("/get_clusters", tags=["analysis"])
async def get_clusters(dataset_id: Optional[str] = Query(None), session_id: Optional[str] = Query(None)):
    try:
        return await run_in_threadpool(get_cluster_profiles, dataset_id, session_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=422, detail=f"Invalid data: {str(exc)}")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(exc)}")


@router.get("/get_scatter", tags=["analysis"])
async def get_scatter(
    method: str = "pca",
    dataset_id: Optional[str] = Query(None),
    session_id: Optional[str] = Query(None),
):
    try:
        return await run_in_threadpool(load_scatter, method, dataset_id, session_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"Invalid method: {str(exc)}")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(exc)}")
