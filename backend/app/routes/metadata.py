from fastapi import APIRouter, HTTPException

from backend.app.services.metadata import load_model_summary, load_cluster_eval

router = APIRouter()


@router.get("/model_summary", tags=["analysis"])
def model_summary():
    try:
        return load_model_summary()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(exc)}")


@router.get("/cluster_eval", tags=["analysis"])
def cluster_eval():
    try:
        return load_cluster_eval()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(exc)}")
