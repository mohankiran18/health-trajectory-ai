from fastapi import APIRouter, UploadFile, File, Request, HTTPException
import logging
log = logging.getLogger(__name__)

from backend.app.schemas import UploadResponse
from backend.app.services.upload import get_upload_status, parse_upload_file

router = APIRouter()


@router.post("/upload_data", response_model=UploadResponse, tags=["data"])
async def upload_data(request: Request, file: UploadFile = File(...)):
    try:
        user_id = getattr(request.state, "user_id", None)
        session_id = getattr(request.state, "session_id", None)
        contents = await file.read()
        return parse_upload_file(contents, file.filename, user_id=user_id, session_id=session_id)
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"Invalid data: {str(exc)}")
    except Exception as exc:
        log.exception("Upload failed")
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(exc)}")


@router.get("/upload_status", tags=["data"])
def upload_status(job_id: str):
    try:
        return get_upload_status(job_id)
    except HTTPException:
        raise
    except Exception as exc:
        log.exception("Failed to load upload status")
        raise HTTPException(status_code=500, detail=f"Failed to load upload status: {str(exc)}")
