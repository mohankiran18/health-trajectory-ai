import json
import logging
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from backend.app.services.db import get_pending_job, update_job, get_connection
from backend.app.services.upload import process_enqueued_upload
from backend.app.services.monitoring import system_metrics

log = logging.getLogger(__name__)
_worker_thread: Optional[threading.Thread] = None
_stop_signal = threading.Event()


def start_worker(poll_interval: float = 2.0) -> threading.Thread:
    global _worker_thread
    if _worker_thread and _worker_thread.is_alive():
        return _worker_thread

    _stop_signal.clear()
    _worker_thread = threading.Thread(target=_run, args=(poll_interval,), daemon=True, name="upload-worker")
    _worker_thread.start()
    return _worker_thread


def stop_worker() -> None:
    _stop_signal.set()
    if _worker_thread:
        _worker_thread.join(timeout=5.0)


def _run(poll_interval: float) -> None:
    log.info("Upload worker started")
    while not _stop_signal.is_set():
        job = get_pending_job()
        if not job:
            time.sleep(poll_interval)
            continue

        job_id = job["job_id"]
        try:
            update_job(job_id, {"status": "processing", "started_at": datetime.utcnow().isoformat()})
            update_values = process_enqueued_upload(job)
            update_values.update({
                "status": "completed",
                "finished_at": datetime.utcnow().isoformat(),
            })
            update_job(job_id, update_values)
            log.info("Upload job completed: %s", job_id)
        except Exception as exc:
            log.exception("Upload worker failed for job %s", job_id)
            update_job(job_id, {
                "status": "failed",
                "finished_at": datetime.utcnow().isoformat(),
                "error_message": str(exc),
            })
            system_metrics.record_runtime_anomaly()

    log.info("Upload worker stopped")
