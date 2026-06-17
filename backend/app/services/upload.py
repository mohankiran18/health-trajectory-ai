import io
import json
import logging
import time
import uuid
import hashlib
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from fastapi import UploadFile, HTTPException

from backend.app.config import ALLOWED_UPLOAD_EXTENSIONS, DATA_DIR, LOG_DIR, UPLOAD_DIR, MAX_UPLOAD_BYTES
from backend.app.services.db import get_job, get_latest_job_for_dataset, reserve_job_version
from backend.app.services.inference import analyze_trajectory
from backend.app.services.model_store import ModelStore
from backend.app.services.monitoring import system_metrics
from backend.app.services.trajectory import WINDOW_SIZE, generate_feature_windows

log = logging.getLogger(__name__)

REQUIRED_COLUMNS = ["user_id", "date"]
COLUMN_ALIASES = {
    "user_id": ["id", "userid", "user", "user id", "member_id", "memberid", "subject", "subject_id"],
    "date": ["activitydate", "sleepday", "sleep_date", "activity_date", "date", "day", "measurement_date"],
    "TotalSteps": ["totalsteps", "total_steps", "steps", "step_count"],
    "Calories": ["calories", "cal", "energy"],
    "VeryActiveMinutes": ["veryactiveminutes", "very_active_minutes", "activeminutes", "active_minutes", "minutes_active"],
    "SedentaryMinutes": ["sedentaryminutes", "sedentary_minutes", "inactive_minutes", "still_minutes"],
    "TotalMinutesAsleep": ["totalminutesasleep", "total_minutes_asleep", "minutesasleep", "sleepminutes", "sleep_min"],
    "hr_mean": ["hr_mean", "heartrate_mean", "heart_rate_mean", "hrmean", "bpm"],
    "hr_std": ["hr_std", "heartrate_std", "heart_rate_std", "hrstd"],
}
SENSOR_COLS = [
    "TotalSteps",
    "Calories",
    "VeryActiveMinutes",
    "SedentaryMinutes",
    "TotalMinutesAsleep",
    "hr_mean",
    "hr_std",
]

UPLOAD_SCHEMA_VERSION = "1.0"
UPLOAD_LOG = LOG_DIR / "upload_manifest.jsonl"


def _ensure_directories() -> None:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)


def _validate_extension(filename: str) -> None:
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_UPLOAD_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Only CSV files accepted")


def _validate_upload_size(contents: bytes) -> None:
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Upload exceeds maximum allowed size of {MAX_UPLOAD_BYTES // (1024 * 1024)} MB."
        )


def _parse_csv(contents: bytes) -> pd.DataFrame:
    try:
        df = pd.read_csv(io.BytesIO(contents))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Unable to parse CSV: {exc}")
    if df.empty:
        raise HTTPException(status_code=400, detail="Uploaded CSV is empty")
    return df


def _raise_validation_error(errors: list[str]) -> None:
    raise HTTPException(status_code=400, detail={"errors": errors})


def _build_warning(warning_type: str, field: Optional[str], message: str, severity: str = "WARNING") -> Dict[str, Any]:
    return {
        "type": warning_type,
        "field": field,
        "message": message,
        "severity": severity,
    }


def _normalize_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, List[str], List[Dict[str, Any]]]:
    df = df.copy()
    mapping_logs: List[str] = []
    warnings: List[Dict[str, Any]] = []
    seen_warnings: set[str] = set()
    lower_columns = {col.lower(): col for col in df.columns}
    rename_map = {}

    for target, aliases in COLUMN_ALIASES.items():
        if target in df.columns:
            for alias in aliases:
                if alias in lower_columns and lower_columns[alias] != target:
                    message = (
                        f"Both canonical '{target}' and alias '{lower_columns[alias]}' exist; "
                        f"preferring canonical '{target}'"
                    )
                    if message not in seen_warnings:
                        warnings.append(_build_warning("AmbiguousColumn", lower_columns[alias], message, "WARNING"))
                        seen_warnings.add(message)
                    break
            continue

        for alias in aliases:
            if alias in lower_columns:
                original = lower_columns[alias]
                rename_map[original] = target
                message = f"Detected '{original}' → mapped to '{target}'"
                if message not in seen_warnings:
                    mapping_logs.append(message)
                    seen_warnings.add(message)
                break

    if rename_map:
        log.info("Upload column mappings: %s", rename_map)
        df = df.rename(columns=rename_map)

    known_aliases = {alias for aliases in COLUMN_ALIASES.values() for alias in aliases}
    known_canonical = set(COLUMN_ALIASES.keys())
    all_known_lower = {name.lower() for name in known_aliases | known_canonical}
    unknown_columns = [col for col in df.columns if col.lower() not in all_known_lower]
    if unknown_columns:
        message = f"Ignored unknown columns: {', '.join(unknown_columns)}"
        if message not in seen_warnings:
            warnings.append(_build_warning("UnknownColumn", ", ".join(unknown_columns), message, "WARNING"))
            seen_warnings.add(message)
        log.info("Upload ignored unknown columns: %s", unknown_columns)

    return df, mapping_logs, warnings


def _calculate_quality_metrics(total_rows: int, missing_optional_cells: int, invalid_optional_cells: int, imputed_cells: int) -> Dict[str, Any]:
    total_cells = max(1, total_rows * len(SENSOR_COLS))
    missing_pct = round(min(1.0, missing_optional_cells / total_cells), 4)
    invalid_pct = round(min(1.0, invalid_optional_cells / total_cells), 4)
    imputed_pct = round(min(1.0, imputed_cells / total_cells), 4)
    score = 1.0 - (0.4 * missing_pct + 0.35 * imputed_pct + 0.25 * invalid_pct)
    score = round(max(0.0, min(1.0, score)), 3)

    return {
        "score": score,
        "missing_pct": missing_pct,
        "invalid_pct": invalid_pct,
        "imputed_pct": imputed_pct,
        "rows": total_rows,
        "evaluated_fields": len(SENSOR_COLS),
    }


def _append_upload_log(entry: Dict[str, Any]) -> None:
    with UPLOAD_LOG.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, default=str) + "\n")


def _clean_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, List[str], List[Dict[str, Any]], Dict[str, Any], Dict[str, bool], List[str]]:
    df, mapping_logs, warnings = _normalize_columns(df)

    missing_required = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_required:
        _raise_validation_error([f"Required column(s) missing after normalization: {', '.join(missing_required)}"])

    missing_user_ids = int(df["user_id"].isna().sum())
    if missing_user_ids > 0:
        warnings.append(_build_warning(
            "MissingValue",
            "user_id",
            f"{missing_user_ids} rows have missing user_id values and were replaced with 'unknown'",
            "WARNING"
        ))
    df["user_id"] = df["user_id"].fillna("unknown").astype(str)

    try:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    except TypeError:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")

    invalid_date_rows = df[df["date"].isna()]
    if not invalid_date_rows.empty:
        indices = invalid_date_rows.index.tolist()[:10]
        message = (
            f"Invalid date values found in 'date' column at rows {indices}. "
            "Please provide parseable dates."
        )
        _raise_validation_error([message])

    missing_optional_cells = 0
    invalid_optional_cells = 0
    imputed_cells = 0
    
    # 2. Add empty generic columns if they do not exist
    for col in SENSOR_COLS:
        if col not in df.columns:
            df[col] = pd.NA

    if "hr_mean" in df.columns:
        df["hr_observed"] = df["hr_mean"].notna().astype(float)
    else:
        df["hr_observed"] = 0.0
    if "TotalMinutesAsleep" in df.columns:
        df["sleep_observed"] = df["TotalMinutesAsleep"].notna().astype(float)
    else:
        df["sleep_observed"] = 0.0

    # 3. Detect Missing Features & Convert to Numeric
    found_numeric = False
    missing_features_list = []
    
    for col in SENSOR_COLS:
        raw = df[col]
        numeric_series = pd.to_numeric(raw, errors="coerce")
        invalid_mask = numeric_series.isna() & raw.notna() & ~raw.astype(str).str.strip().eq("")
        invalid_count = int(invalid_mask.sum())
        
        df[col] = numeric_series
        
        if invalid_count > 0:
            warnings.append(_build_warning(
                "InvalidType", col, f"Column '{col}' contained {invalid_count} invalid numeric values and was imputed.", "WARNING"
            ))
            invalid_optional_cells += invalid_count
            imputed_cells += invalid_count
            
        missing_count = int(df[col].isna().sum())
        if missing_count > 0:
            if missing_count == len(df):
                missing_features_list.append(col)
            
            warnings.append(_build_warning(
                "MissingValue", col, f"Column '{col}' contained {missing_count} missing values and was imputed.", "WARNING"
            ))
            missing_optional_cells += missing_count
            imputed_cells += missing_count
            
        if not df[col].isna().all():
            found_numeric = True

    if not found_numeric and len(df) > 0:
        _raise_validation_error(["No usable numeric features found in dataset."])

    # 4. Capability detection
    capabilities = {
        "clustering": True,
        "anomaly_detection": all(f not in missing_features_list for f in ["TotalSteps", "TotalMinutesAsleep", "hr_mean"]),
        "trajectory_analysis": all(f not in missing_features_list for f in ["TotalSteps", "TotalMinutesAsleep", "hr_mean"]),
    }

    # 5. Imputation (Hierarchical)
    df = df.sort_values(["user_id", "date"]).reset_index(drop=True)
    
    for col in SENSOR_COLS:
        if df[col].isna().any():
            # a) Forward + backward fill per user
            df[col] = df.groupby("user_id")[col].transform(lambda x: x.ffill().bfill())
            
            # b) Fallback to user mean
            if df[col].isna().any():
                df[col] = df.groupby("user_id")[col].transform(_fill_with_group_mean)
            
            # c) Fallback to global median
            if df[col].isna().any():
                global_median = df[col].median(skipna=True)
                if pd.notna(global_median):
                    df[col] = df[col].fillna(global_median)

        # 6. Apply rolling smoothing for hr_mean
        if col == "hr_mean" and not df[col].isna().all():
            df[col] = df.groupby("user_id")[col].transform(
                lambda x: x.rolling(window=3, min_periods=1, center=True).mean().fillna(x)
            )

    quality_metrics = _calculate_quality_metrics(len(df), missing_optional_cells, invalid_optional_cells, imputed_cells)
    log.info(
        "Upload data quality: rows=%s missing=%s invalid=%s imputed=%s score=%.3f",
        len(df),
        missing_optional_cells,
        invalid_optional_cells,
        imputed_cells,
        quality_metrics["score"],
    )
    
    if quality_metrics["score"] < 0.7:
        warnings.append(_build_warning(
            "LowQuality", None, "Low data quality — results may be unreliable", "WARNING"
        ))

    usable_numeric = int(df[SENSOR_COLS].notna().any(axis=0).sum())
    if usable_numeric == 0:
        _raise_validation_error(["No usable numeric health features found after validation."])

    return df, mapping_logs, warnings, quality_metrics, capabilities, missing_features_list


def _persist_csv(df: pd.DataFrame, target_path: Path) -> None:
    df.to_csv(target_path, index=False)


def _fill_with_group_mean(series: pd.Series) -> pd.Series:
    if series.notna().any():
        return series.fillna(series.mean())
    return series


def _build_feature_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    return generate_feature_windows(df, window_size=WINDOW_SIZE, step=1)


def _run_upload_analysis(df: pd.DataFrame, capabilities: Optional[Dict[str, bool]] = None) -> tuple[int, list[dict[str, Any]]]:
    anomalies = 0
    results: list[dict[str, Any]] = []
    if ModelStore.scaler is None:
        return anomalies, results

    if capabilities and not capabilities.get("trajectory_analysis", True):
        return anomalies, results

    for _, user_df in df.groupby("user_id"):
        ordered = user_df.sort_values("date").reset_index(drop=True)
        if len(ordered) < WINDOW_SIZE:
            continue
        for start in range(0, len(ordered) - WINDOW_SIZE + 1):
            window_df = ordered.iloc[start : start + WINDOW_SIZE]
            window = window_df.to_dict(orient="records")
            try:
                response = analyze_trajectory(window)
            except Exception:
                continue

            if response.is_anomaly:
                anomalies += 1
                system_metrics.record_runtime_anomaly()

            results.append({
                "user_id": ordered.iloc[0]["user_id"],
                "window_start": str(window_df.iloc[0]["date"]),
                "window_end": str(window_df.iloc[-1]["date"]),
                "rows": len(window_df),
                "anomaly_score": response.anomaly_score,
                "is_anomaly": response.is_anomaly,
                "cluster_id": response.cluster_id,
                "risk_level": response.risk_level,
            })

    return anomalies, results


def process_enqueued_upload(job: Dict[str, Any]) -> Dict[str, Any]:
    t_start = time.perf_counter()
    raw_path = Path(job["raw_path"])
    if not raw_path.exists():
        raise ValueError(f"Upload raw file not found: {raw_path}")

    contents = raw_path.read_bytes()
    raw_df = _parse_csv(contents)
    cleaned_df, mapping_logs, warning_objects, quality_metrics, capabilities, missing_features = _clean_dataframe(raw_df)
    timestamp = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")

    processed_path = DATA_DIR / f"dataset_{job['dataset_id']}_v{job['dataset_version']}_{timestamp}.csv"
    feature_path = DATA_DIR / f"upload_features_{timestamp}_{job['job_id']}.csv"
    _persist_csv(cleaned_df, processed_path)

    feature_df = _build_feature_dataframe(cleaned_df)
    if not feature_df.empty:
        _persist_csv(feature_df, feature_path)

    t_analysis = time.perf_counter()
    anomalies_detected, anomaly_details = _run_upload_analysis(cleaned_df, capabilities=capabilities)
    log.info(
        "Upload analysis completed in %.2fs: rows=%d anomalies=%d",
        time.perf_counter() - t_analysis, len(cleaned_df), anomalies_detected,
    )
    warnings_count = len(warning_objects)

    upload_record = {
        "upload_id": job["upload_id"],
        "dataset_id": job["dataset_id"],
        "dataset_version": job["dataset_version"],
        "schema_version": job["schema_version"],
        "session_id": job["session_id"],
        "timestamp": timestamp,
        "filename": job["filename"],
        "rows_processed": len(cleaned_df),
        "unique_users": int(cleaned_df["user_id"].nunique()),
        "warnings_count": warnings_count,
        "quality_score": quality_metrics["score"],
        "anomalies_detected": anomalies_detected,
        "upload_path": str(raw_path),
        "processed_path": str(processed_path),
        "feature_path": str(feature_path),
    }
    _append_upload_log(upload_record)
    system_metrics.record_upload_event({
        "job_id": job["job_id"],
        **upload_record,
    })

    elapsed = time.perf_counter() - t_start
    log.info(
        "Upload processing completed in %.2fs: job_id=%s rows=%d users=%d",
        elapsed, job["job_id"], len(cleaned_df), int(cleaned_df["user_id"].nunique()),
    )
    return {
        "processed_path": str(processed_path),
        "feature_path": str(feature_path),
        "rows_processed": len(cleaned_df),
        "unique_users": int(cleaned_df["user_id"].nunique()),
        "warnings_count": warnings_count,
        "quality_score": quality_metrics["score"],
        "anomalies_detected": anomalies_detected,
        "details": json.dumps(anomaly_details, default=str),
    }


def parse_upload_file(
    contents: bytes | UploadFile,
    filename: Optional[str] = None,
    user_id: Optional[str] = None,
    session_id: Optional[str] = None,
) -> dict:
    _ensure_directories()
    if hasattr(contents, "file") and hasattr(contents, "filename"):
        upload = contents
        raw_bytes = upload.file.read()
        filename = filename or upload.filename
        contents = raw_bytes
    if not filename:
        raise HTTPException(status_code=400, detail="Filename is required")

    _validate_extension(filename)

    _validate_upload_size(contents)
    raw_df = _parse_csv(contents)
    cleaned_df, mapping_logs, warning_objects, quality_metrics, capabilities, missing_features = _clean_dataframe(raw_df)

    timestamp = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    upload_id = uuid.uuid4().hex[:12]
    job_id = uuid.uuid4().hex[:12]
    dataset_key = filename.strip().lower()
    dataset_id = hashlib.sha1(dataset_key.encode("utf-8")).hexdigest()[:12]
    schema_version = UPLOAD_SCHEMA_VERSION
    session_tag = session_id or "unknown"
    user_tag = user_id or "unknown"

    raw_path = UPLOAD_DIR / f"upload_{timestamp}_{upload_id}_{Path(filename).name}"
    raw_path.write_bytes(contents)

    job_record = {
        "job_id": job_id,
        "upload_id": upload_id,
        "user_id": user_tag,
        "session_id": session_tag,
        "dataset_id": dataset_id,
        "dataset_version": 0,
        "schema_version": schema_version,
        "filename": filename,
        "raw_path": str(raw_path),
        "status": "queued",
        "created_at": datetime.utcnow().isoformat(),
    }
    dataset_version = reserve_job_version(job_record)

    warnings_count = len(warning_objects)
    preview = cleaned_df.head(5).fillna("").to_dict(orient="records")

    log.info(
        "Upload queued: job_id=%s upload_id=%s dataset_id=%s version=%s rows=%s warnings=%s quality_score=%s",
        job_id,
        upload_id,
        dataset_id,
        dataset_version,
        len(cleaned_df),
        warnings_count,
        quality_metrics["score"],
    )

    system_metrics.record_upload_event({
        "job_id": job_id,
        "upload_id": upload_id,
        "dataset_id": dataset_id,
        "dataset_version": dataset_version,
        "session_id": session_tag,
        "user_id": user_tag,
        "created_at": job_record["created_at"],
        "rows_processed": len(cleaned_df),
        "warnings_count": warnings_count,
        "quality_score": quality_metrics["score"],
    })

    return {
        "status": "queued",
        "job_id": job_id,
        "upload_id": upload_id,
        "upload_timestamp": timestamp,
        "dataset_id": dataset_id,
        "dataset_version": dataset_version,
        "schema_version": schema_version,
        "session_id": session_tag,
        "filename": filename,
        "rows_processed": len(cleaned_df),
        "unique_users": int(cleaned_df["user_id"].nunique()),
        "anomalies_detected": 0,
        "columns": list(cleaned_df.columns),
        "preview": preview,
        "message": "Upload accepted and queued for ingestion",
        "mapping_logs": mapping_logs,
        "warnings": warning_objects,
        "warnings_count": warnings_count,
        "data_quality_score": quality_metrics["score"],
        "capabilities": capabilities,
        "missing_features": missing_features,
        "quality_metrics": quality_metrics,
        "upload_path": str(raw_path),
        "processed_path": None,
        "feature_path": None,
        "details": [],
    }


def get_upload_status(job_id: str) -> Dict[str, Any]:
    job = get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"No upload job found for job_id: {job_id}")

    return {
        "job_id": job["job_id"],
        "upload_id": job["upload_id"],
        "dataset_id": job["dataset_id"],
        "dataset_version": job["dataset_version"],
        "status": job["status"],
        "filename": job["filename"],
        "processed_path": job.get("processed_path"),
        "feature_path": job.get("feature_path"),
        "rows_processed": job.get("rows_processed"),
        "unique_users": job.get("unique_users"),
        "warnings_count": job.get("warnings_count"),
        "quality_score": job.get("quality_score"),
        "anomalies_detected": job.get("anomalies_detected"),
        "error_message": job.get("error_message"),
        "created_at": job.get("created_at"),
        "started_at": job.get("started_at"),
        "finished_at": job.get("finished_at"),
    }


def load_processed_dataset(dataset_id: str, session_id: Optional[str] = None, limit: int = 500) -> Dict[str, Any]:
    job = get_latest_job_for_dataset(dataset_id, session_id=session_id) or get_latest_job_for_dataset(dataset_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"No dataset found for dataset_id: {dataset_id}")

    status = job["status"]
    if status != "completed":
        raise HTTPException(
            status_code=202,
            detail={
                "status": status,
                "job_id": job["job_id"],
                "dataset_id": job["dataset_id"],
                "message": "Dataset is not ready yet",
                "error_message": job.get("error_message"),
            },
        )

    processed_path = Path(job["processed_path"]) if job.get("processed_path") else None
    if processed_path is None or not processed_path.exists():
        raise HTTPException(status_code=500, detail="Processed dataset is missing on disk")

    frame = pd.read_csv(processed_path)
    if frame.empty:
        raise HTTPException(status_code=400, detail="Processed dataset is empty")

    if "date" in frame.columns:
        frame["date"] = pd.to_datetime(frame["date"], errors="coerce").dt.strftime("%Y-%m-%d")
        frame = frame[frame["date"].notna()]

    records = frame.head(limit).replace({np.nan: None}).to_dict(orient="records")
    return {
        "status": "ok",
        "job_id": job["job_id"],
        "dataset_id": dataset_id,
        "dataset_version": job["dataset_version"],
        "total_rows": len(frame),
        "returned_rows": len(records),
        "samples": records,
        "columns": list(frame.columns),
        "quality_score": job.get("quality_score"),
        "warnings_count": job.get("warnings_count"),
        "anomalies_detected": job.get("anomalies_detected"),
    }
