import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse, unquote

from backend.app.config import DATABASE_URL


def _sqlite_url_to_path(database_url: str) -> Path:
    if database_url.startswith("sqlite:///"):
        return Path(database_url.replace("sqlite:///", ""))
    return Path(database_url)


DB_PATH = _sqlite_url_to_path(DATABASE_URL)


def get_connection() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def initialize_database() -> None:
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                user_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL
            )
            """
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                last_seen TEXT NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(user_id)
            )
            """
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS jobs (
                job_id TEXT PRIMARY KEY,
                upload_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                session_id TEXT NOT NULL,
                dataset_id TEXT NOT NULL,
                dataset_version INTEGER NOT NULL,
                schema_version TEXT NOT NULL,
                filename TEXT NOT NULL,
                raw_path TEXT NOT NULL,
                processed_path TEXT,
                feature_path TEXT,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                started_at TEXT,
                finished_at TEXT,
                rows_processed INTEGER,
                unique_users INTEGER,
                warnings_count INTEGER,
                quality_score REAL,
                anomalies_detected INTEGER,
                error_message TEXT,
                details TEXT,
                FOREIGN KEY(user_id) REFERENCES users(user_id)
            )
            """
        )

        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_jobs_status_created ON jobs (status, created_at)
            """
        )

        conn.execute(
            """
            CREATE UNIQUE INDEX IF NOT EXISTS idx_jobs_dataset_version ON jobs (dataset_id, dataset_version)
            """
        )

        conn.commit()


def ensure_user(user_id: str) -> None:
    with get_connection() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO users (user_id, created_at) VALUES (?, ?)" ,
            (user_id, datetime.utcnow().isoformat())
        )
        conn.commit()


def create_or_refresh_session(session_id: str, user_id: str, expires_in_seconds: int = 86400) -> None:
    ensure_user(user_id)
    now = datetime.utcnow()
    expires_at = now + timedelta(seconds=expires_in_seconds)
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO sessions (session_id, user_id, created_at, expires_at, last_seen)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                user_id=excluded.user_id,
                expires_at=excluded.expires_at,
                last_seen=excluded.last_seen
            """,
            (session_id, user_id, now.isoformat(), expires_at.isoformat(), now.isoformat()),
        )
        conn.commit()


def get_session(session_id: str) -> Optional[Dict[str, Any]]:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT session_id, user_id, created_at, expires_at, last_seen FROM sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        return dict(row) if row else None


def save_job(job: Dict[str, Any]) -> None:
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO jobs (
                job_id, upload_id, user_id, session_id, dataset_id, dataset_version,
                schema_version, filename, raw_path, status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                job["job_id"],
                job["upload_id"],
                job["user_id"],
                job["session_id"],
                job["dataset_id"],
                job["dataset_version"],
                job["schema_version"],
                job["filename"],
                job["raw_path"],
                job["status"],
                job["created_at"],
            ),
        )
        conn.commit()


def reserve_job_version(job: Dict[str, Any]) -> int:
    ensure_user(job["user_id"])
    with get_connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT MAX(dataset_version) AS max_version FROM jobs WHERE dataset_id = ?",
            (job["dataset_id"],),
        ).fetchone()
        if not row or row["max_version"] is None:
            version = 1
        else:
            version = int(row["max_version"]) + 1

        job["dataset_version"] = version
        conn.execute(
            """
            INSERT INTO jobs (
                job_id, upload_id, user_id, session_id, dataset_id, dataset_version,
                schema_version, filename, raw_path, status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                job["job_id"],
                job["upload_id"],
                job["user_id"],
                job["session_id"],
                job["dataset_id"],
                job["dataset_version"],
                job["schema_version"],
                job["filename"],
                job["raw_path"],
                job["status"],
                job["created_at"],
            ),
        )
        conn.commit()
    return version


def get_pending_job() -> Optional[Dict[str, Any]]:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM jobs WHERE status = 'queued' ORDER BY created_at LIMIT 1"
        ).fetchone()
        return dict(row) if row else None


def update_job(job_id: str, updates: Dict[str, Any]) -> None:
    keys = []
    values = []
    for k, v in updates.items():
        keys.append(f"{k} = ?")
        values.append(v)
    values.append(job_id)
    with get_connection() as conn:
        conn.execute(
            f"UPDATE jobs SET {', '.join(keys)} WHERE job_id = ?",
            tuple(values),
        )
        conn.commit()


def get_job(job_id: str) -> Optional[Dict[str, Any]]:
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        return dict(row) if row else None


def get_latest_job_for_dataset(dataset_id: str, session_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
    query = "SELECT * FROM jobs WHERE dataset_id = ?"
    params: list[Any] = [dataset_id]
    if session_id:
        query += " AND session_id = ?"
        params.append(session_id)
    query += " ORDER BY dataset_version DESC, created_at DESC LIMIT 1"

    with get_connection() as conn:
        row = conn.execute(query, tuple(params)).fetchone()
        return dict(row) if row else None


def get_latest_completed_job(session_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
    query = "SELECT * FROM jobs WHERE status = 'completed'"
    params: list[Any] = []
    if session_id:
        query += " AND session_id = ?"
        params.append(session_id)
    query += " ORDER BY finished_at DESC, created_at DESC LIMIT 1"

    with get_connection() as conn:
        row = conn.execute(query, tuple(params)).fetchone()
        return dict(row) if row else None
