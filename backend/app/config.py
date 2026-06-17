import os
from pathlib import Path
from typing import Set

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = Path(os.getenv("MODEL_DIR", BASE_DIR / "models"))
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR.parent / "dataset" / "processed"))
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", BASE_DIR.parent / "dataset" / "uploads"))
LOG_DIR = Path(os.getenv("LOG_DIR", BASE_DIR.parent / "dataset" / "logs"))
def _format_sqlite_url(path: Path) -> str:
    # Use as_posix() as requested to ensure simple and stable SQLite pathing
    return f"sqlite:///{path.resolve().as_posix()}"

DATABASE_URL = os.getenv("DATABASE_URL", _format_sqlite_url(BASE_DIR.parent / "dataset" / "app.db"))
ALLOWED_UPLOAD_EXTENSIONS: Set[str] = {".csv"}
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", 10 * 1024 * 1024))
RATE_LIMIT_REQUESTS_PER_MINUTE = int(os.getenv("RATE_LIMIT_REQUESTS_PER_MINUTE", 120))
RATE_LIMIT_WINDOW_SECONDS = int(os.getenv("RATE_LIMIT_WINDOW_SECONDS", 60))
SESSION_COOKIE_NAME = os.getenv("SESSION_COOKIE_NAME", "ht_session")
SESSION_COOKIE_SECURE = os.getenv("SESSION_COOKIE_SECURE", "false").lower() in {"1", "true", "yes"}
SESSION_COOKIE_HTTPONLY = os.getenv("SESSION_COOKIE_HTTPONLY", "true").lower() not in {"0", "false", "no"}
SESSION_COOKIE_SAMESITE = os.getenv("SESSION_COOKIE_SAMESITE", "lax").lower()

APP_NAME = os.getenv("APP_NAME", "Health Trajectory AI")
APP_ENV = os.getenv("APP_ENV", "development")
USE_MONGO = os.getenv("USE_MONGO", "false").lower() in {"1", "true", "yes"}
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
MONGO_DB = os.getenv("MONGO_DB", "health_trajectory")
MONGO_COLLECTION = os.getenv("MONGO_COLLECTION", "trajectory_data")


class Settings:
    def __init__(self):
        self.app_name = APP_NAME
        self.env = APP_ENV
        self.base_dir = BASE_DIR
        self.model_dir = MODEL_DIR
        self.data_dir = DATA_DIR
        self.allowed_upload_extensions = ALLOWED_UPLOAD_EXTENSIONS
        self.use_mongo = USE_MONGO
        self.mongo_uri = MONGO_URI
        self.mongo_db = MONGO_DB
        self.mongo_collection = MONGO_COLLECTION


settings = Settings()
