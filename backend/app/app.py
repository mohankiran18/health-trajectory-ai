import os
import uuid
import logging
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.routes.analysis import router as analysis_router
from backend.app.routes.clusters import router as clusters_router
from backend.app.routes.health import router as health_router
from backend.app.routes.metadata import router as metadata_router
from backend.app.routes.upload import router as upload_router
from backend.app.routes.explore import router as explore_router
from backend.app.routes import analysis, clusters, health, metadata, upload, explain, explore, report
from backend.app.services.db import initialize_database, create_or_refresh_session, get_session
from backend.app.services.logger import setup_logging, trace_id_var, get_logger
from backend.app.services.monitoring import system_metrics
from backend.app.services.model_store import ModelStore
from backend.app.services.worker import start_worker, stop_worker
from backend.app.config import (
    SESSION_COOKIE_HTTPONLY,
    SESSION_COOKIE_NAME,
    SESSION_COOKIE_SAMESITE,
    SESSION_COOKIE_SECURE,
    settings,
)

app = FastAPI(
    title="Health Trajectory AI",
    description="Discovers hidden health trajectory patterns from wearable data.",
    version="1.0.0",
)
setup_logging()
logger = get_logger("health-trajectory")


def _parse_origins(origins: str) -> list[str]:
    return [origin.strip() for origin in origins.split(",") if origin.strip()]


DEFAULT_DEV_ORIGINS = ["http://localhost:3000", "http://127.0.0.1:3000"]
raw_origins = os.getenv("CORS_ORIGINS", ",".join(DEFAULT_DEV_ORIGINS))
allowed_origins = _parse_origins(raw_origins)

if settings.env.lower() != "production":
    # Ensure both localhost and 127.0.0.1 are allowed in development,
    # because the browser may use either host depending on environment.
    for origin in DEFAULT_DEV_ORIGINS:
        if origin not in allowed_origins:
            allowed_origins.append(origin)

if settings.env.lower() == "production":
    if not allowed_origins:
        raise RuntimeError("CORS_ORIGINS must be configured in production")
    if "*" in allowed_origins:
        raise RuntimeError("Wildcard CORS_ORIGINS is not allowed in production")


@app.middleware("http")
async def auth_and_track_request(request: Request, call_next):
    # Set trace ID for this request
    current_trace_id = request.headers.get("x-trace-id", uuid.uuid4().hex)
    trace_id_var.set(current_trace_id)
    
    # Allow browser preflight OPTIONS requests through without enforcing auth.
    # Let the CORS middleware add response headers instead of returning direct JSON.
    if request.method == "OPTIONS":
        return await call_next(request)

    # Use a default user_id for local development / academic project to prevent 401s.
    user_id = request.headers.get("x-user-id", "dev_user")

    session_id = request.cookies.get(SESSION_COOKIE_NAME) or request.headers.get("x-session-id")
    if session_id:
        existing = get_session(session_id)
        if existing and existing["user_id"] != user_id:
            session_id = None
    if not session_id:
        session_id = uuid.uuid4().hex

    create_or_refresh_session(session_id, user_id)
    request.state.user_id = user_id
    request.state.session_id = session_id

    if not system_metrics.rate_limiter.allow(session_id):
        response = JSONResponse({"detail": "Rate limit exceeded"}, status_code=429)
        response.set_cookie(
            SESSION_COOKIE_NAME,
            session_id,
            httponly=SESSION_COOKIE_HTTPONLY,
            secure=SESSION_COOKIE_SECURE,
            samesite=SESSION_COOKIE_SAMESITE,
            max_age=86400,
        )
        response.headers["x-session-id"] = session_id
        return response

    system_metrics.record_request(session_id)
    if request.method.upper() == "POST":
        system_metrics.record_api_call()

    response = await call_next(request)
    response.set_cookie(
        SESSION_COOKIE_NAME,
        session_id,
        httponly=SESSION_COOKIE_HTTPONLY,
        secure=SESSION_COOKIE_SECURE,
        samesite=SESSION_COOKIE_SAMESITE,
        max_age=86400,
    )
    response.headers["x-session-id"] = session_id
    response.headers["x-trace-id"] = current_trace_id
    return response


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled error on %s %s: %s", request.method, request.url.path, exc)
    return JSONResponse(status_code=500, content={"error": "Internal server error"})


app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"],
    allow_headers=["*"],
    expose_headers=["x-session-id", "x-trace-id"],
    allow_credentials=True,
    max_age=600,
)


app.include_router(health_router)
app.include_router(upload_router)
app.include_router(clusters_router)
app.include_router(analysis_router)
app.include_router(metadata_router)
app.include_router(explain.router)
app.include_router(explore_router, prefix="/api/explore")
app.include_router(report.router)


@app.on_event("startup")
async def startup_event():
    initialize_database()
    try:
        ModelStore.load()
    except Exception:
        logger.exception("ModelStore failed to initialize during startup")
    start_worker()


@app.on_event("shutdown")
async def shutdown_event():
    stop_worker()
