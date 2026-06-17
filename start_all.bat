@echo off
echo Starting Health Trajectory AI...

:: Ensure we are in the project root
cd /d "%~dp0"

echo 1. Starting FastAPI Backend (127.0.0.1:8000)...
start "FastAPI Backend" cmd /k "call .venv\Scripts\activate.bat && uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload"

echo 2. Starting Next.js Frontend (127.0.0.1:3000)...
start "Next.js Frontend" cmd /k "cd frontend && npm run dev -p 3000"

echo.
echo Both servers are starting in separate windows.
echo - Backend API: http://127.0.0.1:8000
echo - Frontend UI: http://127.0.0.1:3000
pause
