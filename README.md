# Health Trajectory AI

Health Trajectory AI is a full-stack unsupervised learning project for analyzing wearable health data. It ingests CSV files, validates and normalizes sensor fields, builds trajectory features, detects anomalous behavior, clusters users into behavior profiles, and presents results through a Next.js dashboard backed by a FastAPI service.

> This project is an analytics and education tool. It is not a medical device and does not provide diagnosis or treatment advice.

## Features

- CSV upload with schema normalization, validation, quality scoring, and asynchronous ingestion.
- Unsupervised clustering with K-Means, Gaussian Mixture Models, DBSCAN, and hierarchical clustering.
- Anomaly detection using Isolation Forest with optional dense and sequence autoencoder artifacts.
- PCA-based projection for visual exploration.
- Interactive Next.js dashboard for uploads, clusters, anomalies, insights, and model exploration.
- FastAPI backend with session tracking, rate limiting, structured logging, health checks, and PDF report generation.
- Optional Gemini explanations through `GEMINI_API_KEY`, with deterministic fallback text when no key is configured.

## Technology Stack

- Backend: Python, FastAPI, Pydantic v1, SQLite, pandas, NumPy, scikit-learn, TensorFlow, ReportLab.
- Frontend: Next.js, React, TypeScript, Tailwind CSS, Plotly, Chart.js, Axios.
- ML: feature engineering, scaling, PCA, clustering, anomaly detection, optional autoencoders.
- DevOps: Dockerfile for backend, Dockerfile for frontend, Docker Compose example, Git ignore and attributes.

## Architecture

```mermaid
flowchart LR
    User[Dashboard User] --> FE[Next.js Frontend]
    FE --> API[FastAPI Backend]
    API --> Upload[Upload Service]
    API --> Inference[Inference Service]
    API --> Explore[Explore Routes]
    API --> Report[PDF Report Service]
    Upload --> SQLite[(SQLite Job DB)]
    Upload --> Files[dataset/uploads and dataset/processed]
    Inference --> Models[backend/models artifacts]
    Explore --> Pipeline[src/health_ml pipeline]
    Report --> Gemini[Optional Gemini API]
```

## Folder Structure

```text
backend/               FastAPI app, routes, services, tests, model artifact directory
frontend/              Next.js dashboard
src/health_ml/         Reusable ML pipeline used by notebooks and exploration routes
scripts/               Dataset generation, validation, stress testing, visualization scripts
data/                  Small canonical CSV inputs
dataset/               Runtime uploads, processed data, and local SQLite DB
notebooks*/            Original and refined exploratory notebooks
test_csv/              Sample CSVs for upload/integration testing
Dockerfile.backend     Backend container build
docker-compose.example.yml
```

Runtime folders such as `dataset/uploads`, `dataset/processed`, `outputs`, `analysis_outputs`, virtual environments, caches, and `node_modules` are intentionally ignored.

## Installation

### Backend

```bash
python -m venv .venv
. .venv/Scripts/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt
copy .env.example .env
python -m uvicorn backend.app.app:app --reload --host 0.0.0.0 --port 8000
```

### Frontend

```bash
cd frontend
npm ci
npm run dev
```

Open `http://localhost:3000`. The backend API is expected at `http://localhost:8000` unless `NEXT_PUBLIC_API_URL` is changed.

## Usage Guide

1. Start the backend.
2. Start the frontend.
3. Upload a CSV containing at least user and date columns. Common aliases such as `Id`, `ActivityDate`, `TotalSteps`, `Calories`, sleep, and heart-rate columns are normalized automatically.
4. Review upload warnings and quality metrics.
5. Explore anomaly results, cluster profiles, scatter plots, and model comparison views.
6. Generate a PDF report from the analysis screen when needed.

## API Documentation

FastAPI serves interactive API docs at:

- Swagger UI: `http://localhost:8000/docs`
- OpenAPI JSON: `http://localhost:8000/openapi.json`

Important endpoints:

- `GET /health` - service and model-store status.
- `POST /upload_data` - upload a CSV file.
- `GET /upload_status?job_id=...` - check asynchronous ingestion.
- `POST /analyze_trajectory` - score a trajectory window.
- `GET /get_scatter` - retrieve projection and cluster data.
- `GET /dashboard_stats` - dashboard summary metrics.
- `POST /generate_report` - generate a PDF report.
- `GET /api/explore/*` - interactive model exploration endpoints.

## Deployment

1. Copy `.env.example` to `.env` and set production values.
2. Set `APP_ENV=production`.
3. Set `CORS_ORIGINS` to the exact frontend origin; wildcard origins are rejected in production.
4. Set `SESSION_COOKIE_SECURE=true` when serving over HTTPS.
5. Mount trained model artifacts into `backend/models`.
6. Run:

```bash
docker compose -f docker-compose.example.yml up --build
```

## Screenshots

Add screenshots after deployment or local verification:

- Dashboard overview
- Upload workflow
- Cluster exploration
- Anomaly analysis
- PDF report preview

## Security Notes

- Do not commit `.env` or API keys.
- A local Gemini API key was found during audit; rotate it before publishing.
- Production deployments should add real authentication and authorization. The current session layer is suitable for demos and academic review, not protected multi-user production.
- Uploaded health data can be sensitive. Store only de-identified datasets and configure retention policies.

## Future Improvements

- Add OAuth2/JWT authentication and role-based authorization.
- Add Alembic migrations or a managed database for production.
- Add CI for backend tests, frontend type checking, Docker builds, and secret scanning.
- Publish model training scripts with reproducible artifact generation.
- Add model cards and data cards for production governance.
- Replace broad dependency pins with a lockfile workflow.

## License

MIT. See [LICENSE](LICENSE).
