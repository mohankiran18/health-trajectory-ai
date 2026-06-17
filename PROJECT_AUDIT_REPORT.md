# Project Audit Report

Audit date: 2026-06-17

## 1. Executive Summary

Health Trajectory AI is a medium-complexity full-stack ML application for wearable-health trajectory analytics. It combines a FastAPI backend, a Next.js dashboard, SQLite-backed upload/job metadata, and unsupervised ML workflows for clustering and anomaly detection.

Strengths:

- Clear domain focus with CSV ingestion, quality scoring, clustering, anomaly detection, and PDF reporting.
- Good separation between API routes, services, and reusable ML pipeline code.
- Optional Gemini integration falls back to deterministic text when unavailable.
- Existing backend tests cover upload, inference, trajectory, config, and dashboard-stat paths.

Weaknesses:

- No Git repository was initialized at audit start.
- Runtime artifacts, `node_modules`, virtual environments, uploads, caches, and generated outputs were present in the working directory.
- Local `.env` contained a real API key and must not be committed.
- Authentication is demo-grade; production needs a real identity and authorization layer.
- Dependency files were inconsistent between root and backend manifests.

Complexity level: medium to high for an academic project because it spans frontend, backend, ML artifacts, async ingestion, reporting, and deployment.

## 2. Architecture Report

The system has four main layers:

- Frontend: Next.js pages and React components in `frontend/src`. It calls the backend through Axios utilities in `frontend/src/utils`.
- Backend API: FastAPI app in `backend/app/app.py`, with routes under `backend/app/routes`.
- Services: Upload processing, inference, clustering, metadata, monitoring, PDF generation, Gemini explanations, and SQLite job/session persistence under `backend/app/services`.
- ML pipeline: Reusable modeling utilities in `src/health_ml/pipeline.py`, plus trained artifacts in `backend/models`.

Primary data flow:

1. The user uploads a CSV through the dashboard.
2. `POST /upload_data` validates the file, normalizes aliases, records a job, stores the raw upload, and returns a queued status.
3. The worker processes queued jobs into `dataset/processed`, builds feature windows, and records status in SQLite.
4. Analysis endpoints score trajectory windows using loaded model artifacts.
5. Cluster and exploration endpoints produce PCA projections, clustering diagnostics, and model comparison data.
6. Report endpoints generate PDFs and optionally use Gemini for narrative explanations.

Inputs:

- Wearable CSV files with user, date, activity, sleep, and heart-rate fields.
- Optional model artifacts in `backend/models`.
- Optional environment variables from `.env`.

Outputs:

- API JSON responses.
- Processed CSVs under `dataset/processed`.
- Upload manifests and logs under `dataset/logs`.
- PDF reports.

## 3. Security Report

Findings:

- High: A real-looking Gemini API key was present in local `.env`. `.env` is ignored, but the key should be rotated before publishing.
- High: No real authentication or authorization is enforced. The backend assigns default development users and sessions.
- Medium: Uploaded health data is stored on disk. This is acceptable for local demos but requires de-identification, access controls, encryption, and retention rules in production.
- Medium: Production CORS previously accepted whatever was configured, including wildcard origins. The app now rejects wildcard CORS in production.
- Low: Cookie security settings were hardcoded. They are now environment-driven through `SESSION_COOKIE_SECURE`, `SESSION_COOKIE_HTTPONLY`, and `SESSION_COOKIE_SAMESITE`.

Fixes applied:

- Strengthened `.gitignore` so `.env`, uploads, processed data, caches, virtual environments, generated outputs, model binaries, and archives are not committed.
- Replaced `.env.example` with a clean secret-free template.
- Added production CORS wildcard rejection.
- Added environment-driven session cookie settings.

## 4. Dependency Report

Python:

- Root `requirements.txt` supports notebooks and general ML workflows with broad modern version ranges.
- `backend/requirements.txt` is pinned for the FastAPI backend and Pydantic v1 compatibility.
- Added `google-generativeai` to backend requirements because backend services import it.
- Pinned `reportlab` because PDF generation imports it directly.

Frontend:

- `frontend/package.json` uses Next.js 14, React 18, Tailwind, Plotly, Chart.js, Axios, Framer Motion, and Lucide icons.
- Added `npm run typecheck`.
- `node_modules` is present locally but is ignored and should not be committed.
- `npm audit fix` was applied. The remaining audit findings are one high-severity Next.js advisory group and one moderate PostCSS advisory that npm reports as requiring a breaking `next@16` force upgrade.

Potential dependency risks:

- `fastapi==0.95.2`, `pydantic==1.10.13`, and some notebook-era packages are older. Upgrade planning should be tested carefully because TensorFlow and Pydantic compatibility can cascade.
- Python advisory scanning requires adding a tool such as `pip-audit`; it is not installed in the current backend virtual environment.

## 5. AI/ML Report

Dataset handling:

- Supports canonical Fitabase-style CSVs and flexible upload aliases.
- Missing optional sensor values are imputed with per-user forward/backward fill, user mean, and global median fallback.
- Upload quality metrics track missing, invalid, and imputed cells.

Feature engineering:

- Core features include steps, distance, calories, active minutes, sedentary minutes, sleep duration, sleep efficiency, resting heart rate, active minutes, and activity balance.
- Trajectory windows are generated for sequence-aware inference.

Models:

- K-Means, GMM, DBSCAN, hierarchical clustering, PCA, Isolation Forest, and optional dense/sequence autoencoders.
- Evaluation metrics include silhouette, Davies-Bouldin, Calinski-Harabasz, inertia, AIC/BIC, and anomaly rates.

Production-readiness:

- Good for demos and academic evaluation.
- Not production-ready for regulated health use without authentication, data governance, reproducible model training, monitoring, drift alerts, and documented validation on representative datasets.

## 6. Improvement Report

High Priority:

- Rotate the exposed Gemini API key.
- Add real authentication and authorization.
- Add CI with backend tests, frontend type checking, secret scanning, and Docker build checks.
- Document and automate model artifact generation.

Medium Priority:

- Add database migrations and move production deployments off local SQLite.
- Add structured model cards and data cards.
- Add retention cleanup for uploaded/processed health data.
- Add stricter TypeScript settings over time.

Low Priority:

- Consolidate historical reports and notebooks into a smaller documentation structure.
- Add screenshots to the README after a local or cloud deployment.
- Add a Makefile or task runner for common commands.

## 7. GitHub Readiness Checklist

- Repository audit completed: PASS
- Secret scan completed: PASS with action required to rotate local key
- `.gitignore` expanded: PASS
- `.gitattributes` added: PASS
- `.env.example` cleaned: PASS
- README generated: PASS
- CONTRIBUTING added: PASS
- LICENSE added: PASS
- CHANGELOG added: PASS
- Docker Compose fixed: PASS
- Frontend Dockerfile added: PASS
- Backend tests run: PASS, `16 passed`
- Frontend type check/build run: PASS
- Frontend npm audit: PARTIAL, two remaining Next/PostCSS findings require a breaking Next major upgrade
- Git initialized and pushed: pending GitHub details and authentication

## 8. Production-Readiness Verdict

The repository is GitHub-ready after verification and push, but the application is not yet production-ready for sensitive health workloads. It is suitable as an academic/demo ML project once the local API key is rotated and ignored artifacts are kept out of Git.
