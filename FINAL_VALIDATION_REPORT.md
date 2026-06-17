# Final Validation Report

## Scope

This validation pass covered:

- Backend artifact loading and readiness
- Rolling-window feature generation
- Adaptive clustering on uploaded datasets
- Sequence anomaly consistency (7-day windows only)
- Upload parsing and processed dataset loading
- Frontend TypeScript validation

## Verification Results

- Backend tests: `16 passed`
- Frontend TypeScript: `npx tsc --noEmit` passed
- Dataset validation:
  - `test_uploads/full_data.csv`
  - `test_uploads/missing_hr.csv`
  - `test_uploads/missing_sleep.csv`
  - `test_uploads/poor_quality.csv`

## Key Outcomes

### 1. Clustering no longer collapses on the curated small datasets

Using rolling 7-day windows per user, each 200-row test dataset produced `152` windows.

- `full_data.csv`: `k=10`, non-collapsed, silhouette `0.3372`
- `missing_hr.csv`: `k=10`, non-collapsed, silhouette `0.3253`
- `missing_sleep.csv`: `k=10`, non-collapsed, silhouette `0.3608`
- `poor_quality.csv`: `k=10`, non-collapsed, silhouette `0.3864`

All four datasets produced different cluster distributions and different missingness patterns.

### 2. Model loading now relies on artifact state, not reference CSV fallbacks

- `ModelStore` loads production artifacts directly
- reference scatter/bootstrap state is no longer built from `features.csv` / `features_labeled.csv`
- dashboard metadata still uses model summary artifacts, not fallback feature tables

### 3. Anomaly sequence handling is now consistent

- sequence anomaly inference requires exactly `7` daily rows
- rolling upload analysis uses exact 7-day windows
- inconsistent sequence lengths are rejected instead of silently flowing through

### 4. Frontend integration is aligned with uploaded datasets

- dashboard, clusters, and anomalies pages request scatter data for the latest uploaded dataset when available
- sidebar backend status is dynamic
- upload page routes back to the real dashboard path
- health polling is slightly delayed to avoid first-load error flashes

## Remaining Notes

- `next build` could not be fully exercised inside the current sandbox because Next.js worker spawning hit a Windows `EPERM` restriction. TypeScript validation completed successfully with `npx tsc --noEmit`.
- Existing historical uploaded jobs created before this refactor may still point at older feature files. The backend now regenerates rolling-window features from processed daily data when needed.
