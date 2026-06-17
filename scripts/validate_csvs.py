"""
Validation Script: Verify synthetic CSVs against the trained ML pipeline
========================================================================
Loads each CSV through the exact same feature engineering and scaling pipeline,
computes z-scores, and predicts anomaly scores using the production models.
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.services.trajectory import build_feature_row, WINDOW_SIZE

MODEL_DIR = PROJECT_ROOT / "backend" / "models"
TEST_CSV_DIR = PROJECT_ROOT / "test_csv"


def load_models():
    """Load production model artifacts."""
    scaler = joblib.load(MODEL_DIR / "scaler_production.pkl")
    pca = joblib.load(MODEL_DIR / "pca_production.pkl")
    iso_forest = joblib.load(MODEL_DIR / "anomaly_model.pkl")
    feature_cols = json.loads((MODEL_DIR / "feature_cols.json").read_text())
    config = json.loads((MODEL_DIR / "config.json").read_text())

    ae = None
    try:
        import tensorflow as tf
        ae_path = MODEL_DIR / "autoencoder_fixed.h5"
        if not ae_path.exists():
            ae_path = MODEL_DIR / "autoencoder.h5"
        if ae_path.exists():
            ae = tf.keras.models.load_model(str(ae_path), compile=False)
    except Exception:
        pass

    return scaler, pca, iso_forest, ae, feature_cols, config


def process_csv(csv_path, feature_cols):
    """Process a CSV through the feature engineering pipeline (7-day windows)."""
    df = pd.read_csv(csv_path)

    # Rename Id -> user_id if needed
    if "Id" in df.columns and "user_id" not in df.columns:
        df = df.rename(columns={"Id": "user_id"})
    if "ActivityDate" in df.columns and "date" not in df.columns:
        df = df.rename(columns={"ActivityDate": "date"})

    if "date" not in df.columns or "user_id" not in df.columns:
        return None

    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    # Add observation columns
    df["hr_observed"] = df["hr_mean"].notna().astype(float) if "hr_mean" in df.columns else 0.0
    df["sleep_observed"] = df["TotalMinutesAsleep"].notna().astype(float) if "TotalMinutesAsleep" in df.columns else 0.0

    df = df.sort_values(["user_id", "date"]).reset_index(drop=True)

    windows = []
    for uid, user_df in df.groupby("user_id"):
        user_df = user_df.sort_values("date").reset_index(drop=True)
        for start in range(0, len(user_df) - WINDOW_SIZE + 1, 1):
            window_df = user_df.iloc[start:start + WINDOW_SIZE]
            row = build_feature_row(window_df)
            windows.append(row)

    if not windows:
        return None

    feat_df = pd.DataFrame(windows)
    # Align columns to feature_cols
    X = feat_df.reindex(columns=feature_cols, fill_value=0.0).to_numpy(dtype=float)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X


def risk_level(score):
    if score < 0.50:
        return "LOW"
    if score < 0.72:
        return "MEDIUM"
    return "HIGH"


def validate_all():
    """Run validation on all test CSVs."""
    scaler, pca, iso_forest, ae, feature_cols, config = load_models()
    ae_threshold = config.get("ae_threshold", 1.4)

    csv_files = sorted(TEST_CSV_DIR.glob("*.csv"))
    if not csv_files:
        print("No CSV files found in test_csv/")
        return

    print("=" * 110)
    print("VALIDATION RESULTS: Synthetic CSVs through Production ML Pipeline")
    print("=" * 110)
    print(f"{'CSV File':<30s} | {'Windows':>7s} | {'IF Score':>8s} | {'AE Score':>8s} | {'Combined':>8s} | {'Risk':>8s} | {'Z-dist':>7s} | Status")
    print("-" * 110)

    results = []
    for csv_path in csv_files:
        X = process_csv(csv_path, feature_cols)
        if X is None:
            print(f"{csv_path.name:<30s} | {'SKIP':>7s} | Not enough data for windows")
            continue

        X_scaled = scaler.transform(X)

        # Z-score distance (average across windows)
        z_dists = np.sqrt(np.sum(X_scaled ** 2, axis=1))
        avg_z = float(np.mean(z_dists))

        # Isolation Forest scores
        if_raw = np.clip(-iso_forest.score_samples(X_scaled), 0.0, 1.0)
        avg_if = float(np.mean(if_raw))

        # Autoencoder scores
        avg_ae = 0.0
        if ae is not None:
            recon = ae.predict(X_scaled, verbose=0)
            ae_errors = np.mean((X_scaled - recon) ** 2, axis=1)
            ae_scores = np.clip(ae_errors / max(ae_threshold, 1e-8), 0.0, 1.0)
            avg_ae = float(np.mean(ae_scores))

        # Combined score (matching inference.py logic for if_dense_agreement)
        combined = (avg_if + avg_ae) / 2.0
        risk = risk_level(combined)

        status = "PASS" if risk != "HIGH" or "noisy" in csv_path.name or "mild" in csv_path.name else "CHECK"
        if risk == "LOW":
            status = "PASS (healthy)"

        print(f"{csv_path.name:<30s} | {len(X):>7d} | {avg_if:>8.4f} | {avg_ae:>8.4f} | {combined:>8.4f} | {risk:>8s} | {avg_z:>7.2f} | {status}")

        results.append({
            "file": csv_path.name,
            "windows": len(X),
            "if_score": avg_if,
            "ae_score": avg_ae,
            "combined": combined,
            "risk": risk,
            "z_distance": avg_z,
        })

    # Summary
    print("\n" + "=" * 110)
    print("SUMMARY")
    print("-" * 110)
    risk_counts = {}
    for r in results:
        risk_counts[r["risk"]] = risk_counts.get(r["risk"], 0) + 1

    for level in ["LOW", "MEDIUM", "HIGH"]:
        count = risk_counts.get(level, 0)
        print(f"  {level:>8s}: {count} datasets")

    low_count = risk_counts.get("LOW", 0)
    med_count = risk_counts.get("MEDIUM", 0)
    print(f"\n  Diversity check: {low_count} LOW + {med_count} MEDIUM + {risk_counts.get('HIGH', 0)} HIGH")
    if low_count >= 2:
        print("  [PASS] At least 2 datasets produce LOW risk (healthy trajectories)")
    else:
        print("  [WARN] Fewer than 2 datasets produce LOW risk")
    if med_count >= 1:
        print("  [PASS] At least 1 dataset produces MEDIUM risk")
    else:
        print("  [WARN] No datasets produce MEDIUM risk")

    # Feature z-score analysis
    print("\n" + "=" * 110)
    print("FEATURE Z-SCORE ANALYSIS (per-window mean z-scores for key features)")
    print("-" * 110)

    key_indices = []
    key_names = ["TotalSteps__mean", "SedentaryMinutes__mean", "TotalMinutesAsleep__mean", "hr_mean__mean"]
    for name in key_names:
        if name in feature_cols:
            key_indices.append((name, feature_cols.index(name)))

    print(f"{'CSV File':<30s}", end="")
    for name, _ in key_indices:
        print(f" | {name[:18]:>18s}", end="")
    print()
    print("-" * 110)

    for csv_path in csv_files:
        X = process_csv(csv_path, feature_cols)
        if X is None:
            continue
        X_scaled = scaler.transform(X)
        print(f"{csv_path.name:<30s}", end="")
        for name, idx in key_indices:
            z = float(np.mean(X_scaled[:, idx]))
            print(f" | {z:>14.2f} sig", end="")
        print()


if __name__ == "__main__":
    validate_all()
