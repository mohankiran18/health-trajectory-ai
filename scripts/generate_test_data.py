"""Generate 4 realistic test CSV datasets for the Health Trajectory AI system.

Each dataset models a distinct behavioral pattern so that clustering, PCA, and
trajectory analysis produce visibly different outputs.

Usage:
    python scripts/generate_test_data.py
"""
import os
import numpy as np
import pandas as pd
from pathlib import Path

SEED = 42
rng = np.random.default_rng(SEED)

OUT_DIR = Path(__file__).resolve().parent.parent / "test_uploads"
OUT_DIR.mkdir(exist_ok=True)

USERS_PER_FILE = 8
DAYS_PER_USER = 25

def _dates(n: int):
    return pd.date_range("2024-03-01", periods=n, freq="D").strftime("%Y-%m-%d").tolist()


def _user_ids(prefix: str, count: int):
    return [f"{prefix}_{i+1:03d}" for i in range(count)]


# ═══════════════════════════════════════════════════════════════════
# 1. full_data.csv — Healthy, Balanced Users
# ═══════════════════════════════════════════════════════════════════
def generate_full_data():
    rows = []
    users = _user_ids("healthy", USERS_PER_FILE)
    for uid in users:
        dates = _dates(DAYS_PER_USER)
        # Each user gets a slightly different baseline
        base_steps = rng.integers(8000, 14000)
        base_cal = rng.integers(1800, 2600)
        base_sleep = rng.integers(380, 480)
        base_hr = rng.uniform(62, 78)
        for d in dates:
            rows.append({
                "user_id": uid,
                "date": d,
                "TotalSteps": int(base_steps + rng.normal(0, 800)),
                "Calories": int(base_cal + rng.normal(0, 150)),
                "VeryActiveMinutes": int(max(5, 30 + rng.normal(0, 8))),
                "FairlyActiveMinutes": int(max(2, 15 + rng.normal(0, 5))),
                "LightlyActiveMinutes": int(max(10, 180 + rng.normal(0, 25))),
                "SedentaryMinutes": int(max(200, 680 + rng.normal(0, 60))),
                "TotalMinutesAsleep": int(max(240, base_sleep + rng.normal(0, 25))),
                "TotalTimeInBed": int(max(260, base_sleep + 30 + rng.normal(0, 20))),
                "hr_mean": round(float(base_hr + rng.normal(0, 2)), 1),
                "hr_std": round(float(max(2, 5 + rng.normal(0, 1.5))), 1),
            })
    df = pd.DataFrame(rows)
    path = OUT_DIR / "full_data.csv"
    df.to_csv(path, index=False)
    print(f"[OK] {path.name}: {len(df)} rows, {len(users)} users - Healthy balanced data")
    return df


# ═══════════════════════════════════════════════════════════════════
# 2. missing_hr.csv — Active but no HR column
# ═══════════════════════════════════════════════════════════════════
def generate_missing_hr():
    rows = []
    users = _user_ids("active", USERS_PER_FILE)
    for uid in users:
        dates = _dates(DAYS_PER_USER)
        base_steps = rng.integers(9000, 15000)
        base_cal = rng.integers(2000, 2800)
        base_sleep = rng.integers(360, 460)
        for d in dates:
            rows.append({
                "user_id": uid,
                "date": d,
                "TotalSteps": int(base_steps + rng.normal(0, 1200)),
                "Calories": int(base_cal + rng.normal(0, 200)),
                "VeryActiveMinutes": int(max(10, 45 + rng.normal(0, 12))),
                "FairlyActiveMinutes": int(max(5, 20 + rng.normal(0, 7))),
                "LightlyActiveMinutes": int(max(30, 200 + rng.normal(0, 30))),
                "SedentaryMinutes": int(max(180, 600 + rng.normal(0, 80))),
                "TotalMinutesAsleep": int(max(200, base_sleep + rng.normal(0, 35))),
                "TotalTimeInBed": int(max(220, base_sleep + 25 + rng.normal(0, 25))),
                # INTENTIONALLY NO hr_mean or hr_std columns
            })
    df = pd.DataFrame(rows)
    path = OUT_DIR / "missing_hr.csv"
    df.to_csv(path, index=False)
    print(f"[OK] {path.name}: {len(df)} rows, {len(users)} users - No HR columns")
    return df


# ═══════════════════════════════════════════════════════════════════
# 3. missing_sleep.csv — Irregular lifestyle, no sleep data
# ═══════════════════════════════════════════════════════════════════
def generate_missing_sleep():
    rows = []
    users = _user_ids("irregular", USERS_PER_FILE)
    for uid in users:
        dates = _dates(DAYS_PER_USER)
        # Irregular: some days very active, some very sedentary
        for i, d in enumerate(dates):
            is_active_day = rng.random() > 0.4
            if is_active_day:
                steps = int(rng.integers(7000, 16000))
                active = int(rng.integers(20, 60))
                sed = int(rng.integers(400, 700))
            else:
                steps = int(rng.integers(1000, 4000))
                active = int(rng.integers(0, 10))
                sed = int(rng.integers(800, 1200))

            # HR fluctuates significantly
            hr_base = 72 + rng.normal(0, 8)
            rows.append({
                "user_id": uid,
                "date": d,
                "TotalSteps": steps,
                "Calories": int(1600 + steps * 0.08 + rng.normal(0, 100)),
                "VeryActiveMinutes": active,
                "FairlyActiveMinutes": int(max(0, 12 + rng.normal(0, 6))),
                "LightlyActiveMinutes": int(max(10, 150 + rng.normal(0, 40))),
                "SedentaryMinutes": sed,
                # NO sleep columns
                "hr_mean": round(float(max(55, hr_base)), 1),
                "hr_std": round(float(max(2, 7 + rng.normal(0, 3))), 1),
            })
    df = pd.DataFrame(rows)
    path = OUT_DIR / "missing_sleep.csv"
    df.to_csv(path, index=False)
    print(f"[OK] {path.name}: {len(df)} rows, {len(users)} users - No sleep data, fluctuating HR")
    return df


# ═══════════════════════════════════════════════════════════════════
# 4. poor_quality.csv — Noisy, 40-50% missing values
# ═══════════════════════════════════════════════════════════════════
def generate_poor_quality():
    rows = []
    users = _user_ids("noisy", USERS_PER_FILE)
    for uid in users:
        dates = _dates(DAYS_PER_USER)
        for d in dates:
            row = {
                "user_id": uid,
                "date": d,
                "TotalSteps": int(rng.integers(0, 20000)) if rng.random() > 0.4 else None,
                "Calories": int(rng.integers(800, 3500)) if rng.random() > 0.45 else None,
                "VeryActiveMinutes": int(rng.integers(0, 90)) if rng.random() > 0.5 else None,
                "FairlyActiveMinutes": int(rng.integers(0, 45)) if rng.random() > 0.5 else None,
                "LightlyActiveMinutes": int(rng.integers(0, 350)) if rng.random() > 0.45 else None,
                "SedentaryMinutes": int(rng.integers(0, 1440)) if rng.random() > 0.4 else None,
                "TotalMinutesAsleep": int(rng.integers(0, 600)) if rng.random() > 0.55 else None,
                "TotalTimeInBed": int(rng.integers(0, 700)) if rng.random() > 0.55 else None,
                "hr_mean": round(float(rng.uniform(50, 110)), 1) if rng.random() > 0.5 else None,
                "hr_std": round(float(rng.uniform(1, 20)), 1) if rng.random() > 0.5 else None,
            }
            rows.append(row)
    df = pd.DataFrame(rows)
    total_cells = df.shape[0] * (df.shape[1] - 2)  # exclude user_id and date
    missing_cells = df.drop(columns=["user_id", "date"]).isna().sum().sum()
    pct = missing_cells / total_cells * 100
    path = OUT_DIR / "poor_quality.csv"
    df.to_csv(path, index=False)
    print(f"[OK] {path.name}: {len(df)} rows, {len(users)} users - {pct:.1f}% missing values")
    return df


if __name__ == "__main__":
    print("=" * 60)
    print("Generating test datasets for Health Trajectory AI")
    print("=" * 60)
    generate_full_data()
    generate_missing_hr()
    generate_missing_sleep()
    generate_poor_quality()
    print("=" * 60)
    print(f"All datasets saved to: {OUT_DIR}")
