"""
Health Trajectory Synthetic Data Generator
==========================================
Generates realistic healthcare trajectory CSVs calibrated to the actual
Fitbit Kaggle training distribution (scaler_production.pkl).

KEY INSIGHT: The training data defines SedentaryMinutes as ALL non-active time
(mean=1072, std=151) and TotalMinutesAsleep has a mean of ~82 due to heavy
zero-imputation in the training set. All profiles are calibrated accordingly.

Usage:
    python scripts/generate_health_csvs.py
    python scripts/generate_health_csvs.py --output-dir test_csv --days 30 --seed 42
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# ── Training Distribution Reference (from scaler_production.pkl) ──────────
# These are the EXACT mean/std the StandardScaler learned during training.
# All synthetic data must be calibrated relative to these values.
TRAINING_STATS = {
    # Feature                    (mean,        std)
    "TotalSteps":               (7825.12,     3881.75),
    "Calories":                 (2286.31,      567.52),
    "VeryActiveMinutes":        (  31.24,       22.08),
    "FairlyActiveMinutes":      (  16.06,       11.17),
    "LightlyActiveMinutes":     (  94.84,       81.83),
    # SedentaryMinutes: Fitbit counts ALL non-active time (sleep + idle + non-wear)
    "SedentaryMinutes":         (1072.12,      151.25),
    # TotalMinutesAsleep: mean is ~82 because ~26% of records had no sleep data (imputed to 0)
    "TotalMinutesAsleep":       (  81.74,      162.67),
    "TotalTimeInBed":           (  90.0,       170.0),
    "hr_mean":                  (  68.34,       10.10),
    "hr_std":                   (  13.98,        1.91),
}


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _correlated_calories(steps: float, active: float, rng: np.random.Generator) -> float:
    """Calories correlated with steps and active minutes (training relationship)."""
    base = 1500 + steps * 0.08 + active * 3.5
    return base + rng.normal(0, 40)


def _correlated_bed(sleep: float, rng: np.random.Generator) -> float:
    """Time in bed is slightly more than sleep time."""
    if sleep < 5:
        return sleep + rng.uniform(0, 15)
    return sleep + rng.uniform(10, 35)


def generate_profile(
    profile_name: str,
    days: int = 30,
    seed: int = 42,
    user_id: Optional[str] = None,
) -> pd.DataFrame:
    """Generate a single profile CSV DataFrame calibrated to training distribution."""
    rng = np.random.default_rng(seed)
    uid = user_id or profile_name.replace(" ", "_").lower()

    # Profile definitions: (base_value, daily_noise_std, daily_trend_slope)
    # All values are calibrated relative to TRAINING_STATS
    profiles = _get_profiles()
    if profile_name not in profiles:
        raise ValueError(f"Unknown profile: {profile_name}. Available: {list(profiles.keys())}")

    cfg = profiles[profile_name]
    rows = []
    base_date = pd.Timestamp("2024-01-01")

    for day in range(days):
        t = day / max(days - 1, 1)  # normalized time [0, 1]
        trend_factor = cfg.get("trend_fn", lambda t_: 0.0)(t)
        row = {"user_id": uid, "date": (base_date + pd.Timedelta(days=day)).strftime("%Y-%m-%d")}

        for col in ["TotalSteps", "VeryActiveMinutes", "FairlyActiveMinutes",
                     "LightlyActiveMinutes", "SedentaryMinutes", "TotalMinutesAsleep",
                     "hr_mean", "hr_std"]:
            base, noise_std, slope = cfg["features"][col]
            # Apply temporal trend
            val = base + slope * day + trend_factor * cfg.get("trend_scale", {}).get(col, 0)
            # Add daily noise
            val += rng.normal(0, noise_std)
            # Apply weekend effect if configured
            if cfg.get("weekend_effect") and pd.Timestamp(row["date"]).weekday() >= 5:
                val += cfg["weekend_effect"].get(col, 0)

            row[col] = _clamp(val, cfg.get("clamps", {}).get(col, (0, 99999))[0],
                                    cfg.get("clamps", {}).get(col, (0, 99999))[1])

        # Derived columns with correlation
        row["Calories"] = _clamp(
            _correlated_calories(row["TotalSteps"], row["VeryActiveMinutes"], rng),
            1200, 4500
        )
        row["TotalTimeInBed"] = _clamp(
            _correlated_bed(row["TotalMinutesAsleep"], rng), 0, 800
        )
        row["TotalDistance"] = round(row["TotalSteps"] * 0.0007 + rng.normal(0, 0.1), 4)

        # Round appropriately
        for col in ["TotalSteps", "VeryActiveMinutes", "FairlyActiveMinutes",
                     "LightlyActiveMinutes", "SedentaryMinutes", "TotalMinutesAsleep",
                     "TotalTimeInBed"]:
            row[col] = max(0, round(row[col]))
        row["Calories"] = round(row["Calories"], 2)
        row["hr_mean"] = round(row["hr_mean"], 2)
        row["hr_std"] = round(row["hr_std"], 2)
        row["TotalDistance"] = round(row["TotalDistance"], 4)

        rows.append(row)

    df = pd.DataFrame(rows)
    col_order = ["user_id", "date", "TotalSteps", "TotalDistance", "Calories",
                 "VeryActiveMinutes", "FairlyActiveMinutes", "LightlyActiveMinutes",
                 "SedentaryMinutes", "TotalMinutesAsleep", "TotalTimeInBed",
                 "hr_mean", "hr_std"]
    return df[col_order]


def _get_profiles() -> Dict:
    """
    Define all 8 profiles calibrated to the Fitbit training distribution.

    Each feature tuple is: (base_value, daily_noise_std, daily_trend_slope)
    base_value: centered around the training mean for that feature
    daily_noise_std: realistic daily variability
    daily_trend_slope: per-day linear change (for trending profiles)
    """
    return {
        # ── PROFILE 1: Healthy Normal ───────────────────────────────────
        # Right at the training distribution center. Should produce LOW risk.
        # SedentaryMinutes ~1070 (training mean), Sleep ~80 (training mean),
        # HR ~68 (training mean), Steps ~7800 (training mean)
        "healthy_normal": {
            "features": {
                #                       base,    noise,  slope
                "TotalSteps":          (7800,    800,    0),
                "VeryActiveMinutes":   (  30,      6,    0),
                "FairlyActiveMinutes": (  16,      4,    0),
                "LightlyActiveMinutes":(  95,     15,    0),
                "SedentaryMinutes":    (1070,     30,    0),
                "TotalMinutesAsleep":  (  80,     20,    0),
                "hr_mean":             (  68,      2,    0),
                "hr_std":              (  14,    0.5,    0),
            },
            "clamps": {"TotalMinutesAsleep": (0, 500), "SedentaryMinutes": (800, 1400),
                       "hr_mean": (55, 95), "hr_std": (8, 22)},
        },

        # ── PROFILE 2: Athlete / High Activity ─────────────────────────
        # Higher steps (1-1.5σ above mean), lower sedentary (but still within range),
        # slightly lower HR. Should produce LOW-MEDIUM risk, different cluster.
        "athlete_high_activity": {
            "features": {
                "TotalSteps":          (12000,   1500,    0),
                "VeryActiveMinutes":   (  55,     10,     0),
                "FairlyActiveMinutes": (  22,      5,     0),
                "LightlyActiveMinutes":(  140,    20,     0),
                "SedentaryMinutes":    ( 950,     35,     0),
                "TotalMinutesAsleep":  ( 100,     25,     0),
                "hr_mean":             (  62,      2,     0),
                "hr_std":              (  14,    0.4,     0),
            },
            "clamps": {"TotalMinutesAsleep": (0, 500), "SedentaryMinutes": (700, 1300),
                       "hr_mean": (50, 85), "hr_std": (8, 22)},
        },

        # ── PROFILE 3: Improving Recovery ──────────────────────────────
        # Starts below average, gradually improves. Positive slopes on activity.
        # Steps: 5000 → 9000 over 30 days. Should produce LOW risk, "Improving" pattern.
        "improving_recovery": {
            "features": {
                "TotalSteps":          (5000,    600,    140),   # +140 steps/day
                "VeryActiveMinutes":   (  15,      5,    0.6),   # +0.6 min/day
                "FairlyActiveMinutes": (  10,      3,    0.2),
                "LightlyActiveMinutes":(  70,     12,    1.0),
                "SedentaryMinutes":    (1150,     25,   -2.5),   # decreasing
                "TotalMinutesAsleep":  (  50,     15,    1.0),   # improving sleep
                "hr_mean":             (  73,    1.5,   -0.1),   # HR stabilizing
                "hr_std":              (  15,    0.5,  -0.02),
            },
            "clamps": {"TotalMinutesAsleep": (0, 500), "SedentaryMinutes": (800, 1400),
                       "hr_mean": (55, 90), "hr_std": (8, 22)},
        },

        # ── PROFILE 4: Stable Average ──────────────────────────────────
        # Extremely low variance, very consistent. Near the training centroid.
        # Should produce LOW risk, "Stable" trajectory, smallest anomaly score.
        "stable_average": {
            "features": {
                "TotalSteps":          (7500,    300,    0),
                "VeryActiveMinutes":   (  28,      3,    0),
                "FairlyActiveMinutes": (  15,      2,    0),
                "LightlyActiveMinutes":(  90,      8,    0),
                "SedentaryMinutes":    (1080,     15,    0),
                "TotalMinutesAsleep":  (  75,     10,    0),
                "hr_mean":             (  69,    1.0,    0),
                "hr_std":              (  14,    0.3,    0),
            },
            "clamps": {"TotalMinutesAsleep": (0, 500), "SedentaryMinutes": (900, 1300),
                       "hr_mean": (60, 85), "hr_std": (10, 18)},
        },

        # ── PROFILE 5: Mild Risk ───────────────────────────────────────
        # Near the decision boundary: ~1-1.5σ deviation on some features.
        # Slightly elevated HR, lower activity. Should produce MEDIUM risk.
        "mild_risk": {
            "features": {
                "TotalSteps":          (4500,    700,    0),     # ~1σ below mean
                "VeryActiveMinutes":   (  12,      4,    0),     # ~1σ below mean
                "FairlyActiveMinutes": (   8,      3,    0),
                "LightlyActiveMinutes":(  50,     10,    0),
                "SedentaryMinutes":    (1200,     35,    0),     # ~1σ above mean
                "TotalMinutesAsleep":  (  40,     15,    0),     # below mean
                "hr_mean":             (  76,    2.5,    0),     # ~0.8σ above mean
                "hr_std":              (  15,    0.6,    0),
            },
            "clamps": {"TotalMinutesAsleep": (0, 500), "SedentaryMinutes": (900, 1440),
                       "hr_mean": (60, 95), "hr_std": (8, 22)},
        },

        # ── PROFILE 6: Sleep Deprivation ───────────────────────────────
        # Near-zero sleep (matches training zero-imputed pattern), elevated HR.
        # This is common in the training data. Should produce MEDIUM risk.
        "sleep_deprivation": {
            "features": {
                "TotalSteps":          (6500,    900,    0),
                "VeryActiveMinutes":   (  22,      7,    0),
                "FairlyActiveMinutes": (  12,      4,    0),
                "LightlyActiveMinutes":(  80,     15,    0),
                "SedentaryMinutes":    (1100,     30,    0),
                "TotalMinutesAsleep":  (   5,      8,    0),     # near-zero (matches training imputed)
                "hr_mean":             (  74,      3,    0),
                "hr_std":              (  14,    0.5,    0),
            },
            "clamps": {"TotalMinutesAsleep": (0, 60), "SedentaryMinutes": (850, 1400),
                       "hr_mean": (58, 95), "hr_std": (8, 22)},
        },

        # ── PROFILE 7: Sedentary Office Worker ─────────────────────────
        # Low steps, high sedentary (within training distribution). 
        # Should produce LOW-MEDIUM risk, sedentary cluster assignment.
        "sedentary_office_worker": {
            "features": {
                "TotalSteps":          (3500,    500,    0),
                "VeryActiveMinutes":   (   8,      3,    0),
                "FairlyActiveMinutes": (   5,      2,    0),
                "LightlyActiveMinutes":(  40,      8,    0),
                "SedentaryMinutes":    (1200,     30,    0),
                "TotalMinutesAsleep":  (  70,     18,    0),
                "hr_mean":             (  72,      2,    0),
                "hr_std":              (  14,    0.4,    0),
            },
            "clamps": {"TotalMinutesAsleep": (0, 500), "SedentaryMinutes": (950, 1440),
                       "hr_mean": (58, 90), "hr_std": (8, 22)},
        },

        # ── PROFILE 8: Noisy Edge Case ─────────────────────────────────
        # High variance, some days normal, some days extreme. Statistical drift.
        # Should produce MEDIUM-HIGH risk, "Irregular" trajectory.
        "noisy_edge_case": {
            "features": {
                "TotalSteps":          (7000,   3000,    0),     # Very high noise
                "VeryActiveMinutes":   (  25,     15,    0),
                "FairlyActiveMinutes": (  14,      8,    0),
                "LightlyActiveMinutes":(  80,     40,    0),
                "SedentaryMinutes":    (1060,     80,    0),     # High variance
                "TotalMinutesAsleep":  (  60,     50,    0),     # Wildly variable
                "hr_mean":             (  70,      6,    0),     # Unstable HR
                "hr_std":              (  14,    1.5,    0),
            },
            "clamps": {"TotalMinutesAsleep": (0, 500), "SedentaryMinutes": (700, 1440),
                       "hr_mean": (50, 100), "hr_std": (5, 25)},
            "weekend_effect": {"TotalSteps": -2000, "SedentaryMinutes": 80},
        },
    }


# ── Profile metadata for documentation ─────────────────────────────────
PROFILE_EXPECTATIONS = {
    "healthy_normal": {
        "expected_risk": "LOW",
        "expected_score_range": "0.05 – 0.30",
        "expected_trajectory": "Stable",
        "expected_cluster": "Near centroid (healthy average cluster)",
        "rationale": "All features centered at training mean. No significant deviations.",
    },
    "athlete_high_activity": {
        "expected_risk": "LOW to MEDIUM",
        "expected_score_range": "0.10 – 0.45",
        "expected_trajectory": "Stable",
        "expected_cluster": "High-activity cluster",
        "rationale": "Steps ~1.1σ above mean, SedentaryMinutes ~0.8σ below. Within distribution.",
    },
    "improving_recovery": {
        "expected_risk": "LOW",
        "expected_score_range": "0.05 – 0.35",
        "expected_trajectory": "Improving",
        "expected_cluster": "Transitioning from low-activity to moderate",
        "rationale": "Positive slopes on activity features. Late windows should be near centroid.",
    },
    "stable_average": {
        "expected_risk": "LOW",
        "expected_score_range": "0.02 – 0.20",
        "expected_trajectory": "Stable",
        "expected_cluster": "Dead-center of the training manifold",
        "rationale": "Lowest variance profile. All features tightly around training mean.",
    },
    "mild_risk": {
        "expected_risk": "MEDIUM",
        "expected_score_range": "0.35 – 0.60",
        "expected_trajectory": "Stable or Mixed",
        "expected_cluster": "Low-activity / borderline cluster",
        "rationale": "Multiple features at 1-1.5σ from mean. Near decision boundary.",
    },
    "sleep_deprivation": {
        "expected_risk": "MEDIUM",
        "expected_score_range": "0.20 – 0.55",
        "expected_trajectory": "Stable (sleep pattern matches training zero-imputed)",
        "expected_cluster": "Low-sleep cluster (common in training data)",
        "rationale": "Near-zero sleep matches training imputation pattern. Not truly OOD.",
    },
    "sedentary_office_worker": {
        "expected_risk": "LOW to MEDIUM",
        "expected_score_range": "0.10 – 0.45",
        "expected_trajectory": "Stable",
        "expected_cluster": "Sedentary / low-activity cluster",
        "rationale": "Low steps but high sedentary matches training distribution's sedentary group.",
    },
    "noisy_edge_case": {
        "expected_risk": "MEDIUM to HIGH",
        "expected_score_range": "0.40 – 0.75",
        "expected_trajectory": "Irregular",
        "expected_cluster": "Variable — depends on window",
        "rationale": "High variance across all features. Some windows will be OOD.",
    },
}


def generate_all(output_dir: str = "test_csv", days: int = 30, seed: int = 42) -> Dict[str, pd.DataFrame]:
    """Generate all 8 profile CSVs and save to output_dir."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    results = {}
    for i, (name, meta) in enumerate(PROFILE_EXPECTATIONS.items()):
        profile_seed = seed + i * 100
        df = generate_profile(name, days=days, seed=profile_seed, user_id=f"{name[:4]}_{i+1:02d}")
        filename = f"{name}.csv"
        filepath = out / filename
        df.to_csv(filepath, index=False)
        results[name] = df
        print(f"  [OK] {filename:35s} | {len(df):3d} rows | Risk: {meta['expected_risk']:15s} | {meta['rationale'][:60]}")

    print(f"\n  Generated {len(results)} CSV files in '{out.resolve()}'")
    return results


def print_distribution_comparison(results: Dict[str, pd.DataFrame]):
    """Print how each profile compares to the training distribution."""
    print("\n" + "=" * 100)
    print("DISTRIBUTION COMPARISON: Generated profiles vs Training Distribution")
    print("=" * 100)

    key_features = ["TotalSteps", "SedentaryMinutes", "TotalMinutesAsleep", "hr_mean", "hr_std"]
    header = f"{'Profile':<28s}"
    for feat in key_features:
        header += f" | {feat[:12]:>12s}"
    header += " | Expected Risk"
    print(header)
    print("-" * 100)

    # Training mean row
    row_str = f"{'[TRAINING MEAN]':<28s}"
    for feat in key_features:
        mean = TRAINING_STATS[feat][0]
        row_str += f" | {mean:12.1f}"
    row_str += " | (reference)"
    print(row_str)
    print("-" * 100)

    for name, df in results.items():
        row_str = f"{name:<28s}"
        for feat in key_features:
            val = df[feat].mean()
            tmean, tstd = TRAINING_STATS[feat]
            z = (val - tmean) / tstd if tstd > 0 else 0
            row_str += f" | {val:8.1f}({z:+.1f}sig)"
        row_str += f" | {PROFILE_EXPECTATIONS[name]['expected_risk']}"
        print(row_str)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate calibrated health trajectory CSVs")
    parser.add_argument("--output-dir", default="test_csv", help="Output directory")
    parser.add_argument("--days", type=int, default=30, help="Days per profile")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    print("=" * 62)
    print("  Health Trajectory Synthetic Data Generator")
    print("  Calibrated to Fitbit Kaggle Training Distribution")
    print("=" * 62 + "\n")

    results = generate_all(args.output_dir, args.days, args.seed)
    print_distribution_comparison(results)
