import numpy as np
import pandas as pd

from backend.app.services.model_store import ModelStore

WINDOW_SIZE = 7

SENSOR_COLS = [
    "TotalSteps",
    "Calories",
    "VeryActiveMinutes",
    "FairlyActiveMinutes",
    "LightlyActiveMinutes",
    "SedentaryMinutes",
    "TotalMinutesAsleep",
    "TotalTimeInBed",
    "hr_mean",
    "hr_std",
]
SEQUENCE_COLS = [
    "TotalSteps",
    "Calories",
    "VeryActiveMinutes",
    "SedentaryMinutes",
    "TotalMinutesAsleep",
    "hr_mean",
    "hr_std",
    "sleep_observed",
    "hr_observed",
    "segment_missingness_mean",
]


def _compute_slope(values: np.ndarray) -> float:
    if len(values) <= 1:
        return 0.0
    x = np.arange(len(values), dtype=float)
    return float(np.polyfit(x, values, 1)[0])


def _numeric_series(frame: pd.DataFrame, column: str) -> np.ndarray:
    if column not in frame.columns:
        return np.array([], dtype=float)

    series = pd.to_numeric(frame[column], errors="coerce")
    if series.notna().any():
        filled = series.ffill().bfill()
        median = filled.median(skipna=True)
        if pd.notna(median):
            filled = filled.fillna(median)
        return filled.to_numpy(dtype=float)

    return np.array([], dtype=float)


def _summarize(values: np.ndarray) -> dict[str, float]:
    if values.size == 0:
        return {
            "mean": 0.0,
            "std": 0.0,
            "min": 0.0,
            "max": 0.0,
            "slope": 0.0,
            "range": 0.0,
        }

    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "slope": _compute_slope(values),
        "range": float(np.ptp(values)),
    }


def build_feature_row(window_df: pd.DataFrame) -> dict[str, float]:
    row: dict[str, float] = {}

    for col in SENSOR_COLS:
        stats = _summarize(_numeric_series(window_df, col))
        row[f"{col}__mean"] = stats["mean"]
        row[f"{col}__std"] = stats["std"]
        row[f"{col}__min"] = stats["min"]
        row[f"{col}__max"] = stats["max"]
        row[f"{col}__slope"] = stats["slope"]
        row[f"{col}__range"] = stats["range"]

    steps_mean = row.get("TotalSteps__mean", 0.0)
    cal_mean = row.get("Calories__mean", 0.0)
    sed_mean = row.get("SedentaryMinutes__mean", 1.0)
    active_mean = row.get("VeryActiveMinutes__mean", 0.0)
    fair_mean = row.get("FairlyActiveMinutes__mean", 0.0)
    light_mean = row.get("LightlyActiveMinutes__mean", 0.0)
    sleep_mean = row.get("TotalMinutesAsleep__mean", 0.0)
    bed_mean = row.get("TotalTimeInBed__mean", 0.0)
    total_active = active_mean + fair_mean + light_mean

    row["activity_ratio"] = total_active / max(sed_mean, 1.0)
    row["calorie_efficiency"] = cal_mean / max(steps_mean, 1.0)
    row["intensity_score"] = (active_mean * 3 + fair_mean * 2 + light_mean) / max(total_active + sed_mean, 1.0)
    row["sleep_quality_index"] = sleep_mean / max(bed_mean, 1.0)
    row["sleep_efficiency"] = (sleep_mean / max(bed_mean, 1.0)) * 60.0
    row["activity_sleep_balance"] = total_active / max(sleep_mean, 1.0)
    row["hr_variability"] = row.get("hr_std__mean", 0.0) + row.get("hr_mean__std", 0.0)
    row["stress_indicator"] = row.get("hr_mean__slope", 0.0) - row.get("TotalMinutesAsleep__slope", 0.0)
    row["activity_decline"] = row.get("SedentaryMinutes__slope", 0.0) - row.get("TotalSteps__slope", 0.0)
    row["steps_per_calorie"] = steps_mean / max(cal_mean, 1.0)

    try:
        if "date" in window_df.columns and len(window_df):
            end_date = pd.to_datetime(window_df["date"].iloc[-1], errors="coerce")
            if pd.notna(end_date):
                row["is_weekend"] = float(end_date.weekday() >= 5)
                row["day_of_week"] = float(end_date.weekday())
            else:
                row["is_weekend"] = 0.0
                row["day_of_week"] = 0.0
        else:
            row["is_weekend"] = 0.0
            row["day_of_week"] = 0.0
    except Exception:
        row["is_weekend"] = 0.0
        row["day_of_week"] = 0.0

    if "hr_observed" in window_df.columns:
        hr_presence = float(pd.to_numeric(window_df["hr_observed"], errors="coerce").fillna(0).mean())
    else:
        hr_presence = float(pd.to_numeric(window_df.get("hr_mean"), errors="coerce").notna().mean()) if "hr_mean" in window_df else 0.0

    if "sleep_observed" in window_df.columns:
        sleep_presence = float(pd.to_numeric(window_df["sleep_observed"], errors="coerce").fillna(0).mean())
    else:
        sleep_presence = (
            float(pd.to_numeric(window_df.get("TotalMinutesAsleep"), errors="coerce").notna().mean())
            if "TotalMinutesAsleep" in window_df
            else 0.0
        )

    row["has_hr"] = float(hr_presence > 0.0)
    row["has_sleep"] = float(sleep_presence > 0.0)
    row["hr_observed_ratio"] = hr_presence
    row["sleep_observed_ratio"] = sleep_presence
    row["segment_missingness_mean"] = float(
        1.0 - np.mean([row["has_hr"], row["has_sleep"]])
    )

    return row


def generate_feature_windows(window_source_df: pd.DataFrame, window_size: int = WINDOW_SIZE, step: int = 1) -> pd.DataFrame:
    if window_source_df.empty:
        return pd.DataFrame()

    frame = window_source_df.copy()
    if "date" in frame.columns:
        frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
        frame = frame[frame["date"].notna()]

    frame = frame.sort_values(["user_id", "date"]).reset_index(drop=True)
    rows: list[dict[str, float | str | int]] = []

    for user_id, user_df in frame.groupby("user_id", sort=False):
        user_df = user_df.sort_values("date").reset_index(drop=True)
        if len(user_df) < window_size:
            padded = user_df.copy()
            while len(padded) < window_size and len(padded) > 0:
                next_row = padded.iloc[[-1]].copy()
                next_row["date"] = pd.to_datetime(next_row["date"]) + pd.Timedelta(days=1)
                padded = pd.concat([padded, next_row], ignore_index=True)
            user_df = padded.reset_index(drop=True)

        for start in range(0, len(user_df) - window_size + 1, max(step, 1)):
            window_df = user_df.iloc[start : start + window_size].copy()
            feature_data = build_feature_row(window_df)
            feature_data["user_id"] = str(user_id)
            feature_data["window_index"] = int(len(rows))
            feature_data["window_start"] = window_df["date"].iloc[0].strftime("%Y-%m-%d")
            feature_data["window_end"] = window_df["date"].iloc[-1].strftime("%Y-%m-%d")
            feature_data["rows"] = int(len(window_df))
            rows.append(feature_data)

    return pd.DataFrame(rows)


def window_to_feature_vector(window_df: pd.DataFrame) -> np.ndarray:
    feature_row = build_feature_row(window_df)
    if ModelStore.feature_cols:
        vec = np.array([feature_row.get(col, 0.0) for col in ModelStore.feature_cols], dtype=float)
    else:
        vec = np.array(list(feature_row.values()), dtype=float)
    vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
    return vec.reshape(1, -1)


def window_to_sequence_array(window_df: pd.DataFrame) -> np.ndarray:
    frame = window_df.copy()
    if "date" in frame.columns:
        frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
        frame = frame.sort_values("date")
    if len(frame) != WINDOW_SIZE:
        raise ValueError(f"Sequence anomaly model requires exactly {WINDOW_SIZE} daily samples")

    sequence_rows = []
    numeric_frame = frame.copy()
    for col in SEQUENCE_COLS:
        if col in {"sleep_observed", "hr_observed", "segment_missingness_mean"}:
            continue
        if col in numeric_frame.columns:
            numeric_frame[col] = pd.to_numeric(numeric_frame[col], errors="coerce")

    for _, row in numeric_frame.iterrows():
        sleep_observed = float(
            row.get("sleep_observed", 1.0 if pd.notna(row.get("TotalMinutesAsleep")) else 0.0)
        )
        hr_observed = float(row.get("hr_observed", 1.0 if pd.notna(row.get("hr_mean")) else 0.0))
        sequence_rows.append(
            [
                float(row.get("TotalSteps", 0.0) or 0.0),
                float(row.get("Calories", 0.0) or 0.0),
                float(row.get("VeryActiveMinutes", 0.0) or 0.0),
                float(row.get("SedentaryMinutes", 0.0) or 0.0),
                float(row.get("TotalMinutesAsleep", 0.0) or 0.0),
                float(row.get("hr_mean", 0.0) or 0.0),
                float(row.get("hr_std", 0.0) or 0.0),
                sleep_observed,
                hr_observed,
                float(row.get("segment_missingness_mean", 0.0) or 0.0),
            ]
        )

    arr = np.array(sequence_rows, dtype=float)
    return arr.reshape(1, arr.shape[0], arr.shape[1])
