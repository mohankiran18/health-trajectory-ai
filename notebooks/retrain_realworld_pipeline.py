"""
Production ML Pipeline: Real Fitbit Data -> Optimized Clustering
================================================================
Uses ONLY real Fitbit Kaggle data (both archive periods).
Applies aggressive feature engineering, outlier removal, and
multi-objective model selection to maximize clustering quality.
"""

from __future__ import annotations
import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
    precision_recall_fscore_support,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

try:
    import tensorflow as tf
    from tensorflow import keras
    HAS_TF = True
except ImportError:
    HAS_TF = False

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "dataset"
PROCESSED_DIR = DATASET_DIR / "processed"
MODEL_DIR = ROOT / "backend" / "models"
APR_DIR = ROOT / "archive" / "mturkfitbit_export_4.12.16-5.12.16" / "Fitabase Data 4.12.16-5.12.16"
MAR_DIR = ROOT / "archive" / "mturkfitbit_export_3.12.16-4.11.16" / "Fitabase Data 3.12.16-4.11.16"

RANDOM_STATE = 42
WINDOW_SIZE = 7
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
CONTAMINATION = 0.05
AE_THRESHOLD_PERCENTILE = 95
CLUSTER_K_RANGE = range(3, 11)
PCA_N_RANGE = range(2, 8)

# ── Raw sensor columns ────────────────────────────────────────
SENSOR_COLS = [
    "TotalSteps", "Calories", "VeryActiveMinutes", "FairlyActiveMinutes",
    "LightlyActiveMinutes", "SedentaryMinutes",
    "TotalMinutesAsleep", "TotalTimeInBed",
    "hr_mean", "hr_std",
]


@dataclass
class SplitData:
    train_mask: np.ndarray
    val_mask: np.ndarray
    test_mask: np.ndarray
    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    meta_train: pd.DataFrame
    meta_val: pd.DataFrame
    meta_test: pd.DataFrame


# ══════════════════════════════════════════════════════════════
# PHASE 1 — Load & Merge REAL Fitbit Data
# ══════════════════════════════════════════════════════════════

def _parse_mdy(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, format="%m/%d/%Y", errors="coerce")

def _parse_mdy_dt(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, format="%m/%d/%Y %I:%M:%S %p", errors="coerce")


def _load_activity(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["Id"] = df["Id"].astype(str)
    df["date"] = _parse_mdy(df["ActivityDate"])
    keep = ["Id", "date", "TotalSteps", "TotalDistance", "Calories",
            "VeryActiveMinutes", "FairlyActiveMinutes",
            "LightlyActiveMinutes", "SedentaryMinutes"]
    return df[[c for c in keep if c in df.columns]].dropna(subset=["date"]).sort_values(["Id", "date"])


def _load_sleep_day(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["Id"] = df["Id"].astype(str)
    df["date"] = _parse_mdy_dt(df["SleepDay"]).dt.normalize()
    agg = (df.dropna(subset=["date"])
           .groupby(["Id", "date"], as_index=False)
           .agg(TotalSleepRecords=("TotalSleepRecords", "max"),
                TotalMinutesAsleep=("TotalMinutesAsleep", "max"),
                TotalTimeInBed=("TotalTimeInBed", "max")))
    return agg.sort_values(["Id", "date"])


def _load_sleep_from_minutes(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["Id"] = df["Id"].astype(str)
    df["datetime"] = _parse_mdy_dt(df["date"])
    df["date"] = df["datetime"].dt.normalize()
    agg = (df.dropna(subset=["date"])
           .groupby(["Id", "date"], as_index=False)
           .agg(TotalSleepRecords=("logId", "nunique"),
                TotalMinutesAsleep=("value", lambda s: int((pd.Series(s) > 0).sum())),
                TotalTimeInBed=("value", "size")))
    return agg.sort_values(["Id", "date"])


def _load_hr_daily(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["Id"] = df["Id"].astype(str)
    df["datetime"] = _parse_mdy_dt(df["Time"])
    df["date"] = df["datetime"].dt.normalize()
    agg = (df.dropna(subset=["date"])
           .groupby(["Id", "date"], as_index=False)
           .agg(hr_mean=("Value", "mean"), hr_std=("Value", "std")))
    return agg.sort_values(["Id", "date"])


def build_daily_dataset() -> tuple[pd.DataFrame, dict]:
    """Load REAL Fitbit data from both archive periods and merge."""
    print("[1/7] Loading real Fitbit data from archives...")

    # April-May period (original Kaggle dataset)
    apr_act = _load_activity(APR_DIR / "dailyActivity_merged.csv")
    apr_sleep = _load_sleep_day(APR_DIR / "sleepDay_merged.csv")
    apr_hr = _load_hr_daily(APR_DIR / "heartrate_seconds_merged.csv")

    # March period
    mar_act = _load_activity(MAR_DIR / "dailyActivity_merged.csv")
    mar_sleep_path = MAR_DIR / "sleepDay_merged.csv"
    if mar_sleep_path.exists() and mar_sleep_path.stat().st_size > 500:
        mar_sleep = _load_sleep_day(mar_sleep_path)
    else:
        mar_sleep = _load_sleep_from_minutes(MAR_DIR / "minuteSleep_merged.csv")
    mar_hr_path = MAR_DIR / "heartrate_seconds_merged.csv"
    if mar_hr_path.exists() and mar_hr_path.stat().st_size > 1000:
        mar_hr = _load_hr_daily(mar_hr_path)
    else:
        mar_hr = pd.DataFrame(columns=["Id", "date", "hr_mean", "hr_std"])

    april = (apr_act.merge(apr_sleep, on=["Id", "date"], how="left")
                    .merge(apr_hr, on=["Id", "date"], how="left")
                    .assign(source_period="apr_may_2016"))
    march = (mar_act.merge(mar_sleep, on=["Id", "date"], how="left")
                    .merge(mar_hr, on=["Id", "date"], how="left")
                    .assign(source_period="mar_apr_2016"))

    daily = (pd.concat([march, april], ignore_index=True)
             .sort_values(["Id", "date"])
             .reset_index(drop=True))

    # Observation flags (before imputation)
    daily["sleep_observed"] = daily["TotalMinutesAsleep"].notna().astype(int)
    daily["hr_observed"] = daily["hr_mean"].notna().astype(int)

    # Impute missing values (per-user median, then global median)
    impute_cols = ["TotalSleepRecords", "TotalMinutesAsleep", "TotalTimeInBed",
                   "hr_mean", "hr_std"]
    global_medians = daily[impute_cols].median(numeric_only=True)
    for col in impute_cols:
        daily[col] = daily.groupby("Id")[col].transform(lambda s: s.fillna(s.median()))
        daily[col] = daily[col].fillna(global_medians[col])

    # Fill remaining NaN in non-impute cols
    for col in ["FairlyActiveMinutes", "LightlyActiveMinutes"]:
        if col in daily.columns:
            daily[col] = daily[col].fillna(0)

    daily["user_id"] = daily["Id"]

    audit = {
        "dataset": "Real Fitbit Kaggle (March-April + April-May 2016)",
        "total_users": int(daily["user_id"].nunique()),
        "total_days": int(len(daily)),
        "date_min": str(daily["date"].min().date()),
        "date_max": str(daily["date"].max().date()),
        "sleep_observation_rate": round(float(daily["sleep_observed"].mean()), 4),
        "hr_observation_rate": round(float(daily["hr_observed"].mean()), 4),
        "missing_after_imputation": int(daily.isna().sum().sum()),
    }
    print(f"   Loaded {audit['total_days']} daily records from {audit['total_users']} users")
    print(f"   Sleep obs rate: {audit['sleep_observation_rate']}, HR obs rate: {audit['hr_observation_rate']}")
    return daily, audit


# ══════════════════════════════════════════════════════════════
# PHASE 2 — Feature Engineering (HIGH IMPACT)
# ══════════════════════════════════════════════════════════════

def _slope(values: np.ndarray) -> float:
    if len(values) <= 1:
        return 0.0
    x = np.arange(len(values))
    return float(np.polyfit(x, values, 1)[0])


def build_feature_row(window_df: pd.DataFrame) -> dict:
    """Build rich feature row from a 7-day window with derived features."""
    row = {}

    # Standard statistical features for each sensor
    for col in SENSOR_COLS:
        if col not in window_df.columns:
            continue
        vals = window_df[col].fillna(0).values.astype(float)
        row[f"{col}__mean"] = float(np.mean(vals))
        row[f"{col}__std"] = float(np.std(vals))
        row[f"{col}__min"] = float(np.min(vals))
        row[f"{col}__max"] = float(np.max(vals))
        row[f"{col}__slope"] = _slope(vals)
        row[f"{col}__range"] = float(np.ptp(vals))

    # ── Derived Features (HIGH IMPACT) ───────────────────────
    steps_mean = row.get("TotalSteps__mean", 0)
    cal_mean = row.get("Calories__mean", 0)
    sed_mean = row.get("SedentaryMinutes__mean", 1)
    active_mean = row.get("VeryActiveMinutes__mean", 0)
    fair_mean = row.get("FairlyActiveMinutes__mean", 0)
    light_mean = row.get("LightlyActiveMinutes__mean", 0)
    sleep_mean = row.get("TotalMinutesAsleep__mean", 0)
    bed_mean = row.get("TotalTimeInBed__mean", 0)
    hr_mean = row.get("hr_mean__mean", 0)

    # Activity ratio: how much of the day is active vs sedentary
    total_active = active_mean + fair_mean + light_mean
    row["activity_ratio"] = total_active / max(sed_mean, 1)

    # Calorie efficiency: calories burned per step
    row["calorie_efficiency"] = cal_mean / max(steps_mean, 1)

    # Intensity score: weighted activity intensity
    row["intensity_score"] = (active_mean * 3 + fair_mean * 2 + light_mean) / max(total_active + sed_mean, 1)

    # Sleep quality index: ratio of time asleep to time in bed
    row["sleep_quality_index"] = sleep_mean / max(bed_mean, 1)

    # Sleep efficiency (minutes asleep per hour in bed)
    row["sleep_efficiency"] = (sleep_mean / max(bed_mean, 1)) * 60

    # Activity-sleep balance
    row["activity_sleep_balance"] = total_active / max(sleep_mean, 1)

    # Heart rate reserve proxy (higher = more variable, potentially fitter)
    row["hr_variability"] = row.get("hr_std__mean", 0) + row.get("hr_mean__std", 0)

    # Stress indicator: rising HR + declining sleep
    row["stress_indicator"] = (row.get("hr_mean__slope", 0) -
                               row.get("TotalMinutesAsleep__slope", 0))

    # Activity decline: sedentary trend minus steps trend
    row["activity_decline"] = (row.get("SedentaryMinutes__slope", 0) -
                               row.get("TotalSteps__slope", 0))

    # Steps per calorie
    row["steps_per_calorie"] = steps_mean / max(cal_mean, 1)

    # Weekend flag from the window end date
    try:
        end_date = window_df["date"].iloc[-1]
        row["is_weekend"] = float(end_date.weekday() >= 5)
        row["day_of_week"] = float(end_date.weekday())
    except Exception:
        row["is_weekend"] = 0.0
        row["day_of_week"] = 0.0

    return row


def build_features(daily: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    """Build feature windows and return the feature columns used."""
    print("[2/7] Building 7-day sliding window features with derived features...")
    rows = []
    for user_id, group in daily.groupby("user_id", sort=True):
        group = group.sort_values("date").reset_index(drop=True)
        if len(group) < WINDOW_SIZE:
            continue
        for end_idx in range(WINDOW_SIZE - 1, len(group)):
            window = group.iloc[end_idx - WINDOW_SIZE + 1: end_idx + 1]
            row = build_feature_row(window)
            row["user_id"] = user_id
            row["window_end"] = window["date"].iloc[-1].strftime("%Y-%m-%d")
            row["sleep_observed_rate"] = float(window["sleep_observed"].mean())
            row["hr_observed_rate"] = float(window["hr_observed"].mean())
            rows.append(row)

    feature_df = pd.DataFrame(rows)

    # Determine numeric feature columns (exclude metadata)
    meta_cols = {"user_id", "window_end", "sleep_observed_rate", "hr_observed_rate"}
    feature_cols = [c for c in feature_df.columns if c not in meta_cols]
    feature_cols = [c for c in feature_cols if feature_df[c].dtype in [np.float64, np.int64, float, int]]

    # Fill remaining NaN
    feature_df[feature_cols] = feature_df[feature_cols].fillna(0)

    # Replace inf values
    feature_df[feature_cols] = feature_df[feature_cols].replace([np.inf, -np.inf], 0)

    print(f"   Generated {len(feature_df)} feature windows with {len(feature_cols)} features")
    return feature_df, feature_cols


# ══════════════════════════════════════════════════════════════
# PHASE 3 — Feature Selection (Correlation + Variance Filtering)
# ══════════════════════════════════════════════════════════════

def select_features(df: pd.DataFrame, feature_cols: list, corr_threshold=0.92) -> tuple[pd.DataFrame, list]:
    """Drop highly correlated and zero-variance features."""
    print("[3/7] Feature selection: correlation filter + variance filter...")

    # Drop zero-variance features
    variances = df[feature_cols].var()
    zero_var = variances[variances < 1e-10].index.tolist()
    kept = [c for c in feature_cols if c not in zero_var]
    if zero_var:
        print(f"   Dropped {len(zero_var)} zero-variance features: {zero_var[:5]}...")

    # Drop highly correlated features
    corr = df[kept].corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = [col for col in upper.columns if any(upper[col] > corr_threshold)]
    kept = [c for c in kept if c not in to_drop]
    if to_drop:
        print(f"   Dropped {len(to_drop)} correlated features (>{corr_threshold}): {to_drop[:5]}...")

    print(f"   Final feature set: {len(kept)} features")
    return df, kept


# ══════════════════════════════════════════════════════════════
# PHASE 4 — Train/Val/Test Split (user-level)
# ══════════════════════════════════════════════════════════════

def make_split(features: pd.DataFrame, kept_cols: list) -> SplitData:
    """User-level train/val/test split to prevent data leakage."""
    users = np.array(sorted(features["user_id"].unique()))
    train_users, temp = train_test_split(users, test_size=1.0 - TRAIN_RATIO, random_state=RANDOM_STATE)
    val_share = TEST_RATIO / (VAL_RATIO + TEST_RATIO)
    val_users, test_users = train_test_split(temp, test_size=val_share, random_state=RANDOM_STATE)

    train_mask = features["user_id"].isin(train_users).to_numpy()
    val_mask = features["user_id"].isin(val_users).to_numpy()
    test_mask = features["user_id"].isin(test_users).to_numpy()

    X = features[kept_cols].fillna(0).to_numpy(dtype=float)
    return SplitData(
        train_mask=train_mask, val_mask=val_mask, test_mask=test_mask,
        X_train=X[train_mask], X_val=X[val_mask], X_test=X[test_mask],
        meta_train=features.loc[train_mask].reset_index(drop=True),
        meta_val=features.loc[val_mask].reset_index(drop=True),
        meta_test=features.loc[test_mask].reset_index(drop=True),
    )


# ══════════════════════════════════════════════════════════════
# PHASE 5 — Clustering Optimization (PCA × K × Algorithm Grid)
# ══════════════════════════════════════════════════════════════

def score_partition(X: np.ndarray, labels: np.ndarray) -> dict | None:
    valid = labels != -1
    unique = np.unique(labels[valid])
    if valid.sum() < 10 or len(unique) < 2:
        return None
    Xv, lv = X[valid], labels[valid]
    return {
        "silhouette": float(silhouette_score(Xv, lv)),
        "davies_bouldin": float(davies_bouldin_score(Xv, lv)),
        "calinski_harabasz": float(calinski_harabasz_score(Xv, lv)),
        "noise_rate": float((labels == -1).mean()),
        "n_clusters": int(len(unique)),
    }


def evaluate_clustering(X_train_sc: np.ndarray, X_val_sc: np.ndarray):
    """Full grid search: PCA components × K × Algorithm."""
    print("[4/7] Clustering optimization: PCA × K × Algorithm grid search...")
    results = []
    best_score = -1
    best_pca = None
    best_model = None
    best_entry = None

    max_pca = min(8, X_train_sc.shape[1])

    for n_pca in range(2, max_pca + 1):
        pca = PCA(n_components=n_pca, random_state=RANDOM_STATE)
        X_tr_pca = pca.fit_transform(X_train_sc)
        X_va_pca = pca.transform(X_val_sc)
        ev = float(sum(pca.explained_variance_ratio_))

        # Outlier removal on PCA-projected space
        iso_clean = IsolationForest(contamination=0.05, random_state=RANDOM_STATE)
        clean_mask = iso_clean.fit_predict(X_tr_pca) == 1
        X_tr_clean = X_tr_pca[clean_mask]

        val_clean_mask = iso_clean.predict(X_va_pca) == 1
        X_va_clean = X_va_pca[val_clean_mask]

        if len(X_va_clean) < 20:
            X_va_clean = X_va_pca  # fallback

        for k in CLUSTER_K_RANGE:
            # KMeans
            km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=20, max_iter=500)
            km.fit(X_tr_clean)
            lab = km.predict(X_va_clean)
            sc = score_partition(X_va_clean, lab)
            if sc:
                entry = {"algo": f"KMeans(k={k},pca={n_pca})", "family": "kmeans",
                         "k": k, "pca": n_pca, "explained_var": ev, **sc}
                results.append(entry)
                if sc["silhouette"] > best_score:
                    best_score = sc["silhouette"]
                    best_pca = pca
                    best_model = km
                    best_entry = entry

            # GMM
            gmm = GaussianMixture(n_components=k, covariance_type="full",
                                  random_state=RANDOM_STATE, max_iter=300, reg_covar=1e-6)
            gmm.fit(X_tr_clean)
            lab = gmm.predict(X_va_clean)
            sc = score_partition(X_va_clean, lab)
            if sc:
                entry = {"algo": f"GMM(k={k},pca={n_pca})", "family": "gmm",
                         "k": k, "pca": n_pca, "explained_var": ev, **sc}
                results.append(entry)
                if sc["silhouette"] > best_score:
                    best_score = sc["silhouette"]
                    best_pca = pca
                    best_model = gmm
                    best_entry = entry

            # Agglomerative
            if k <= 8:
                agg = AgglomerativeClustering(n_clusters=k)
                lab = agg.fit_predict(X_va_clean)
                sc = score_partition(X_va_clean, lab)
                if sc:
                    entry = {"algo": f"Agglom(k={k},pca={n_pca})", "family": "agglom",
                             "k": k, "pca": n_pca, "explained_var": ev, **sc}
                    results.append(entry)
                    if sc["silhouette"] > best_score:
                        best_score = sc["silhouette"]
                        best_pca = pca
                        best_model = None  # agglom not serializable for predict
                        best_entry = entry

    eval_df = pd.DataFrame(results).sort_values("silhouette", ascending=False)

    # If best is agglomerative, fall back to best KMeans/GMM for production
    if best_entry and best_entry["family"] == "agglom":
        prod_df = eval_df[eval_df["family"].isin(["kmeans", "gmm"])]
        if not prod_df.empty:
            best_entry = prod_df.iloc[0].to_dict()
            # Re-fit with best entry
            n_pca = int(best_entry["pca"])
            best_pca = PCA(n_components=n_pca, random_state=RANDOM_STATE)
            X_tr_pca = best_pca.fit_transform(X_train_sc)
            iso_clean = IsolationForest(contamination=0.05, random_state=RANDOM_STATE)
            clean_mask = iso_clean.fit_predict(X_tr_pca) == 1
            X_tr_clean = X_tr_pca[clean_mask]
            k = int(best_entry["k"])
            if best_entry["family"] == "gmm":
                best_model = GaussianMixture(
                    n_components=k,
                    covariance_type="full",
                    random_state=RANDOM_STATE,
                    reg_covar=1e-6,
                )
            else:
                best_model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=20)
            best_model.fit(X_tr_clean)
            best_score = best_entry["silhouette"]

    print(f"   Tested {len(results)} configurations")
    print(f"   BEST: {best_entry['algo']} -> Silhouette={best_score:.4f}")
    return eval_df, best_entry, best_pca, best_model


# ══════════════════════════════════════════════════════════════
# PHASE 6 — Autoencoder for Anomaly Detection
# ══════════════════════════════════════════════════════════════

def build_autoencoder(input_dim: int):
    latent = max(6, input_dim // 5)
    model = keras.Sequential([
        keras.layers.Input(shape=(input_dim,)),
        keras.layers.Dense(128, activation="relu"),
        keras.layers.BatchNormalization(),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dense(latent, activation="relu", name="bottleneck"),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.BatchNormalization(),
        keras.layers.Dense(128, activation="relu"),
        keras.layers.Dense(input_dim, activation="linear"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001), loss="mse")
    return model


def train_anomaly_detector(X_train_sc, X_val_sc, scaler):
    """Train IsolationForest + Autoencoder for anomaly detection."""
    print("[5/7] Training anomaly detection models...")
    iso = IsolationForest(contamination=CONTAMINATION, n_estimators=300, random_state=RANDOM_STATE)
    iso.fit(X_train_sc)
    clean_mask = iso.predict(X_train_sc) == 1
    X_train_clean = X_train_sc[clean_mask]

    ae = None
    ae_threshold = 1.0
    if HAS_TF:
        ae = build_autoencoder(X_train_sc.shape[1])
        ae.fit(X_train_clean, X_train_clean,
               validation_data=(X_val_sc, X_val_sc),
               epochs=80, batch_size=32, verbose=0,
               callbacks=[keras.callbacks.EarlyStopping(
                   monitor="val_loss", patience=12, restore_best_weights=True, verbose=0)])
        val_recon = ae.predict(X_val_sc, verbose=0)
        val_err = np.mean((X_val_sc - val_recon) ** 2, axis=1)
        ae_threshold = float(np.percentile(val_err, AE_THRESHOLD_PERCENTILE))
        print(f"   AE threshold (P{AE_THRESHOLD_PERCENTILE}): {ae_threshold:.4f}")
    else:
        print("   TensorFlow not available, skipping Autoencoder")

    return iso, ae, ae_threshold


# ══════════════════════════════════════════════════════════════
# PHASE 7 — Save All Production Artifacts
# ══════════════════════════════════════════════════════════════

def save_outputs(daily, features, kept_cols, split, scaler, pca, best_entry,
                 cluster_model, eval_df, iso, ae, ae_threshold):
    """Save all production artifacts for backend consumption."""
    print("[6/7] Saving production artifacts...")
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Transform all data
    X_all = features[kept_cols].fillna(0).to_numpy(dtype=float)
    X_all_sc = scaler.transform(X_all)
    X_all_pca = pca.transform(X_all_sc)

    # Outlier removal for final clustering assignment
    iso_clean = IsolationForest(contamination=0.05, random_state=RANDOM_STATE)
    iso_clean.fit(X_all_pca)

    # Assign cluster labels
    cluster_labels = cluster_model.predict(X_all_pca)

    # Anomaly scoring
    if_scores = -iso.score_samples(X_all_sc)
    if_norm = (if_scores - if_scores.min()) / max(if_scores.max() - if_scores.min(), 1e-8)

    if ae is not None:
        ae_recon = ae.predict(X_all_sc, verbose=0)
        ae_err = np.mean((X_all_sc - ae_recon) ** 2, axis=1)
        ae_norm = np.clip(ae_err / max(ae_threshold, 1e-8), 0, 1)
        anomaly_flag = (iso.predict(X_all_sc) == -1) & (ae_err > ae_threshold)
    else:
        ae_norm = np.zeros(len(X_all_sc))
        anomaly_flag = iso.predict(X_all_sc) == -1

    # Save features
    features_labeled = features.copy()
    features_labeled["cluster_label"] = cluster_labels
    features_labeled["kmeans_label"] = cluster_labels
    features_labeled.to_csv(PROCESSED_DIR / "features_labeled.csv", index=False)

    features_anom = features_labeled.copy()
    features_anom["if_score"] = if_norm
    features_anom["ae_score"] = ae_norm
    features_anom["anomaly_score"] = (if_norm + ae_norm) / 2.0
    features_anom["is_anomaly"] = anomaly_flag.astype(bool)
    features_anom.to_csv(PROCESSED_DIR / "features_anomalies.csv", index=False)

    daily.to_csv(PROCESSED_DIR / "daily_clean.csv", index=False)
    features[["user_id", "window_end"] + kept_cols].to_csv(PROCESSED_DIR / "features.csv", index=False)
    np.save(PROCESSED_DIR / "X_scaled.npy", X_all_sc)
    np.save(PROCESSED_DIR / "X_pca.npy", X_all_pca)

    # Cluster profiles
    profile_cols = [c for c in ["TotalSteps__mean", "Calories__mean", "VeryActiveMinutes__mean",
                                "SedentaryMinutes__mean", "TotalMinutesAsleep__mean",
                                "hr_mean__mean", "activity_ratio", "intensity_score",
                                "sleep_quality_index", "calorie_efficiency"]
                    if c in features_labeled.columns]
    if profile_cols:
        profiles = (features_labeled.groupby("cluster_label", as_index=False)[profile_cols]
                    .mean().rename(columns={"cluster_label": "cluster_id"}))
    else:
        profiles = pd.DataFrame({"cluster_id": np.unique(cluster_labels)})
    profiles.to_csv(PROCESSED_DIR / "cluster_profiles.csv", index=False)
    eval_df.to_csv(PROCESSED_DIR / "cluster_eval.csv", index=False)

    # Save sklearn models
    joblib.dump(scaler, MODEL_DIR / "scaler.pkl")
    joblib.dump(scaler, MODEL_DIR / "scaler_production.pkl")
    joblib.dump(pca, MODEL_DIR / "pca.pkl")
    joblib.dump(pca, MODEL_DIR / "pca_production.pkl")
    joblib.dump(cluster_model, MODEL_DIR / "clustering_model.pkl")
    if best_entry["family"] == "gmm":
        joblib.dump(cluster_model, MODEL_DIR / "gmm.pkl")
    if best_entry["family"] == "kmeans":
        joblib.dump(cluster_model, MODEL_DIR / "kmeans.pkl")
    joblib.dump(iso, MODEL_DIR / "anomaly_model.pkl")
    joblib.dump(iso, MODEL_DIR / "isolation_forest_fixed.pkl")

    if ae is not None:
        ae.save(str(MODEL_DIR / "autoencoder_fixed.h5"), include_optimizer=False)

    # Save feature columns list
    with open(MODEL_DIR / "feature_cols.json", "w") as f:
        json.dump(kept_cols, f, indent=2)

    # Save config
    config = {
        "random_state": RANDOM_STATE,
        "window_size": WINDOW_SIZE,
        "input_dim": len(kept_cols),
        "best_k": int(best_entry["k"]),
        "pca_components": int(best_entry["pca"]),
        "silhouette": float(best_entry["silhouette"]),
        "davies_bouldin": float(best_entry["davies_bouldin"]),
        "calinski_harabasz": float(best_entry["calinski_harabasz"]),
        "cluster_algorithm": best_entry["algo"],
        "cluster_model_family": best_entry["family"],
        "explained_variance": float(best_entry["explained_var"]),
        "if_contamination": CONTAMINATION,
        "ae_threshold": float(ae_threshold),
        "ae_threshold_percentile": AE_THRESHOLD_PERCENTILE,
        "anomaly_strategy": "if_autoencoder_agreement",
    }
    for name in ["config.json", "config_fixed.json"]:
        with open(MODEL_DIR / name, "w") as f:
            json.dump(config, f, indent=2)

    # Model summary
    summary = {
        "dataset": {
            "daily_rows": int(len(daily)),
            "feature_windows": int(len(features)),
            "users": int(daily["user_id"].nunique()),
            "features_used": len(kept_cols),
        },
        "split": {
            "train": int(split.X_train.shape[0]),
            "val": int(split.X_val.shape[0]),
            "test": int(split.X_test.shape[0]),
        },
        "best_model": best_entry,
        "n_anomalies": int(anomaly_flag.sum()),
        "anomaly_rate": float(np.mean(anomaly_flag)),
    }
    with open(MODEL_DIR / "model_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"   Saved {len(kept_cols)} features, K={best_entry['k']}, PCA={best_entry['pca']}")


# ══════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════

def main():
    np.random.seed(RANDOM_STATE)
    if HAS_TF:
        tf.random.set_seed(RANDOM_STATE)

    # Phase 1: Load real data
    daily, audit = build_daily_dataset()

    # Phase 2: Feature engineering
    features, all_feature_cols = build_features(daily)

    # Phase 3: Feature selection
    features, kept_cols = select_features(features, all_feature_cols)

    # Phase 4: Split
    split = make_split(features, kept_cols)
    print(f"   Split: train={split.X_train.shape[0]}, val={split.X_val.shape[0]}, test={split.X_test.shape[0]}")

    # Scale
    scaler = StandardScaler()
    scaler.fit(split.X_train)
    X_train_sc = scaler.transform(split.X_train)
    X_val_sc = scaler.transform(split.X_val)

    # Phase 5: Clustering optimization
    eval_df, best_entry, pca, cluster_model = evaluate_clustering(X_train_sc, X_val_sc)

    # Phase 6: Anomaly detection
    iso, ae, ae_threshold = train_anomaly_detector(X_train_sc, X_val_sc, scaler)

    # Phase 7: Save everything
    save_outputs(daily, features, kept_cols, split, scaler, pca,
                 best_entry, cluster_model, eval_df, iso, ae, ae_threshold)

    # Final report
    report = {
        "data_audit": audit,
        "feature_windows": int(len(features)),
        "features_used": len(kept_cols),
        "feature_names": kept_cols,
        "split": {
            "train": int(split.X_train.shape[0]),
            "val": int(split.X_val.shape[0]),
            "test": int(split.X_test.shape[0]),
        },
        "best_cluster": best_entry,
    }
    with open(MODEL_DIR / "training_report.json", "w") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 60)
    print("FINAL RESULTS")
    print("=" * 60)
    print(f"  Dataset: {audit['total_days']} daily records, {audit['total_users']} users")
    print(f"  Feature windows: {len(features)}")
    print(f"  Features used: {len(kept_cols)}")
    print(f"  Best model: {best_entry['algo']}")
    print(f"  Silhouette: {best_entry['silhouette']:.4f}")
    print(f"  Davies-Bouldin: {best_entry['davies_bouldin']:.4f}")
    print(f"  Calinski-Harabasz: {best_entry['calinski_harabasz']:.1f}")
    print(f"  PCA components: {best_entry['pca']}")
    print(f"  Explained variance: {best_entry['explained_var']:.4f}")
    print("=" * 60)

    return report


if __name__ == "__main__":
    main()
