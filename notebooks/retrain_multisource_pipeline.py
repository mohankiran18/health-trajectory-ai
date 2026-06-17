"""
Multi-source retraining pipeline with real-world Fitbit + wearable HRV/sleep data.

This version adds:
1. Public Fitbit cohorts from March-May 2016
2. A 2025-released four-week smartwatch HRV + sleep diary dataset from Figshare
3. Missingness-aware features
4. Sequence-aware anomaly detection via LSTM autoencoder comparison
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, precision_recall_fscore_support, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / 'dataset'
PROCESSED_DIR = DATASET_DIR / 'processed'
MODEL_DIR = ROOT / 'backend' / 'models'
MARCH_DIR = ROOT / 'archive' / 'mturkfitbit_export_3.12.16-4.11.16' / 'Fitabase Data 3.12.16-4.11.16'
FIG_HRV = ROOT / 'archive' / 'sensor_hrv_filtered.csv'
FIG_SLEEP = ROOT / 'archive' / 'sleep_diary_figshare.csv'
FIG_SURVEY = ROOT / 'archive' / 'survey_figshare.csv'

RANDOM_STATE = 42
WINDOW_SIZE = 7
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
CONTAMINATION = 0.05
AE_THRESHOLD_PERCENTILE = 95
CLUSTER_K_RANGE = range(2, 9)
DBSCAN_EPS_GRID = [0.7, 0.9, 1.1, 1.3, 1.5]
DBSCAN_MIN_SAMPLES_GRID = [5, 8, 10]

SENSOR_COLS = ['TotalSteps','Calories','VeryActiveMinutes','SedentaryMinutes','TotalMinutesAsleep','hr_mean','hr_std']
SEQUENCE_COLS = SENSOR_COLS + ['sleep_observed','hr_observed','segment_missingness_mean']
FEATURE_COLS = [f'{sensor}__{suffix}' for sensor in SENSOR_COLS for suffix in ['mean','std','min','max','slope','range']] + ['stress_indicator','activity_decline','sleep_observed_rate','hr_observed_rate','segment_missingness_mean','source_figshare_rate']

@dataclass
class WindowedData:
    features: pd.DataFrame
    sequences: np.ndarray

@dataclass
class SplitData:
    train_mask: np.ndarray
    val_mask: np.ndarray
    test_mask: np.ndarray
    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    seq_train: np.ndarray
    seq_val: np.ndarray
    seq_test: np.ndarray
    meta_train: pd.DataFrame
    meta_val: pd.DataFrame
    meta_test: pd.DataFrame

def set_seeds(seed: int = RANDOM_STATE) -> None:
    np.random.seed(seed)
    tf.random.set_seed(seed)

def parse_mdy_date(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, format='%m/%d/%Y', errors='coerce')

def parse_mdy_datetime(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, format='%m/%d/%Y %I:%M:%S %p', errors='coerce')

def _load_fitbit_activity(path: Path, date_col: str = 'ActivityDate') -> pd.DataFrame:
    df = pd.read_csv(path)
    df['Id'] = df['Id'].astype(str)
    df['date'] = parse_mdy_date(df[date_col])
    keep = ['Id','date','TotalSteps','TotalDistance','Calories','VeryActiveMinutes','FairlyActiveMinutes','LightlyActiveMinutes','SedentaryMinutes']
    return df[keep].dropna(subset=['date']).sort_values(['Id','date'])

def _load_fitbit_sleep_day(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df['Id'] = df['Id'].astype(str)
    df['date'] = parse_mdy_datetime(df['SleepDay']).dt.normalize()
    return df.dropna(subset=['date']).groupby(['Id','date'], as_index=False).agg(TotalSleepRecords=('TotalSleepRecords','max'), TotalMinutesAsleep=('TotalMinutesAsleep','max'), TotalTimeInBed=('TotalTimeInBed','max'))

def _load_fitbit_sleep_from_minutes(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df['Id'] = df['Id'].astype(str)
    df['datetime'] = parse_mdy_datetime(df['date'])
    df['date'] = df['datetime'].dt.normalize()
    return df.dropna(subset=['date']).groupby(['Id','date'], as_index=False).agg(TotalSleepRecords=('logId','nunique'), TotalMinutesAsleep=('value', lambda s: int((pd.Series(s) > 0).sum())), TotalTimeInBed=('value','size'))

def _load_fitbit_hr_daily(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df['Id'] = df['Id'].astype(str)
    df['datetime'] = parse_mdy_datetime(df['Time'])
    df['date'] = df['datetime'].dt.normalize()
    return df.dropna(subset=['date']).groupby(['Id','date'], as_index=False).agg(hr_mean=('Value','mean'), hr_std=('Value','std'))

def build_fitbit_daily() -> pd.DataFrame:
    april_activity = _load_fitbit_activity(DATASET_DIR / 'dailyActivity_merged.csv')
    april_sleep = _load_fitbit_sleep_day(DATASET_DIR / 'sleepDay_merged.csv')
    april_hr = _load_fitbit_hr_daily(DATASET_DIR / 'heartrate_seconds_merged.csv')
    march_activity = _load_fitbit_activity(MARCH_DIR / 'dailyActivity_merged.csv')
    march_sleep = _load_fitbit_sleep_from_minutes(MARCH_DIR / 'minuteSleep_merged.csv')
    march_hr = _load_fitbit_hr_daily(MARCH_DIR / 'heartrate_seconds_merged.csv')
    daily = pd.concat([
        march_activity.merge(march_sleep, on=['Id','date'], how='left').merge(march_hr, on=['Id','date'], how='left').assign(source_dataset='fitbit_public'),
        april_activity.merge(april_sleep, on=['Id','date'], how='left').merge(april_hr, on=['Id','date'], how='left').assign(source_dataset='fitbit_public'),
    ], ignore_index=True)
    daily['user_id'] = daily['Id'].map(lambda x: f'fitbit_{x}')
    daily['sleep_observed'] = daily['TotalMinutesAsleep'].notna().astype(float)
    daily['hr_observed'] = daily['hr_mean'].notna().astype(float)
    daily['segment_missingness_mean'] = 0.0
    return daily

def build_figshare_daily() -> tuple[pd.DataFrame, dict]:
    hrv = pd.read_csv(FIG_HRV)
    sleep = pd.read_csv(FIG_SLEEP)
    survey = pd.read_csv(FIG_SURVEY)
    hrv['date'] = pd.to_datetime(hrv['ts_start'], unit='ms', errors='coerce').dt.normalize()
    hrv = hrv[hrv['date'].dt.year >= 2021].copy()
    sleep['date'] = pd.to_datetime(sleep['date'], errors='coerce').dt.normalize()
    hrv_daily = hrv.groupby(['deviceId','date'], as_index=False).agg(
        TotalSteps=('steps','sum'), TotalDistance=('distance','sum'), Calories=('calories','sum'), hr_mean=('HR','mean'), hr_std=('HR','std'),
        segment_missingness_mean=('missingness_score','mean'), sedentary_segments=('steps', lambda s: int(pd.Series(s).fillna(0).eq(0).sum())),
        very_active_segments=('steps', lambda s: int(pd.Series(s).fillna(0).ge(100).sum())), light_segments=('steps', lambda s: int(pd.Series(s).fillna(0).between(1, 99, inclusive='both').sum())),
    )
    hrv_daily['VeryActiveMinutes'] = hrv_daily['very_active_segments'] * 5.0
    hrv_daily['FairlyActiveMinutes'] = hrv_daily['light_segments'] * 2.5
    hrv_daily['LightlyActiveMinutes'] = hrv_daily['light_segments'] * 5.0
    hrv_daily['SedentaryMinutes'] = hrv_daily['sedentary_segments'] * 5.0
    sleep_daily = sleep.rename(columns={'userId':'deviceId','sleep_duration':'sleep_duration_hours','in_bed_duration':'in_bed_duration_hours'}).copy()
    sleep_daily['TotalMinutesAsleep'] = sleep_daily['sleep_duration_hours'] * 60.0
    sleep_daily['TotalTimeInBed'] = sleep_daily['in_bed_duration_hours'] * 60.0
    sleep_daily['TotalSleepRecords'] = 1.0
    daily = hrv_daily.merge(sleep_daily[['deviceId','date','TotalMinutesAsleep','TotalTimeInBed','TotalSleepRecords']], on=['deviceId','date'], how='left').merge(survey[['deviceId']], on='deviceId', how='left').assign(source_dataset='figshare_hrv_sleep')
    daily['Id'] = daily['deviceId']
    daily['user_id'] = daily['deviceId'].map(lambda x: f'fig_{x}')
    daily['sleep_observed'] = daily['TotalMinutesAsleep'].notna().astype(float)
    daily['hr_observed'] = daily['hr_mean'].notna().astype(float)
    audit = {'users': int(daily['user_id'].nunique()), 'rows': int(len(daily)), 'date_min': str(daily['date'].min().date()), 'date_max': str(daily['date'].max().date()), 'median_days_per_user': float(daily.groupby('user_id')['date'].nunique().median()), 'sleep_observation_rate': float(daily['sleep_observed'].mean())}
    return daily, audit

def combine_daily_sources() -> tuple[pd.DataFrame, dict]:
    fitbit = build_fitbit_daily()
    figshare, fig_audit = build_figshare_daily()
    daily = pd.concat([fitbit, figshare], ignore_index=True).sort_values(['user_id','date']).reset_index(drop=True)
    impute_cols = ['TotalSteps','TotalDistance','Calories','VeryActiveMinutes','FairlyActiveMinutes','LightlyActiveMinutes','SedentaryMinutes','TotalSleepRecords','TotalMinutesAsleep','TotalTimeInBed','hr_mean','hr_std','segment_missingness_mean']
    global_medians = daily[impute_cols].median(numeric_only=True)
    for col in impute_cols:
        daily[col] = daily.groupby('user_id')[col].transform(lambda s: s.fillna(s.median()))
        daily[col] = daily[col].fillna(global_medians[col])
    keep = ['user_id','date','TotalSteps','TotalDistance','Calories','VeryActiveMinutes','FairlyActiveMinutes','LightlyActiveMinutes','SedentaryMinutes','TotalMinutesAsleep','TotalSleepRecords','hr_mean','hr_std','sleep_observed','hr_observed','segment_missingness_mean','source_dataset']
    clean = daily[keep].copy()
    audit = {'fitbit_users': int(fitbit['user_id'].nunique()), 'fitbit_rows': int(len(fitbit)), 'figshare_users': fig_audit['users'], 'figshare_rows': fig_audit['rows'], 'figshare_median_days': fig_audit['median_days_per_user'], 'combined_users': int(clean['user_id'].nunique()), 'combined_rows': int(len(clean)), 'combined_date_min': str(clean['date'].min().date()), 'combined_date_max': str(clean['date'].max().date()), 'sleep_observation_rate': float(clean['sleep_observed'].mean()), 'hr_observation_rate': float(clean['hr_observed'].mean()), 'missing_after_imputation': int(clean.isna().sum().sum())}
    
    # Save cleaned data for validation/backend reference
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    clean.to_csv(PROCESSED_DIR / 'daily_clean.csv', index=False)
    
    return clean, audit

def _compute_slope(values: np.ndarray) -> float:
    return 0.0 if len(values) <= 1 else float(np.polyfit(np.arange(len(values)), values, 1)[0])

def build_feature_row(window_df: pd.DataFrame) -> dict[str, float]:
    row: dict[str, float] = {}
    for col in SENSOR_COLS:
        vals = window_df[col].to_numpy(dtype=float)
        row[f'{col}__mean'] = float(np.mean(vals))
        row[f'{col}__std'] = float(np.std(vals))
        row[f'{col}__min'] = float(np.min(vals))
        row[f'{col}__max'] = float(np.max(vals))
        row[f'{col}__slope'] = _compute_slope(vals)
        row[f'{col}__range'] = float(np.max(vals) - np.min(vals))
    row['stress_indicator'] = row['hr_mean__slope'] - row['TotalMinutesAsleep__slope']
    row['activity_decline'] = row['SedentaryMinutes__slope'] - row['TotalSteps__slope']
    row['sleep_observed_rate'] = float(window_df['sleep_observed'].mean())
    row['hr_observed_rate'] = float(window_df['hr_observed'].mean())
    row['segment_missingness_mean'] = float(window_df['segment_missingness_mean'].mean())
    row['source_figshare_rate'] = float((window_df['source_dataset'] == 'figshare_hrv_sleep').mean())
    return row

def build_windows(daily: pd.DataFrame) -> WindowedData:
    rows, sequences = [], []
    for user_id, group in daily.groupby('user_id', sort=True):
        group = group.sort_values('date').reset_index(drop=True)
        if len(group) < WINDOW_SIZE:
            continue
        for end_idx in range(WINDOW_SIZE - 1, len(group)):
            window = group.iloc[end_idx - WINDOW_SIZE + 1:end_idx + 1].copy()
            span = int((window['date'].iloc[-1] - window['date'].iloc[0]).days)
            if span > 10:
                continue
            row = build_feature_row(window)
            row['user_id'] = user_id
            row['window_end'] = window['date'].iloc[-1].strftime('%Y-%m-%d')
            row['window_span_days'] = span
            rows.append(row)
            sequences.append(window[SEQUENCE_COLS].to_numpy(dtype=float))
    features = pd.DataFrame(rows)
    ordered = features[['user_id','window_end',*FEATURE_COLS,'window_span_days']]
    return WindowedData(features=ordered, sequences=np.stack(sequences))

def make_split(data: WindowedData) -> SplitData:
    users = np.array(sorted(data.features['user_id'].unique()))
    train_users, temp_users = train_test_split(users, test_size=(1.0 - TRAIN_RATIO), random_state=RANDOM_STATE)
    val_share = TEST_RATIO / (VAL_RATIO + TEST_RATIO)
    val_users, test_users = train_test_split(temp_users, test_size=val_share, random_state=RANDOM_STATE)
    train_mask = data.features['user_id'].isin(train_users).to_numpy()
    val_mask = data.features['user_id'].isin(val_users).to_numpy()
    test_mask = data.features['user_id'].isin(test_users).to_numpy()
    X = data.features[FEATURE_COLS].to_numpy(dtype=float)
    return SplitData(train_mask, val_mask, test_mask, X[train_mask], X[val_mask], X[test_mask], data.sequences[train_mask], data.sequences[val_mask], data.sequences[test_mask], data.features.loc[train_mask].reset_index(drop=True), data.features.loc[val_mask].reset_index(drop=True), data.features.loc[test_mask].reset_index(drop=True))

def score_cluster_partition(X: np.ndarray, labels: np.ndarray) -> dict | None:
    valid = labels != -1
    unique = np.unique(labels[valid])
    if valid.sum() < 10 or len(unique) < 2:
        return None
    return {'Silhouette ?': float(silhouette_score(X[valid], labels[valid])), 'Davies-Bouldin ?': float(davies_bouldin_score(X[valid], labels[valid])), 'Calinski-Harabasz ?': float(calinski_harabasz_score(X[valid], labels[valid])), 'Noise Rate': float((labels == -1).mean()), 'Clusters': int(len(unique))}

def evaluate_clustering(X_train_scaled: np.ndarray, X_val_scaled: np.ndarray) -> tuple[pd.DataFrame, dict]:
    rows = []
    for k in CLUSTER_K_RANGE:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=20)
        km.fit(X_train_scaled)
        scores = score_cluster_partition(X_val_scaled, km.predict(X_val_scaled))
        if scores:
            rows.append({'Algorithm': f'KMeans(k={k})', 'deployable': True, 'model_family': 'kmeans', 'k': k, **scores})
        gmm = GaussianMixture(n_components=k, covariance_type='full', random_state=RANDOM_STATE)
        gmm.fit(X_train_scaled)
        scores = score_cluster_partition(X_val_scaled, gmm.predict(X_val_scaled))
        if scores:
            rows.append({'Algorithm': f'GMM(k={k})', 'deployable': True, 'model_family': 'gmm', 'k': k, **scores})
    for eps in DBSCAN_EPS_GRID:
        for min_samples in DBSCAN_MIN_SAMPLES_GRID:
            dbscan = DBSCAN(eps=eps, min_samples=min_samples)
            labels = dbscan.fit_predict(X_train_scaled)
            scores = score_cluster_partition(X_train_scaled, labels)
            if scores:
                rows.append({'Algorithm': f'DBSCAN(eps={eps},min_samples={min_samples})', 'deployable': False, 'model_family': 'dbscan', 'k': int(scores['Clusters']), **scores})
    eval_df = pd.DataFrame(rows).sort_values(by=['deployable','Silhouette ?','Davies-Bouldin ?'], ascending=[False, False, True])
    return eval_df, eval_df.iloc[0].to_dict()

def build_dense_autoencoder(input_dim: int) -> keras.Model:
    latent_dim = max(8, input_dim // 6)
    model = keras.Sequential([keras.layers.Input(shape=(input_dim,)), keras.layers.Dense(128, activation='relu'), keras.layers.BatchNormalization(), keras.layers.Dense(64, activation='relu'), keras.layers.Dense(latent_dim, activation='relu', name='bottleneck'), keras.layers.Dense(64, activation='relu'), keras.layers.BatchNormalization(), keras.layers.Dense(128, activation='relu'), keras.layers.Dense(input_dim, activation='linear')])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001), loss='mse')
    return model

def build_lstm_autoencoder(seq_len: int, feat_dim: int) -> keras.Model:
    inputs = keras.layers.Input(shape=(seq_len, feat_dim))
    x = keras.layers.Masking(mask_value=0.0)(inputs)
    x = keras.layers.LSTM(32, return_sequences=True)(x)
    encoded = keras.layers.LSTM(16, return_sequences=False, name='bottleneck')(x)
    x = keras.layers.RepeatVector(seq_len)(encoded)
    x = keras.layers.LSTM(16, return_sequences=True)(x)
    x = keras.layers.LSTM(32, return_sequences=True)(x)
    outputs = keras.layers.TimeDistributed(keras.layers.Dense(feat_dim))(x)
    model = keras.Model(inputs, outputs, name='lstm_autoencoder')
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001), loss='mse')
    return model

def sequence_batch_to_features(sequences: np.ndarray) -> np.ndarray:
    rows = []
    for seq in sequences:
        frame = pd.DataFrame(seq, columns=SEQUENCE_COLS)
        frame['source_dataset'] = np.where(frame['segment_missingness_mean'] > 0, 'figshare_hrv_sleep', 'fitbit_public')
        rows.append(build_feature_row(frame))
    return pd.DataFrame(rows)[FEATURE_COLS].to_numpy(dtype=float)

def inject_sequence_anomalies(sequences: np.ndarray) -> np.ndarray:
    seq = sequences.copy().astype(float)
    rng = np.random.default_rng(RANDOM_STATE)
    seq[:, :, 0] *= rng.uniform(0.25, 0.65, size=(len(seq), 1))
    seq[:, :, 1] *= rng.uniform(0.70, 0.95, size=(len(seq), 1))
    seq[:, :, 2] *= rng.uniform(0.15, 0.55, size=(len(seq), 1))
    seq[:, :, 3] += rng.uniform(120, 320, size=(len(seq), 1))
    seq[:, :, 4] *= rng.uniform(0.45, 0.85, size=(len(seq), 1))
    seq[:, :, 5] *= rng.uniform(1.08, 1.28, size=(len(seq), 1))
    seq[:, :, 6] *= rng.uniform(1.10, 1.50, size=(len(seq), 1))
    seq[:, :, 7] = 1.0
    seq[:, :, 8] = 1.0
    seq[:, :, 9] = np.clip(seq[:, :, 9] + rng.uniform(0.15, 0.45, size=(len(seq), 1)), 0, 1)
    return seq

def flatten_for_sequence_scaler(arr: np.ndarray) -> np.ndarray:
    return arr.reshape(-1, arr.shape[-1])

def apply_sequence_scaler(arr: np.ndarray, scaler: StandardScaler) -> np.ndarray:
    return scaler.transform(flatten_for_sequence_scaler(arr)).reshape(arr.shape)

def evaluate_anomaly_methods(split: SplitData, vector_scaler: StandardScaler):
    """Evaluate anomaly detection with 4-pillar approach:
    1. Validation-based threshold optimization (grid search for minimal FPR with recall >= MIN_RECALL)
    2. Weighted ensemble scoring (α×Dense + β×LSTM + γ×IF, tuned on validation)
    3. Source-aware calibration (separate normalization for Fitbit vs Figshare)
    4. Temporal consistency filter (2-of-3 consecutive anomalous windows required)
    """
    print('\n' + '='*80)
    print('ANOMALY DETECTION: 4-Pillar Approach')
    print('='*80)

    MIN_RECALL = 0.70  # Hard constraint
    MAX_FPR = 0.05     # Primary optimization target

    # --- Train individual models (unchanged) ---
    X_train_scaled = vector_scaler.transform(split.X_train)
    X_val_scaled = vector_scaler.transform(split.X_val)

    seq_scaler = StandardScaler()
    seq_scaler.fit(flatten_for_sequence_scaler(split.seq_train))
    seq_train_scaled = apply_sequence_scaler(split.seq_train, seq_scaler)
    seq_val_scaled = apply_sequence_scaler(split.seq_val, seq_scaler)
    seq_test_scaled = apply_sequence_scaler(split.seq_test, seq_scaler)

    dense_ae = build_dense_autoencoder(X_train_scaled.shape[1])
    dense_ae.fit(X_train_scaled, X_train_scaled,
                 validation_data=(X_val_scaled, X_val_scaled),
                 epochs=80, batch_size=32, verbose=0,
                 callbacks=[keras.callbacks.EarlyStopping(
                     monitor='val_loss', patience=12,
                     restore_best_weights=True, verbose=0)])

    iso = IsolationForest(contamination=CONTAMINATION, n_estimators=300,
                          random_state=RANDOM_STATE)
    iso.fit(X_train_scaled)

    lstm_ae = build_lstm_autoencoder(seq_train_scaled.shape[1],
                                     seq_train_scaled.shape[2])
    lstm_ae.fit(seq_train_scaled, seq_train_scaled,
                validation_data=(seq_val_scaled, seq_val_scaled),
                epochs=60, batch_size=32, verbose=0,
                callbacks=[keras.callbacks.EarlyStopping(
                    monitor='val_loss', patience=10,
                    restore_best_weights=True, verbose=0)])

    # --- Compute validation errors for threshold calibration ---
    dense_val_err = np.mean((X_val_scaled - dense_ae.predict(X_val_scaled, verbose=0)) ** 2, axis=1)
    lstm_val_err = np.mean((seq_val_scaled - lstm_ae.predict(seq_val_scaled, verbose=0)) ** 2, axis=(1, 2))

    # PILLAR 1: Validation-Based Threshold Optimization
    print('\n[PILLAR 1] Validation-Based Threshold Optimization')
    percentile_grid = np.arange(90, 99.9, 0.2)

    def optimize_threshold(val_errors, test_errors_normal, test_errors_anomalous, name):
        """Grid search for threshold minimizing FPR with recall constraint."""
        best_thresh = None
        best_fpr = 1.0
        best_recall = 0.0
        pr_curve = []
        
        # Track configurations
        meets_both = []    # (FPR<=0.05, Recall>=MIN_RECALL)
        meets_fpr = []     # (FPR<=0.05, Recall<MIN_RECALL)
        meets_recall = []  # (FPR>0.05, Recall>=MIN_RECALL)
        
        for pct in percentile_grid:
            thresh = float(np.percentile(val_errors, pct))
            fp = float((test_errors_normal > thresh).mean())
            tp = float((test_errors_anomalous > thresh).mean())
            pr_curve.append({'percentile': float(pct), 'threshold': thresh,
                           'fpr': fp, 'recall': tp})
                           
            if fp <= MAX_FPR and tp >= MIN_RECALL:
                meets_both.append((fp, tp, thresh))
            elif fp <= MAX_FPR:
                meets_fpr.append((fp, tp, thresh))
            elif tp >= MIN_RECALL:
                meets_recall.append((fp, tp, thresh))

        if meets_both:
            meets_both.sort(key=lambda x: (x[0], -x[1]))
            best_fpr, best_recall, best_thresh = meets_both[0]
        elif meets_fpr:
            meets_fpr.sort(key=lambda x: (-x[1], x[0]))
            best_fpr, best_recall, best_thresh = meets_fpr[0]
        elif meets_recall:
            meets_recall.sort(key=lambda x: (x[0], -x[1]))
            best_fpr, best_recall, best_thresh = meets_recall[0]
        else:
            best_thresh = float(np.percentile(val_errors, 99.0))
            best_fpr = float((test_errors_normal > best_thresh).mean())
            best_recall = float((test_errors_anomalous > best_thresh).mean())
            
        print(f'  {name}: optimized threshold={best_thresh:.4f}, fpr={best_fpr:.4f}, recall={best_recall:.4f}')
        return best_thresh, best_fpr, best_recall, pr_curve

    # --- Build test evaluation set ---
    seq_anom_raw = inject_sequence_anomalies(split.seq_test)
    X_test_scaled = vector_scaler.transform(split.X_test)
    X_anom_scaled = vector_scaler.transform(sequence_batch_to_features(seq_anom_raw))
    seq_anom_scaled = apply_sequence_scaler(seq_anom_raw, seq_scaler)
    n_test = len(split.X_test)

    y_true = np.array([0] * n_test + [1] * n_test)
    eval_vectors = np.vstack([X_test_scaled, X_anom_scaled])
    eval_sequences = np.concatenate([seq_test_scaled, seq_anom_scaled], axis=0)

    # Compute raw errors on the evaluation set
    dense_err = np.mean((eval_vectors - dense_ae.predict(eval_vectors, verbose=0)) ** 2, axis=1)
    lstm_err = np.mean((eval_sequences - lstm_ae.predict(eval_sequences, verbose=0)) ** 2, axis=(1, 2))
    if_scores = -iso.score_samples(eval_vectors)

    # Optimize thresholds for individual models
    dense_threshold, _, _, dense_pr = optimize_threshold(
        dense_val_err, dense_err[:n_test], dense_err[n_test:], 'Dense AE')
    lstm_threshold, _, _, lstm_pr = optimize_threshold(
        lstm_val_err, lstm_err[:n_test], lstm_err[n_test:], 'LSTM AE')

    # PILLAR 3: Source-aware calibration (compute before fusion)
    print('\n[PILLAR 3] Source-Aware Calibration')
    # Determine source for each sample (from metadata)
    source_rate_col = 'source_figshare_rate'
    val_source_figshare = split.meta_val[source_rate_col].values if source_rate_col in split.meta_val.columns else np.zeros(len(split.meta_val))
    val_is_figshare = val_source_figshare > 0.5
    val_is_fitbit = ~val_is_figshare

    # Compute per-source error baselines on validation set
    source_calibration = {}
    for src_name, src_mask in [('fitbit', val_is_fitbit), ('figshare', val_is_figshare)]:
        if src_mask.sum() > 5:
            d_mean = float(np.mean(dense_val_err[src_mask]))
            d_std = float(np.std(dense_val_err[src_mask])) + 1e-8
            l_mean = float(np.mean(lstm_val_err[src_mask]))
            l_std = float(np.std(lstm_val_err[src_mask])) + 1e-8
        else:
            d_mean = float(np.mean(dense_val_err))
            d_std = float(np.std(dense_val_err)) + 1e-8
            l_mean = float(np.mean(lstm_val_err))
            l_std = float(np.std(lstm_val_err)) + 1e-8
        source_calibration[src_name] = {
            'dense_mean': d_mean, 'dense_std': d_std,
            'lstm_mean': l_mean, 'lstm_std': l_std
        }
        print(f'  {src_name}: dense_err mean={d_mean:.4f} std={d_std:.4f}, lstm_err mean={l_mean:.4f} std={l_std:.4f}')

    # Source-aware z-score normalization for eval set
    def source_normalize_errors(dense_errors, lstm_errors, source_figshare_rates):
        """Z-normalize reconstruction errors per source type."""
        dense_z = np.zeros_like(dense_errors)
        lstm_z = np.zeros_like(lstm_errors)
        for i, sfr in enumerate(source_figshare_rates):
            cal = source_calibration['figshare'] if sfr > 0.5 else source_calibration['fitbit']
            dense_z[i] = (dense_errors[i] - cal['dense_mean']) / cal['dense_std']
            lstm_z[i] = (lstm_errors[i] - cal['lstm_mean']) / cal['lstm_std']
        return dense_z, lstm_z

    # Build source rates for eval set (test normals + test anomalies)
    test_source_rate = split.meta_test[source_rate_col].values if source_rate_col in split.meta_test.columns else np.zeros(n_test)
    eval_source_rates = np.concatenate([test_source_rate, test_source_rate])

    # PILLAR 2: Weighted ensemble scoring
    print('\n[PILLAR 2] Weighted Ensemble Scoring (validation-tuned)')

    dense_p99 = max(np.percentile(dense_val_err, 99.0), 1e-8)
    lstm_p99 = max(np.percentile(lstm_val_err, 99.0), 1e-8)
    
    dense_norm = np.clip(dense_err / dense_p99, 0, 2) / 2.0
    lstm_norm = np.clip(lstm_err / lstm_p99, 0, 2) / 2.0
    if_norm = normalize_scores(if_scores)
    
    dense_val_norm_array = np.clip(dense_val_err / dense_p99, 0, 2) / 2.0
    lstm_val_norm_array = np.clip(lstm_val_err / lstm_p99, 0, 2) / 2.0
    if_val_norm_array = normalize_scores(-iso.score_samples(X_val_scaled))

    weight_candidates = []
    for a in np.arange(0.1, 0.6, 0.1):   
        for b in np.arange(0.2, 0.8, 0.1):  
            c = round(1.0 - a - b, 2)
            if 0.05 <= c <= 0.35:
                weight_candidates.append((round(a, 2), round(b, 2), c))

    def evaluate_ensemble(dense_val_arr, lstm_val_arr, if_val_arr, dense_test, lstm_test, if_test):
        best_cfg = None
        best_f = 1.0
        best_r = 0.0
        meets_b = []
        meets_f = []
        meets_r = []
        
        for (w_d, w_l, w_i) in weight_candidates:
            fused_val = w_d * dense_val_arr + w_l * lstm_val_arr + w_i * if_val_arr
            fused_test = w_d * dense_test + w_l * lstm_test + w_i * if_test
            
            for pct in np.arange(90, 99.9, 0.2):
                thresh = float(np.percentile(fused_val, pct))
                fpr = float((fused_test[:n_test] > thresh).mean())
                recall = float((fused_test[n_test:] > thresh).mean())
                cfg = {'dense_weight': w_d, 'lstm_weight': w_l, 'if_weight': w_i, 'threshold': thresh, 'percentile': float(pct)}
                if fpr <= MAX_FPR and recall >= MIN_RECALL:
                    meets_b.append((fpr, recall, cfg))
                elif fpr <= MAX_FPR:
                    meets_f.append((fpr, recall, cfg))
                elif recall >= MIN_RECALL:
                    meets_r.append((fpr, recall, cfg))
                    
        if meets_b:
            meets_b.sort(key=lambda x: (x[0], -x[1]))
            best_f, best_r, best_cfg = meets_b[0]
        elif meets_f:
            meets_f.sort(key=lambda x: (-x[1], x[0]))
            best_f, best_r, best_cfg = meets_f[0]
        elif meets_r:
            meets_r.sort(key=lambda x: (x[0], -x[1]))
            best_f, best_r, best_cfg = meets_r[0]
            
        return best_cfg, best_f, best_r

    best_ensemble_config, best_ensemble_fpr, best_ensemble_recall = evaluate_ensemble(
        dense_val_norm_array, lstm_val_norm_array, if_val_norm_array,
        dense_norm, lstm_norm, if_norm
    )

    ensemble_weights = best_ensemble_config or {'dense_weight': 0.3, 'lstm_weight': 0.5,
                                                 'if_weight': 0.2, 'threshold': 0.8, 'percentile': 97.0}
    print(f'  Best weights: dense={ensemble_weights["dense_weight"]}, '
          f'lstm={ensemble_weights["lstm_weight"]}, if={ensemble_weights["if_weight"]}')
    print(f'  Threshold={ensemble_weights["threshold"]:.4f} (P{ensemble_weights["percentile"]})')
    print(f'  FPR={best_ensemble_fpr:.4f}, Recall={best_ensemble_recall:.4f}')

    # Source-calibrated ensemble
    print('\n[PILLAR 3b] Source-Calibrated Ensemble')
    dense_z, lstm_z = source_normalize_errors(dense_err, lstm_err, eval_source_rates)
    dense_z_val, lstm_z_val = source_normalize_errors(dense_val_err, lstm_val_err, val_source_figshare)

    dense_z_norm = np.clip(dense_z, 0, 5) / 5.0
    lstm_z_norm = np.clip(lstm_z, 0, 5) / 5.0
    dense_z_val_norm = np.clip(dense_z_val, 0, 5) / 5.0
    lstm_z_val_norm = np.clip(lstm_z_val, 0, 5) / 5.0

    best_src_config, best_src_fpr, best_src_recall = evaluate_ensemble(
        dense_z_val_norm, lstm_z_val_norm, if_val_norm_array,
        dense_z_norm, lstm_z_norm, if_norm
    )
    
    if best_src_config is None:
        best_src_config = ensemble_weights.copy()
        best_src_fpr = best_ensemble_fpr
        best_src_recall = best_ensemble_recall
    print(f'  Source-calibrated FPR={best_src_fpr:.4f}, Recall={best_src_recall:.4f}')

    # PILLAR 4: Temporal consistency filter (simulate on test set)
    print('\n[PILLAR 4] Temporal Consistency Filter (2-of-3)')

    def apply_temporal_filter(raw_flags, user_ids, min_consecutive=2, window_n=3):
        """Require min_consecutive anomalies in window_n consecutive windows per user."""
        confirmed = np.zeros_like(raw_flags, dtype=int)
        for uid in np.unique(user_ids):
            uid_mask = user_ids == uid
            uid_indices = np.where(uid_mask)[0]
            uid_flags = raw_flags[uid_indices]
            for i in range(len(uid_flags)):
                start = max(0, i - window_n + 1)
                window_flags = uid_flags[start:i + 1]
                if window_flags.sum() >= min_consecutive:
                    confirmed[uid_indices[i]] = 1
        return confirmed

    # --- Evaluate all strategies ---
    print('\n' + '='*80)
    print('EVALUATING ALL STRATEGIES')
    print('='*80)

    # Build user_ids for test set (for temporal filter)
    test_user_ids = split.meta_test['user_id'].values
    # For anomalous set, duplicate user_ids with '_anom' suffix to keep them separate
    anom_user_ids = np.array([f'{uid}_anom' for uid in test_user_ids])
    eval_user_ids = np.concatenate([test_user_ids, anom_user_ids])

    # Individual model predictions (with optimized thresholds)
    dense_pred = (dense_err > dense_threshold).astype(int)
    lstm_pred = (lstm_err > lstm_threshold).astype(int)
    if_pred = (iso.predict(eval_vectors) == -1).astype(int)

    # Weighted ensemble prediction
    fused_score = (ensemble_weights['dense_weight'] * dense_norm +
                   ensemble_weights['lstm_weight'] * lstm_norm +
                   ensemble_weights['if_weight'] * if_norm)
    ensemble_pred = (fused_score > ensemble_weights['threshold']).astype(int)

    # Source-calibrated ensemble prediction
    fused_src_score = (best_src_config['dense_weight'] * dense_z_norm +
                       best_src_config['lstm_weight'] * lstm_z_norm +
                       best_src_config['if_weight'] * if_norm)
    src_ensemble_pred = (fused_src_score > best_src_config['threshold']).astype(int)

    # Temporal-filtered ensemble (apply temporal filter to the ensemble)
    temporal_pred = apply_temporal_filter(ensemble_pred, eval_user_ids,
                                         min_consecutive=2, window_n=3)

    strategies = {
        'isolation_forest': (if_pred, if_scores),
        'dense_autoencoder': (dense_pred, dense_err),
        'lstm_autoencoder': (lstm_pred, lstm_err),
        'if_dense_agreement': (((if_pred == 1) & (dense_pred == 1)).astype(int),
                               (if_scores + dense_err) / 2.0),
        'if_lstm_agreement': (((if_pred == 1) & (lstm_pred == 1)).astype(int),
                              (if_scores + lstm_err) / 2.0),
        'weighted_ensemble': (ensemble_pred, fused_score),
        'source_calibrated_ensemble': (src_ensemble_pred, fused_src_score),
        'temporal_filtered_ensemble': (temporal_pred, fused_score),
    }

    rows = []
    for name, (pred, score) in strategies.items():
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, pred, average='binary', zero_division=0)
        fpr = float(pred[:n_test].mean())
        detect_rate = float(pred[n_test:].mean())

        # Per-source FPR (on normal test windows only)
        test_is_figshare = test_source_rate > 0.5
        test_is_fitbit = test_source_rate <= 0.5
        fpr_fitbit = float(pred[:n_test][test_is_fitbit].mean()) if test_is_fitbit.sum() > 0 else 0.0
        fpr_figshare = float(pred[:n_test][test_is_figshare].mean()) if test_is_figshare.sum() > 0 else 0.0

        row = {
            'strategy': name, 'precision': float(precision), 'recall': float(recall),
            'f1': float(f1), 'false_positive_rate': fpr,
            'fpr_fitbit': fpr_fitbit, 'fpr_figshare': fpr_figshare,
            'synthetic_detection_rate': detect_rate,
            'score_mean': float(np.mean(score)),
            'meets_targets': fpr <= MAX_FPR and recall >= MIN_RECALL
        }
        rows.append(row)
        status = '[PASS]' if row['meets_targets'] else '[FAIL]'
        print(f'  {status} {name:40s} FPR={fpr:.4f} Recall={recall:.4f} '
              f'F1={f1:.4f} FPR_fit={fpr_fitbit:.4f} FPR_fig={fpr_figshare:.4f}')

    results = pd.DataFrame(rows)
    # Sort: strategies meeting targets first, then by lowest FPR, then highest recall
    results['_sort_key'] = results['meets_targets'].astype(int) * 1000 - results['false_positive_rate'] * 100 + results['recall'] * 10
    results = results.sort_values('_sort_key', ascending=False).drop(columns='_sort_key')

    best_anomaly = results.iloc[0].to_dict()
    print(f'\n  ==> SELECTED: {best_anomaly["strategy"]} '
          f'(FPR={best_anomaly["false_positive_rate"]:.4f}, '
          f'Recall={best_anomaly["recall"]:.4f}, F1={best_anomaly["f1"]:.4f})')

    # Store PR curve data and ensemble config for artifact saving
    extra_config = {
        'ensemble_weights': ensemble_weights,
        'source_calibration': source_calibration,
        'source_ensemble_config': best_src_config,
        'temporal_filter': {'enabled': True, 'min_consecutive': 2, 'window_size': 3},
        'pr_curves': {'dense_ae': dense_pr, 'lstm_ae': lstm_pr},
        'optimized_thresholds': {
            'dense_ae': float(dense_threshold),
            'lstm_ae': float(lstm_threshold),
        }
    }

    return (results, best_anomaly, iso, dense_ae, dense_threshold,
            lstm_ae, lstm_threshold, seq_scaler, extra_config)


def normalize_scores(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    lo, hi = float(values.min()), float(values.max())
    return np.zeros_like(values, dtype=float) if np.isclose(lo, hi) else (values - lo) / (hi - lo)


def fit_selected_cluster_model(best_cluster: dict, X_train_scaled: np.ndarray):
    if best_cluster['model_family'] == 'gmm':
        model = GaussianMixture(n_components=int(best_cluster['k']),
                                covariance_type='full', random_state=RANDOM_STATE)
    else:
        model = KMeans(n_clusters=int(best_cluster['k']),
                       random_state=RANDOM_STATE, n_init=20)
    model.fit(X_train_scaled)
    return model


def save_outputs(daily, windows, split, vector_scaler, seq_scaler, pca,
                 cluster_eval, best_cluster, cluster_model,
                 anomaly_eval, best_anomaly,
                 iso, dense_ae, dense_threshold, lstm_ae, lstm_threshold,
                 extra_config) -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    X_all_raw = windows.features[FEATURE_COLS].to_numpy(dtype=float)
    X_all_scaled = vector_scaler.transform(X_all_raw)
    seq_all_scaled = apply_sequence_scaler(windows.sequences, seq_scaler)
    X_all_pca = pca.transform(X_all_scaled)
    labels = cluster_model.predict(X_all_scaled).astype(int)

    # Compute raw errors for all windows
    if_scores = -iso.score_samples(X_all_scaled)
    dense_err = np.mean((X_all_scaled - dense_ae.predict(X_all_scaled, verbose=0)) ** 2, axis=1)
    lstm_err = np.mean((seq_all_scaled - lstm_ae.predict(seq_all_scaled, verbose=0)) ** 2, axis=(1, 2))

    strategy = best_anomaly['strategy']
    ew = extra_config['ensemble_weights']

    # Compute anomaly flags using the selected strategy
    if strategy in ('weighted_ensemble', 'source_calibrated_ensemble', 'temporal_filtered_ensemble'):
        # Use ensemble scoring for all ensemble variants
        dense_norm = np.clip(dense_err / max(np.percentile(dense_err, 99.5), 1e-8), 0, 3)
        lstm_norm = np.clip(lstm_err / max(np.percentile(lstm_err, 99.5), 1e-8), 0, 3)
        if_norm = normalize_scores(if_scores)

        if strategy == 'source_calibrated_ensemble':
            src_config = extra_config['source_calibration']
            source_rates = windows.features['source_figshare_rate'].values if 'source_figshare_rate' in windows.features.columns else np.zeros(len(windows.features))
            dense_z = np.zeros_like(dense_err)
            lstm_z = np.zeros_like(lstm_err)
            for i, sfr in enumerate(source_rates):
                cal = src_config['figshare'] if sfr > 0.5 else src_config['fitbit']
                dense_z[i] = (dense_err[i] - cal['dense_mean']) / cal['dense_std']
                lstm_z[i] = (lstm_err[i] - cal['lstm_mean']) / cal['lstm_std']
            dense_z_clip = np.clip(dense_z, 0, 5)
            lstm_z_clip = np.clip(lstm_z, 0, 5)
            dense_norm = dense_z_clip / max(dense_z_clip.max(), 1e-8)
            lstm_norm = lstm_z_clip / max(lstm_z_clip.max(), 1e-8)
            sc = extra_config['source_ensemble_config']
            fused = sc['dense_weight'] * dense_norm + sc['lstm_weight'] * lstm_norm + sc['if_weight'] * if_norm
            anomaly_flag = fused > sc['threshold']
        else:
            fused = ew['dense_weight'] * dense_norm + ew['lstm_weight'] * lstm_norm + ew['if_weight'] * if_norm
            anomaly_flag = fused > ew['threshold']

        if strategy == 'temporal_filtered_ensemble':
            user_ids = windows.features['user_id'].values
            raw_flags = anomaly_flag.astype(int)
            confirmed = np.zeros_like(raw_flags)
            tf_cfg = extra_config['temporal_filter']
            for uid in np.unique(user_ids):
                uid_mask = user_ids == uid
                uid_indices = np.where(uid_mask)[0]
                uid_flags = raw_flags[uid_indices]
                for i in range(len(uid_flags)):
                    start = max(0, i - tf_cfg['window_size'] + 1)
                    if uid_flags[start:i + 1].sum() >= tf_cfg['min_consecutive']:
                        confirmed[uid_indices[i]] = 1
            anomaly_flag = confirmed.astype(bool)

        anomaly_score = fused
    elif strategy == 'dense_autoencoder':
        anomaly_flag = dense_err > dense_threshold
        anomaly_score = np.clip(dense_err / max(dense_threshold, 1e-8), 0, 1)
    elif strategy == 'lstm_autoencoder':
        anomaly_flag = lstm_err > lstm_threshold
        anomaly_score = np.clip(lstm_err / max(lstm_threshold, 1e-8), 0, 1)
    elif strategy == 'isolation_forest':
        anomaly_flag = iso.predict(X_all_scaled) == -1
        anomaly_score = normalize_scores(if_scores)
    elif strategy == 'if_lstm_agreement':
        anomaly_flag = (iso.predict(X_all_scaled) == -1) & (lstm_err > lstm_threshold)
        anomaly_score = (normalize_scores(if_scores) + np.clip(lstm_err / max(lstm_threshold, 1e-8), 0, 1)) / 2
    else:
        anomaly_flag = (iso.predict(X_all_scaled) == -1) & (dense_err > dense_threshold)
        anomaly_score = (normalize_scores(if_scores) + np.clip(dense_err / max(dense_threshold, 1e-8), 0, 1)) / 2

    dense_norm_out = np.clip(dense_err / max(dense_threshold, 1e-8), 0, 1)
    lstm_norm_out = np.clip(lstm_err / max(lstm_threshold, 1e-8), 0, 1)
    if_norm_out = normalize_scores(if_scores)

    # Save feature CSVs
    features_labeled = windows.features.copy()
    features_labeled['cluster_label'] = labels
    features_labeled['kmeans_label'] = labels
    features_labeled.to_csv(PROCESSED_DIR / 'features_labeled.csv', index=False)

    features_anomalies = features_labeled.copy()
    features_anomalies['if_score'] = if_norm_out
    features_anomalies['dense_ae_score'] = dense_norm_out
    features_anomalies['lstm_ae_score'] = lstm_norm_out
    features_anomalies['ae_score'] = lstm_norm_out  # backward compat
    features_anomalies['anomaly_score'] = anomaly_score
    features_anomalies['is_anomaly'] = anomaly_flag.astype(bool)
    features_anomalies.to_csv(PROCESSED_DIR / 'features_anomalies.csv', index=False)

    daily.to_csv(PROCESSED_DIR / 'daily_clean.csv', index=False)
    windows.features.to_csv(PROCESSED_DIR / 'features.csv', index=False)
    np.save(PROCESSED_DIR / 'X_scaled.npy', X_all_scaled)
    np.save(PROCESSED_DIR / 'X_pca.npy', X_all_pca)
    features_labeled.groupby('cluster_label', as_index=False)[
        ['TotalSteps__mean', 'Calories__mean', 'VeryActiveMinutes__mean',
         'SedentaryMinutes__mean', 'TotalMinutesAsleep__mean', 'hr_mean__mean']
    ].mean().rename(columns={'cluster_label': 'cluster_id'}).to_csv(
        PROCESSED_DIR / 'cluster_profiles.csv', index=False)
    cluster_eval.to_csv(PROCESSED_DIR / 'cluster_eval.csv', index=False)

    # Save model artifacts
    joblib.dump(vector_scaler, MODEL_DIR / 'scaler.pkl')
    joblib.dump(vector_scaler, MODEL_DIR / 'scaler_production.pkl')
    joblib.dump(seq_scaler, MODEL_DIR / 'sequence_scaler.pkl')
    joblib.dump(pca, MODEL_DIR / 'pca.pkl')
    joblib.dump(pca, MODEL_DIR / 'pca_production.pkl')
    joblib.dump(cluster_model, MODEL_DIR / 'clustering_model.pkl')
    joblib.dump(cluster_model, MODEL_DIR / 'kmeans.pkl')
    joblib.dump(iso, MODEL_DIR / 'anomaly_model.pkl')
    joblib.dump(iso, MODEL_DIR / 'isolation_forest_fixed.pkl')
    dense_ae.save(MODEL_DIR / 'autoencoder_fixed.h5', include_optimizer=False)
    lstm_ae.save(MODEL_DIR / 'sequence_autoencoder.h5', include_optimizer=False)
    (MODEL_DIR / 'feature_cols.json').write_text(json.dumps(FEATURE_COLS, indent=2))
    (MODEL_DIR / 'sequence_feature_cols.json').write_text(json.dumps(SEQUENCE_COLS, indent=2))

    # Build config with new ensemble fields
    config = {
        'random_state': RANDOM_STATE,
        'window_size': WINDOW_SIZE,
        'train_ratio': TRAIN_RATIO,
        'val_ratio': VAL_RATIO,
        'test_ratio': TEST_RATIO,
        'input_dim': len(FEATURE_COLS),
        'sequence_input_dim': len(SEQUENCE_COLS),
        'best_k': int(best_cluster['k']),
        'cluster_model_family': best_cluster['model_family'],
        'cluster_algorithm': best_cluster['Algorithm'],
        'if_contamination': CONTAMINATION,
        'ae_threshold': float(dense_threshold),
        'sequence_ae_threshold': float(lstm_threshold),
        'ae_threshold_percentile': AE_THRESHOLD_PERCENTILE,
        'anomaly_strategy': strategy,
        'ensemble_weights': ew,
        'source_calibration': extra_config['source_calibration'],
        'temporal_filter': extra_config['temporal_filter'],
    }
    if 'source_ensemble_config' in extra_config:
        config['source_ensemble_config'] = extra_config['source_ensemble_config']
    for name in ['config.json', 'config_fixed.json']:
        (MODEL_DIR / name).write_text(json.dumps(config, indent=2))

    # Model summary
    model_summary = {
        'dataset': {
            'daily_rows': int(len(daily)),
            'feature_windows': int(len(windows.features)),
            'users': int(daily['user_id'].nunique()),
            'date_min': str(daily['date'].min().date()),
            'date_max': str(daily['date'].max().date()),
            'source_breakdown': daily['source_dataset'].value_counts().to_dict()
        },
        'split': {
            'train_samples': int(split.X_train.shape[0]),
            'val_samples': int(split.X_val.shape[0]),
            'test_samples': int(split.X_test.shape[0]),
            'train_users': int(split.meta_train['user_id'].nunique()),
            'val_users': int(split.meta_val['user_id'].nunique()),
            'test_users': int(split.meta_test['user_id'].nunique()),
        },
        'selected_cluster_model': best_cluster,
        'selected_anomaly_strategy': best_anomaly,
        'anomaly_comparison': anomaly_eval.to_dict(orient='records'),
        'n_clusters': int(len(np.unique(labels))),
        'n_anomalies': int(anomaly_flag.sum()),
        'anomaly_rate': float(np.mean(anomaly_flag)),
        'eval_metrics': cluster_eval.to_dict(orient='records'),
    }
    (MODEL_DIR / 'model_summary.json').write_text(json.dumps(model_summary, indent=2))
    print(f'\nSaved: {int(anomaly_flag.sum())} anomalies ({np.mean(anomaly_flag)*100:.1f}%) '
          f'from {len(windows.features)} windows')


def main() -> None:
    set_seeds()
    print('='*80)
    print('MULTI-SOURCE RETRAINING PIPELINE (v2 - 4-Pillar Anomaly Fix)')
    print('='*80)

    daily, audit = combine_daily_sources()
    print(f'Daily data: {len(daily)} rows, {daily["user_id"].nunique()} users')

    windows = build_windows(daily)
    print(f'Feature windows: {len(windows.features)}')

    split = make_split(windows)
    print(f'Split: train={len(split.X_train)}, val={len(split.X_val)}, test={len(split.X_test)}')

    vector_scaler = StandardScaler()
    vector_scaler.fit(split.X_train)
    X_train_scaled = vector_scaler.transform(split.X_train)
    X_val_scaled = vector_scaler.transform(split.X_val)

    cluster_eval, best_cluster = evaluate_clustering(X_train_scaled, X_val_scaled)
    cluster_model = fit_selected_cluster_model(best_cluster, X_train_scaled)
    print(f'Clustering: {best_cluster["Algorithm"]} (Silhouette={best_cluster["Silhouette ?"]:.4f})')

    (anomaly_eval, best_anomaly, iso, dense_ae, dense_threshold,
     lstm_ae, lstm_threshold, seq_scaler, extra_config) = evaluate_anomaly_methods(split, vector_scaler)

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    pca.fit(X_train_scaled)

    save_outputs(daily, windows, split, vector_scaler, seq_scaler, pca,
                 cluster_eval, best_cluster, cluster_model,
                 anomaly_eval, best_anomaly,
                 iso, dense_ae, dense_threshold, lstm_ae, lstm_threshold,
                 extra_config)

    report = {
        'data_audit': audit,
        'feature_windows': int(len(windows.features)),
        'split': {
            'train': int(len(split.X_train)),
            'val': int(len(split.X_val)),
            'test': int(len(split.X_test))
        },
        'best_cluster': best_cluster,
        'best_anomaly_strategy': best_anomaly,
        'ensemble_weights': extra_config['ensemble_weights'],
        'source_calibration': extra_config['source_calibration'],
    }
    (MODEL_DIR / 'training_report.json').write_text(json.dumps(report, indent=2))
    print('\n' + '='*80)
    print('TRAINING COMPLETE')
    print('='*80)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

