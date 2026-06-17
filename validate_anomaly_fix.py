import json
import logging
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from backend.app.config import DATA_DIR
from backend.app.schemas import TrajectoryRequest, DailySample
from backend.app.services.inference import analyze_trajectory
from backend.app.services.model_store import ModelStore

log = logging.getLogger('health-trajectory')
logging.basicConfig(level=logging.DEBUG)
log.setLevel(logging.DEBUG)

def load_data():
    from backend.app.config import BASE_DIR
    combined_path = BASE_DIR.parent / 'dataset' / 'processed' / 'daily_clean.csv'
    if not combined_path.exists():
        log.error(f"Data not found at {combined_path}. Run training first.")
        return None
    return pd.read_csv(combined_path)

def create_windows(df: pd.DataFrame, window_size=7, stride=3):
    windows = []
    # Ensure all sensor columns exist
    for c in ['SedentaryMinutes', 'VeryActiveMinutes', 'TotalMinutesAsleep', 'hr_std', 'sleep_observed', 'hr_observed', 'segment_missingness_mean']:
        if c not in df.columns:
            df[c] = 0.0

    for user_id, group in df.groupby('user_id'):
        group = group.sort_values('date')
        if len(group) < window_size:
            continue
        group_len = len(group)
        for i in range(0, group_len - window_size + 1, stride):
            window_df = group.iloc[i:i + window_size].copy()
            
            is_anomaly = False
            # Inject extreme anomaly in the last window of each user for testing
            if i == group_len - window_size:
                window_df['hr_mean'] += 100.0  # Massive spike
                window_df['TotalSteps'] = 0.0
                is_anomaly = True
                
            samples = window_df.to_dict('records')
            windows.append((samples, is_anomaly))
    return windows

def test_inference_accuracy():
    log.info("Loading ModelStore...")
    ModelStore.load()
    log.info(f"Strategy: {ModelStore.anomaly_strategy}")

    df = load_data()
    if df is None: return
    
    windows = create_windows(df)
    log.info(f"Created {len(windows)} test windows")
    
    y_true, y_pred = [], []
    
    log.info("Running inference...")
    for idx, (win_samples, is_anom) in enumerate(windows):
        try:
            resp = analyze_trajectory(win_samples)
            y_true.append(int(is_anom))
            y_pred.append(int(resp.is_anomaly))
            
            if idx % 200 == 0:
                log.info(f"Progress: {idx}/{len(windows)} - Last Score: {resp.ensemble_score} (anom={resp.is_anomaly})")
        except Exception as e:
            log.error(f"Inference failed on window {idx}: {e}")
            break
            
    # Metrics
    y_true_np, y_pred_np = np.array(y_true), np.array(y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true_np, y_pred_np, average='binary', zero_division=0)
    
    normal_indices = (y_true_np == 0)
    fpr = np.mean(y_pred_np[normal_indices]) if np.any(normal_indices) else 0.0
    
    log.info("=" * 60)
    log.info("FINAL VERIFICATION METRICS")
    log.info("=" * 60)
    log.info(f"Actual FPR:  {fpr:.4f}")
    log.info(f"Recall:      {recall:.4f}")
    log.info(f"F1 Score:    {f1:.4f}")
    log.info("=" * 60)
    
    if fpr <= 0.15:
        log.info("VALIDATION PASSED: FPR is within acceptable production bounds.")
    else:
        log.warning("VALIDATION FAILED: FPR remains high. Check calibration baselines.")

if __name__ == "__main__":
    test_inference_accuracy()
