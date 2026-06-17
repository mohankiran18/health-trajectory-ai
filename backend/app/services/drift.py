import numpy as np
from typing import Dict, Any
from backend.app.services.logger import get_logger, log_event

log = get_logger(__name__)

def calculate_psi(expected: np.ndarray, actual: np.ndarray, buckets: int = 10) -> float:
    """
    Calculate the Population Stability Index (PSI) between two distributions.
    """
    if len(expected) == 0 or len(actual) == 0:
        return 0.0

    def get_breakpoints(data, num_buckets):
        breakpoints = np.arange(0, num_buckets + 1) / num_buckets * 100
        return np.percentile(data, breakpoints)

    breakpoints = get_breakpoints(expected, buckets)
    
    # Calculate frequencies in buckets
    expected_percents = np.histogram(expected, breakpoints)[0] / len(expected)
    actual_percents = np.histogram(actual, breakpoints)[0] / len(actual)
    
    # Avoid zero division
    def replace_zero(val):
        return 0.0001 if val == 0 else val
    
    expected_percents = np.array([replace_zero(val) for val in expected_percents])
    actual_percents = np.array([replace_zero(val) for val in actual_percents])
    
    # Calculate PSI
    psi_values = (actual_percents - expected_percents) * np.log(actual_percents / expected_percents)
    
    return float(np.sum(psi_values))

def detect_drift(baseline_features: np.ndarray, incoming_features: np.ndarray, threshold: float = 0.2) -> Dict[str, Any]:
    """
    Detect data drift between baseline and incoming features using PSI.
    Returns PSI values per feature index and an overall drift flag.
    PSI Bands:
     - < 0.1: Stable
     - 0.1 to 0.2: Moderate drift
     - > 0.2: High drift
    """
    if baseline_features.shape[1] != incoming_features.shape[1]:
        log_event(log, "Feature dimension mismatch in drift detection.", level=30)
        return {"is_drifting": False, "psi_scores": [], "message": "Dimension mismatch", "drift_level": "UNKNOWN"}

    psi_scores = []
    num_features = baseline_features.shape[1]
    
    for i in range(num_features):
        psi = calculate_psi(baseline_features[:, i], incoming_features[:, i])
        psi_scores.append(round(psi, 4))
        
    avg_psi = np.mean(psi_scores)
    is_drifting = bool(avg_psi > threshold)
    
    if avg_psi < 0.1:
        drift_level = "STABLE"
    elif avg_psi < 0.2:
        drift_level = "MODERATE"
    else:
        drift_level = "HIGH"
    
    log_event(log, "Drift computation complete", metrics={"avg_psi": float(avg_psi), "drift_level": drift_level, "is_drifting": is_drifting})
        
    return {
        "is_drifting": is_drifting,
        "drift_level": drift_level,
        "average_psi": round(float(avg_psi), 4),
        "psi_scores": psi_scores,
        "threshold": threshold,
    }
