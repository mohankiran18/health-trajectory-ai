"""Production monitoring: Anomaly rate tracking and input data drift detection."""

import json
import logging
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

log = logging.getLogger("health-trajectory")


class AnomalyRateMonitor:
    """Track anomaly detection rate across inferences."""
    
    def __init__(self, window_size: int = 100):
        self.window_size = window_size
        self.anomalies = deque(maxlen=window_size)
        self.scores = deque(maxlen=window_size)
        self.timestamps = deque(maxlen=window_size)
        self.start_time = datetime.now()
        
    def record(self, is_anomaly: bool, score: float) -> None:
        """Record inference result."""
        self.anomalies.append(is_anomaly)
        self.scores.append(score)
        self.timestamps.append(datetime.now())
    
    def get_rate(self) -> float:
        """Current anomaly rate in window."""
        if not self.anomalies:
            return 0.0
        return sum(self.anomalies) / len(self.anomalies)
    
    def get_stats(self) -> Dict:
        """Get anomaly statistics."""
        if not self.scores:
            return {
                "window_size": self.window_size,
                "inferences_recorded": 0,
                "anomaly_rate": 0.0,
            }
        
        return {
            "window_size": self.window_size,
            "inferences_recorded": len(self.anomalies),
            "anomaly_rate": self.get_rate(),
            "min_score": min(self.scores),
            "max_score": max(self.scores),
            "mean_score": np.mean(self.scores),
            "std_score": np.std(self.scores),
            "uptime_minutes": (datetime.now() - self.start_time).total_seconds() / 60,
        }


class RateLimiter:
    """Simple sliding-window rate limiter per session."""

    def __init__(self, requests_per_minute: int = 120, window_seconds: int = 60):
        self.requests_per_minute = requests_per_minute
        self.window_seconds = window_seconds
        self.requests: Dict[str, deque[datetime]] = {}

    def allow(self, identifier: str) -> bool:
        now = datetime.now()
        bucket = self.requests.setdefault(identifier, deque())
        while bucket and (now - bucket[0]).total_seconds() > self.window_seconds:
            bucket.popleft()
        if len(bucket) >= self.requests_per_minute:
            return False
        bucket.append(now)
        return True


class DataDriftDetector:
    """Detect input feature distribution drift."""
    
    def __init__(self, reference_mean: Optional[np.ndarray] = None,
                 reference_std: Optional[np.ndarray] = None,
                 drift_threshold: float = 0.3):
        """
        Initialize drift detector.
        
        Args:
            reference_mean: Training data feature means (44D)
            reference_std: Training data feature stds (44D)
            drift_threshold: Z-score threshold to flag drift (default: 0.3 std units)
        """
        self.reference_mean = reference_mean
        self.reference_std = reference_std
        self.drift_threshold = drift_threshold
        self.inferences = deque(maxlen=100)
        self.drift_signals = []
        
    def set_reference(self, X_train: np.ndarray) -> None:
        """Set reference distribution from training data."""
        self.reference_mean = np.mean(X_train, axis=0)
        self.reference_std = np.std(X_train, axis=0) + 1e-8  # Avoid division by zero
        log.info(f"Drift detector reference set: μ={self.reference_mean.mean():.4f}, σ={self.reference_std.mean():.4f}")
    
    def check_drift(self, X_scaled: np.ndarray) -> Dict:
        """
        Check for drift in input features.
        
        Args:
            X_scaled: Single scaled sample (1, 44)
        
        Returns:
            {
                'has_drift': bool,
                'drift_magnitude': float (in std units),
                'features_drifted': List[int] (indices),
                'n_drifted': int
            }
        """
        if self.reference_mean is None or self.reference_std is None:
            return {
                'has_drift': False,
                'drift_magnitude': 0.0,
                'features_drifted': [],
                'n_drifted': 0,
                'note': 'Reference not set'
            }
        
        # Compute z-scores
        z_scores = np.abs((X_scaled[0] - self.reference_mean) / self.reference_std)
        
        # Identify drifted features (> threshold std units away)
        drifted_idx = np.where(z_scores > self.drift_threshold)[0].tolist()
        
        return {
            'has_drift': len(drifted_idx) > 0,
            'drift_magnitude': float(np.max(z_scores)) if len(z_scores) > 0 else 0.0,
            'features_drifted': drifted_idx,
            'n_drifted': len(drifted_idx),
            'max_z_score': float(np.max(z_scores)) if len(z_scores) > 0 else 0.0,
        }
    
    def get_summary(self) -> Dict:
        """Get drift detection summary."""
        return {
            "reference_set": self.reference_mean is not None,
            "inferences_checked": len(self.inferences),
            "drift_signals_raised": len(self.drift_signals),
            "recent_drifts": self.drift_signals[-5:] if self.drift_signals else [],
        }


class InferenceMetrics:
    """Aggregate inference metrics for monitoring."""

    def __init__(self):
        self.anomaly_monitor = AnomalyRateMonitor(window_size=100)
        self.drift_detector = DataDriftDetector(drift_threshold=0.3)
        self.total_inferences = 0
        self.total_errors = 0
        self.total_anomalies = 0
        self.start_time = datetime.now()

    def record_inference(self, is_anomaly: bool, score: float,
                        X_scaled: Optional[np.ndarray] = None) -> None:
        """Record successful inference."""
        self.total_inferences += 1
        if is_anomaly:
            self.total_anomalies += 1
        self.anomaly_monitor.record(is_anomaly, score)

        if X_scaled is not None:
            drift_info = self.drift_detector.check_drift(X_scaled)
            if drift_info['has_drift']:
                msg = f"Drift detected: {drift_info['n_drifted']} features, max_z={drift_info['max_z_score']:.2f}"
                self.drift_detector.drift_signals.append({
                    'timestamp': datetime.now().isoformat(),
                    'message': msg,
                    'severity': 'warning' if drift_info['max_z_score'] < 1.0 else 'alert'
                })

    def record_error(self) -> None:
        """Record inference error."""
        self.total_errors += 1

    def get_health(self) -> Dict:
        """Get system health report."""
        uptime = (datetime.now() - self.start_time).total_seconds() / 60

        return {
            'timestamp': datetime.now().isoformat(),
            'uptime_minutes': round(uptime, 2),
            'total_inferences': self.total_inferences,
            'total_errors': self.total_errors,
            'error_rate': (self.total_errors / self.total_inferences) if self.total_inferences > 0 else 0.0,
            'total_anomalies': self.total_anomalies,
            'anomaly_rate': round(self.anomaly_monitor.get_rate(), 4),
            'anomaly_stats': self.anomaly_monitor.get_stats(),
            'drift_summary': self.drift_detector.get_summary(),
        }


class SystemMetrics:
    """Track request-level system metrics for live monitoring."""

    def __init__(self, active_window_seconds: int = 300,
                 request_rate_limit: int = 120,
                 rate_window_seconds: int = 60):
        self.active_window_seconds = active_window_seconds
        self._sessions: Dict[str, datetime] = {}
        self.api_calls = 0
        self.runtime_anomalies = 0
        self.upload_events = deque(maxlen=100)
        self.rate_limiter = RateLimiter(request_rate_limit, rate_window_seconds)

    def record_request(self, session_id: str) -> None:
        if not session_id:
            return
        self._sessions[session_id] = datetime.now()

    def get_active_users(self) -> int:
        cutoff = datetime.now() - timedelta(seconds=self.active_window_seconds)
        self._sessions = {sid: ts for sid, ts in self._sessions.items() if ts >= cutoff}
        return len(self._sessions)

    def record_api_call(self) -> None:
        self.api_calls += 1

    def record_runtime_anomaly(self) -> None:
        self.runtime_anomalies += 1

    def record_upload_event(self, event: Dict[str, Any]) -> None:
        self.upload_events.append({
            "timestamp": datetime.now().isoformat(),
            **event,
        })

    def get_stats(self) -> Dict[str, Any]:
        return {
            'active_users': self.get_active_users(),
            'api_calls': self.api_calls,
            'runtime_anomalies': self.runtime_anomalies,
            'recent_uploads': list(self.upload_events)[-5:],
        }


# Global monitoring instances
metrics = InferenceMetrics()
system_metrics = SystemMetrics()
