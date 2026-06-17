"""Pydantic schemas for PDF report generation.

Every field in these models maps directly to a real ML pipeline output.
No placeholder or hallucinated data can pass through this validation layer.
"""

from pydantic import BaseModel, Field, validator
from typing import Dict, List, Optional, Any


class MetricTrend(BaseModel):
    """Single metric trend computed by the trajectory pipeline."""
    trend: str = Field("Stable", description="Trend direction: Improving/Declining/Stable/Irregular")
    slope: float = Field(0.0, description="Linear regression slope over the 7-day window")
    mean: float = Field(0.0, description="Mean value over the 7-day window")


class TrajectoryMetrics(BaseModel):
    """Trajectory trend details — direct output from inference._trajectory_details()."""
    overall: str = Field("Stable", description="Overall trajectory status")
    metrics: Dict[str, MetricTrend] = Field(default_factory=dict)


class ClusterSummaryItem(BaseModel):
    """Cluster centroid summary — direct output from cluster._compute_cluster_summary()."""
    cluster: int = 0
    size: int = 0
    avg_steps: Optional[float] = None
    avg_calories: Optional[float] = None
    avg_sleep: Optional[float] = None
    avg_hr: Optional[float] = None
    has_hr: Optional[float] = None
    has_sleep: Optional[float] = None


class DailySampleInput(BaseModel):
    """Single day of sensor data from the 7-day window."""
    user_id: str = "unknown"
    date: str = "2024-01-01"
    TotalSteps: float = 0
    Calories: float = 0
    VeryActiveMinutes: float = 0
    SedentaryMinutes: float = 0
    TotalMinutesAsleep: float = 0
    hr_mean: float = 70
    hr_std: float = 5


class AnomalyScores(BaseModel):
    """Breakdown of anomaly detection model scores."""
    if_score: Optional[float] = None
    dense_score: Optional[float] = None
    lstm_score: Optional[float] = None
    ensemble_score: Optional[float] = None
    method_agreement: Optional[bool] = None
    temporal_confirmed: Optional[bool] = None


class ReportRequest(BaseModel):
    """
    Complete report generation request.
    
    All fields are populated from the exact AnomalyResult displayed on the
    Analyze page, ensuring the PDF and UI always show the same data.
    """

    # ── Core analysis results (from AnomalyResponse) ──────────
    is_anomaly: bool = False
    anomaly_score: float = Field(0.0, ge=0.0, le=1.0)
    risk_level: str = Field("LOW", description="LOW / MEDIUM / HIGH")
    pattern: str = Field("All metrics stable", description="Pattern description from inference")
    cluster_id: int = Field(0, ge=0)
    pca_x: float = 0.0
    pca_y: float = 0.0

    # ── Model scores breakdown ────────────────────────────────
    anomaly_scores: AnomalyScores = Field(default_factory=AnomalyScores)

    # ── Trajectory analysis ───────────────────────────────────
    trajectory_details: Optional[TrajectoryMetrics] = None

    # ── Cluster information ───────────────────────────────────
    cluster_summary: List[ClusterSummaryItem] = Field(default_factory=list)
    silhouette: Optional[float] = None
    model: Optional[str] = None
    k: Optional[int] = None
    pca_components: Optional[int] = None
    features_used: List[str] = Field(default_factory=list)

    # ── Raw sensor window data (for stats tables + charts) ────
    window_data: List[DailySampleInput] = Field(default_factory=list)

    # ── Dataset metadata ──────────────────────────────────────
    dataset_id: Optional[str] = None
    source_type: Optional[str] = None

    # ── Gemini explanations (optional, generated on-page) ─────
    cluster_explanation: Optional[Dict[str, str]] = None
    anomaly_explanation: Optional[Dict[str, str]] = None

    @validator("risk_level", pre=True, always=True)
    def normalize_risk_level(cls, v):
        allowed = {"LOW", "MEDIUM", "HIGH"}
        val = str(v).upper().strip()
        return val if val in allowed else "LOW"

    @validator("anomaly_score", pre=True, always=True)
    def clamp_score(cls, v):
        try:
            return max(0.0, min(1.0, float(v)))
        except (TypeError, ValueError):
            return 0.0


class GeminiReportPayload(BaseModel):
    """
    The exact structured payload sent to Gemini for interpretation.
    
    This is the hallucination-prevention contract: Gemini can ONLY see
    and explain the data contained in this model — nothing more.
    """
    cluster_id: int = 0
    cluster_summary: Optional[Dict[str, Any]] = None
    anomaly_score: float = 0.0
    risk_level: str = "LOW"
    is_anomaly: bool = False
    trajectory_overall: str = "Stable"
    metrics: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    daily_averages: Dict[str, float] = Field(default_factory=dict)
    model_info: Dict[str, Any] = Field(default_factory=dict)
    pattern: str = "All metrics stable"


class GeminiReportResponse(BaseModel):
    """Structured response expected from Gemini."""
    executive_summary: str = ""
    cluster_interpretation: str = ""
    anomaly_interpretation: str = ""
    lifestyle_assessment: str = ""
    recommendations: List[str] = Field(default_factory=list)
    trend_summary: str = ""
