from pydantic import BaseModel, Field
from typing import List, Optional


class UploadWarning(BaseModel):
    type: str
    field: Optional[str] = None
    message: str
    severity: str = Field(..., example="WARNING")


class QualityMetrics(BaseModel):
    score: float
    missing_pct: float
    invalid_pct: float
    imputed_pct: float
    rows: int
    evaluated_fields: int


class DailySample(BaseModel):
    user_id: str = Field(..., example="user_001")
    date: str = Field(..., example="2024-03-15")
    TotalSteps: float = Field(0, ge=0)
    Calories: float = Field(0, ge=0)
    VeryActiveMinutes: float = Field(0, ge=0)
    SedentaryMinutes: float = Field(0, ge=0)
    TotalMinutesAsleep: float = Field(0, ge=0)
    hr_mean: float = Field(70, ge=0)
    hr_std: float = Field(5, ge=0)


class TrajectoryRequest(BaseModel):
    window: List[DailySample]


class AnomalyResponse(BaseModel):
    is_anomaly: bool
    anomaly_score: float
    risk_level: str
    pattern: str
    cluster_id: int
    pca_x: float
    pca_y: float
    method_agreement: Optional[bool] = None
    if_score: Optional[float] = None
    ae_score: Optional[float] = None
    # New fields for 4-pillar anomaly detection
    dense_score: Optional[float] = None
    lstm_score: Optional[float] = None
    ensemble_score: Optional[float] = None
    source_type: Optional[str] = None
    temporal_confirmed: Optional[bool] = None
    
    # Enhanced Clustering Attributes 
    clusters: Optional[dict] = None
    cluster_labels: Optional[List[int]] = None
    silhouette: Optional[float] = None
    model: Optional[str] = None
    k: Optional[int] = None
    features_used: Optional[List[str]] = None
    pca_components: Optional[int] = None
    trajectory_details: Optional[dict] = None


class UploadResponse(BaseModel):
    status: str
    job_id: Optional[str] = None
    upload_id: str
    upload_timestamp: str
    dataset_id: str
    dataset_version: int
    schema_version: str
    session_id: Optional[str] = None
    filename: str
    rows_processed: int
    unique_users: int
    anomalies_detected: int
    columns: List[str]
    preview: List[dict]
    message: str
    mapping_logs: Optional[List[str]] = None
    warnings: Optional[List[UploadWarning]] = None
    warnings_count: int = 0
    data_quality_score: float
    capabilities: dict
    missing_features: List[str]
    quality_metrics: Optional[QualityMetrics] = None
    upload_path: Optional[str] = None
    processed_path: Optional[str] = None
    feature_path: Optional[str] = None
    details: Optional[List[dict]] = None


class DashboardStats(BaseModel):
    dataset_users: int
    total_users: int
    clusters_found: int
    best_silhouette: float
    training_anomalies: int
    anomalies: int
    anomaly_rate: float
    runtime_anomalies: int
