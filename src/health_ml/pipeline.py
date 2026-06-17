"""Production-oriented data and modeling helpers for health trajectory analysis."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
FEATURE_COLUMNS = [
    "TotalSteps",
    "TotalDistance",
    "Calories",
    "VeryActiveMinutes",
    "FairlyActiveMinutes",
    "LightlyActiveMinutes",
    "SedentaryMinutes",
    "TotalMinutesAsleep",
    "TotalTimeInBed",
    "SleepEfficiency",
    "RestingHeartRate",
    "ActiveMinutes",
    "ActivityBalance",
]


@dataclass(frozen=True)
class HealthData:
    activity: pd.DataFrame
    sleep: pd.DataFrame
    heart_rate: pd.DataFrame


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _dataset_dir(root: Path | None = None) -> Path:
    root = root or _project_root()
    data_dir = root / "data"
    legacy_dir = root / "dataset"
    return data_dir if (data_dir / "dailyActivity_merged.csv").exists() else legacy_dir


def _simulate_health_data(n_users: int = 48, days: int = 30) -> HealthData:
    rng = np.random.default_rng(RANDOM_STATE)
    dates = pd.date_range("2016-03-12", periods=days, freq="D")
    profiles = {
        "active": (13000, 2850, 430, 58),
        "balanced": (8500, 2350, 405, 63),
        "sedentary": (4200, 1900, 375, 72),
    }
    activity_rows: list[dict[str, object]] = []
    sleep_rows: list[dict[str, object]] = []
    heart_rows: list[dict[str, object]] = []

    for user_idx in range(n_users):
        profile = list(profiles)[user_idx % len(profiles)]
        steps_mu, calories_mu, sleep_mu, hr_mu = profiles[profile]
        user_id = f"user_{user_idx:03d}"
        for date in dates:
            steps = max(500, int(rng.normal(steps_mu, steps_mu * 0.18)))
            total_distance = steps * rng.normal(0.00078, 0.00004)
            very_active = max(0, int(rng.normal(steps / 220, 8)))
            fairly_active = max(0, int(rng.normal(steps / 390, 6)))
            light_active = max(15, int(rng.normal(steps / 115, 14)))
            sedentary = int(np.clip(1440 - very_active - fairly_active - light_active - rng.normal(sleep_mu, 28), 520, 1220))
            asleep = int(np.clip(rng.normal(sleep_mu, 36), 260, 560))
            in_bed = asleep + int(rng.integers(12, 45))
            activity_rows.append(
                {
                    "Id": user_id,
                    "ActivityDate": date.strftime("%m/%d/%Y"),
                    "TotalSteps": steps,
                    "TotalDistance": round(total_distance, 2),
                    "Calories": int(rng.normal(calories_mu, 180)),
                    "VeryActiveMinutes": very_active,
                    "FairlyActiveMinutes": fairly_active,
                    "LightlyActiveMinutes": light_active,
                    "SedentaryMinutes": sedentary,
                }
            )
            sleep_rows.append(
                {
                    "Id": user_id,
                    "SleepDay": date.strftime("%m/%d/%Y 12:00:00 AM"),
                    "TotalSleepRecords": 1,
                    "TotalMinutesAsleep": asleep,
                    "TotalTimeInBed": in_bed,
                }
            )
            heart_rows.append(
                {
                    "Id": user_id,
                    "Time": date.strftime("%m/%d/%Y 12:00:00 AM"),
                    "Value": int(np.clip(rng.normal(hr_mu, 5), 45, 95)),
                }
            )

    return HealthData(pd.DataFrame(activity_rows), pd.DataFrame(sleep_rows), pd.DataFrame(heart_rows))


def load_health_data(root: Path | str | None = None) -> HealthData:
    """Load local health CSVs, falling back to a deterministic realistic simulation."""
    root_path = Path(root) if root else _project_root()
    data_dir = _dataset_dir(root_path)
    try:
        activity = pd.read_csv(data_dir / "dailyActivity_merged.csv")
        sleep = pd.read_csv(data_dir / "sleepDay_merged.csv")
        heart = pd.read_csv(data_dir / "heartrate_seconds_merged.csv")
    except FileNotFoundError:
        return _simulate_health_data()
    return HealthData(activity=activity, sleep=sleep, heart_rate=heart)


def build_feature_table(data: HealthData | None = None, root: Path | str | None = None) -> pd.DataFrame:
    data = data or load_health_data(root)
    activity = data.activity.copy()
    sleep = data.sleep.copy()
    heart = data.heart_rate.copy()

    activity["date"] = pd.to_datetime(activity["ActivityDate"], format="%m/%d/%Y", errors="coerce").dt.date
    sleep["date"] = pd.to_datetime(sleep["SleepDay"], format="%m/%d/%Y %I:%M:%S %p", errors="coerce").dt.date
    heart["date"] = pd.to_datetime(heart["Time"], format="%m/%d/%Y %I:%M:%S %p", errors="coerce").dt.date

    activity = activity.dropna(subset=["Id", "date"])
    sleep = sleep.dropna(subset=["Id", "date"])
    heart = heart.dropna(subset=["Id", "date"])

    daily_sleep = sleep.groupby(["Id", "date"], as_index=False).agg(
        TotalSleepRecords=("TotalSleepRecords", "mean"),
        TotalMinutesAsleep=("TotalMinutesAsleep", "mean"),
        TotalTimeInBed=("TotalTimeInBed", "mean"),
    )
    daily_hr = heart.groupby(["Id", "date"], as_index=False).agg(RestingHeartRate=("Value", "mean"))

    features = activity.merge(daily_sleep, on=["Id", "date"], how="left").merge(daily_hr, on=["Id", "date"], how="left")
    numeric_columns = [column for column in FEATURE_COLUMNS if column in features.columns]
    for column in numeric_columns:
        features[column] = pd.to_numeric(features[column], errors="coerce")

    features["TotalMinutesAsleep"] = features["TotalMinutesAsleep"].fillna(features["TotalMinutesAsleep"].median())
    features["TotalTimeInBed"] = features["TotalTimeInBed"].fillna(features["TotalTimeInBed"].median())
    features["RestingHeartRate"] = features["RestingHeartRate"].fillna(features["RestingHeartRate"].median())
    features["SleepEfficiency"] = features["TotalMinutesAsleep"] / features["TotalTimeInBed"].replace(0, np.nan)
    features["ActiveMinutes"] = (
        features["VeryActiveMinutes"] + features["FairlyActiveMinutes"] + features["LightlyActiveMinutes"]
    )
    features["ActivityBalance"] = features["ActiveMinutes"] / (features["SedentaryMinutes"] + 1)

    for column in FEATURE_COLUMNS:
        features[column] = pd.to_numeric(features[column], errors="coerce")
        features[column] = features[column].fillna(features[column].median())

    features["date"] = pd.to_datetime(features["date"])
    return features[["Id", "date", *FEATURE_COLUMNS]].sort_values(["Id", "date"]).reset_index(drop=True)


def feature_matrix(features: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    x = features[FEATURE_COLUMNS].copy()
    scaler = StandardScaler()
    return x, scaler.fit_transform(x)


def create_projection(features: pd.DataFrame) -> pd.DataFrame:
    _, x_scaled = feature_matrix(features)
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(x_scaled)
    projected = features[["Id", "date"]].copy()
    projected["PC1"] = coords[:, 0]
    projected["PC2"] = coords[:, 1]
    projected["ExplainedVariancePC1"] = pca.explained_variance_ratio_[0]
    projected["ExplainedVariancePC2"] = pca.explained_variance_ratio_[1]
    return projected


def train_kmeans(features: pd.DataFrame, n_clusters: int = 3) -> tuple[Pipeline, pd.DataFrame, dict[str, float]]:
    x = features[FEATURE_COLUMNS]
    x_train, x_test = train_test_split(x, test_size=0.25, random_state=RANDOM_STATE)
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clusterer", KMeans(n_clusters=n_clusters, n_init=20, random_state=RANDOM_STATE)),
        ]
    )
    model.fit(x_train)
    labels = model.predict(x)
    x_scaled = model.named_steps["scaler"].transform(x)
    metrics = {
        "silhouette": float(silhouette_score(x_scaled, labels)),
        "calinski_harabasz": float(calinski_harabasz_score(x_scaled, labels)),
        "davies_bouldin": float(davies_bouldin_score(x_scaled, labels)),
        "holdout_inertia": float(model.named_steps["clusterer"].score(model.named_steps["scaler"].transform(x_test)) * -1),
    }
    labeled = features.copy()
    labeled["cluster"] = labels.astype(str)
    return model, labeled, metrics


def elbow_scores(features: pd.DataFrame, k_min: int = 2, k_max: int = 8) -> pd.DataFrame:
    _, x_scaled = feature_matrix(features)
    rows = []
    for k in range(k_min, k_max + 1):
        labels = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE).fit_predict(x_scaled)
        rows.append(
            {
                "k": k,
                "inertia": KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE).fit(x_scaled).inertia_,
                "silhouette": silhouette_score(x_scaled, labels),
            }
        )
    return pd.DataFrame(rows)


def compare_clustering_models(features: pd.DataFrame, n_clusters: int = 3) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    _, x_scaled = feature_matrix(features)
    model_labels = {
        "K-Means": KMeans(n_clusters=n_clusters, n_init=20, random_state=RANDOM_STATE).fit_predict(x_scaled),
        "GMM": GaussianMixture(n_components=n_clusters, random_state=RANDOM_STATE).fit_predict(x_scaled),
        "DBSCAN": DBSCAN(eps=1.45, min_samples=6).fit_predict(x_scaled),
        "Hierarchical": AgglomerativeClustering(n_clusters=n_clusters, metric="euclidean", linkage="ward").fit_predict(x_scaled),
    }
    rows = []
    for model_name, labels in model_labels.items():
        unique_labels = set(labels)
        valid = len(unique_labels - {-1}) >= 2
        rows.append(
            {
                "model": model_name,
                "clusters": len(unique_labels),
                "silhouette": silhouette_score(x_scaled, labels) if valid else np.nan,
                "davies_bouldin": davies_bouldin_score(x_scaled, labels) if valid else np.nan,
            }
        )
    return pd.DataFrame(rows), model_labels


def profile_clusters(labeled: pd.DataFrame) -> pd.DataFrame:
    summary = labeled.groupby("cluster")[FEATURE_COLUMNS].mean().round(2)
    summary["members"] = labeled.groupby("cluster").size()
    return summary.reset_index()


def detect_anomalies(features: pd.DataFrame, contamination: float = 0.06) -> tuple[pd.DataFrame, dict[str, float]]:
    x = features[FEATURE_COLUMNS]
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("detector", IsolationForest(contamination=contamination, random_state=RANDOM_STATE)),
        ]
    )
    labels = model.fit_predict(x)
    scored = features.copy()
    scored["anomaly"] = np.where(labels == -1, "Anomaly", "Normal")
    scored["anomaly_score"] = model.named_steps["detector"].decision_function(model.named_steps["scaler"].transform(x))
    metrics = {
        "anomaly_rate": float((scored["anomaly"] == "Anomaly").mean()),
        "mean_score": float(scored["anomaly_score"].mean()),
    }
    return scored, metrics


def q_learning_demo(episodes: int = 220) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_STATE)
    q = np.zeros((3, 3))
    alpha, gamma, epsilon = 0.18, 0.88, 0.22
    rows = []
    for episode in range(episodes):
        state = int(rng.integers(0, 3))
        total_reward = 0.0
        for _ in range(12):
            action = int(rng.integers(0, 3)) if rng.random() < epsilon else int(np.argmax(q[state]))
            reward = [[0.4, 0.8, 1.1], [0.6, 1.2, 0.7], [1.0, 0.5, 0.3]][state][action] + rng.normal(0, 0.08)
            next_state = min(2, max(0, state + action - 1))
            q[state, action] += alpha * (reward + gamma * np.max(q[next_state]) - q[state, action])
            state = next_state
            total_reward += reward
        rows.append({"episode": episode + 1, "reward": total_reward, "rolling_reward": np.mean([r["reward"] for r in rows[-24:]] + [total_reward])})
    return pd.DataFrame(rows)
