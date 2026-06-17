from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "notebooks_fixed"


COMMON_SETUP = """\
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = Path.cwd()
if not (ROOT / "src").exists():
    ROOT = Path.cwd().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.health_ml.pipeline import (
    FEATURE_COLUMNS,
    RANDOM_STATE,
    build_feature_table,
    compare_clustering_models,
    create_projection,
    detect_anomalies,
    elbow_scores,
    load_health_data,
    profile_clusters,
    q_learning_demo,
    train_kmeans,
)

sns.set_theme(style="whitegrid", context="notebook")
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)
features = build_feature_table(root=ROOT)
features.head()
"""


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


def notebook(title: str, focus: str, cells: list):
    nb = nbf.v4.new_notebook()
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    }
    nb["cells"] = [
        md(f"# {title}\n\n{focus}"),
        md("## Reproducible Setup\n\nAll notebooks use the same production helper module so preprocessing and modeling stay consistent across the project."),
        code(COMMON_SETUP),
        *cells,
    ]
    return nb


NOTEBOOKS = {
    "1_data_preprocessing.ipynb": notebook(
        "Data Preprocessing",
        "Loads wearable health data, validates schema, handles missing values, and creates a clean modeling table.",
        [
            md("## Raw Data Audit"),
            code(
                """\
data = load_health_data(ROOT)
audit = pd.DataFrame(
    {
        "table": ["activity", "sleep", "heart_rate"],
        "rows": [len(data.activity), len(data.sleep), len(data.heart_rate)],
        "columns": [data.activity.shape[1], data.sleep.shape[1], data.heart_rate.shape[1]],
        "missing_cells": [data.activity.isna().sum().sum(), data.sleep.isna().sum().sum(), data.heart_rate.isna().sum().sum()],
    }
)
audit
"""
            ),
            md("## Clean Feature Table"),
            code(
                """\
summary = features[FEATURE_COLUMNS].describe().T[["mean", "std", "min", "max"]].round(2)
features.to_csv(OUTPUT_DIR / "clean_health_features.csv", index=False)
summary
"""
            ),
            code(
                """\
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, column in zip(axes, ["TotalSteps", "TotalMinutesAsleep", "RestingHeartRate"]):
    sns.histplot(features[column], kde=True, ax=ax, color="#0f766e")
    ax.set_title(column)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "preprocessing_distributions.png", dpi=140)
plt.show()
"""
            ),
        ],
    ),
    "2_clustering_optimization.ipynb": notebook(
        "Clustering Optimization",
        "Evaluates the number of clusters using inertia and silhouette diagnostics.",
        [
            md("## Elbow Method and Silhouette Sweep"),
            code(
                """\
scores = elbow_scores(features, 2, 8)
scores.round(3)
"""
            ),
            code(
                """\
fig, ax1 = plt.subplots(figsize=(9, 5))
ax1.plot(scores["k"], scores["inertia"], marker="o", color="#0f766e", label="Inertia")
ax1.set_xlabel("Number of clusters")
ax1.set_ylabel("Inertia")
ax2 = ax1.twinx()
ax2.plot(scores["k"], scores["silhouette"], marker="s", color="#2563eb", label="Silhouette")
ax2.set_ylabel("Silhouette")
fig.suptitle("K-Means Optimization")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "elbow_silhouette.png", dpi=140)
plt.show()
best_k = int(scores.loc[scores["silhouette"].idxmax(), "k"])
print(f"Recommended k by silhouette: {best_k}")
"""
            ),
        ],
    ),
    "2_fixed_feature_extraction.ipynb": notebook(
        "Fixed Feature Extraction",
        "Builds robust daily features from activity, sleep, and heart-rate tables.",
        [
            md("## Engineered Features"),
            code(
                """\
feature_quality = pd.DataFrame(
    {
        "feature": FEATURE_COLUMNS,
        "missing_rate": [features[col].isna().mean() for col in FEATURE_COLUMNS],
        "unique_values": [features[col].nunique() for col in FEATURE_COLUMNS],
    }
)
feature_quality
"""
            ),
            code(
                """\
corr = features[FEATURE_COLUMNS].corr()
plt.figure(figsize=(11, 8))
sns.heatmap(corr, cmap="vlag", center=0, square=True)
plt.title("Feature Correlation Matrix")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "feature_correlation_matrix.png", dpi=140)
plt.show()
"""
            ),
        ],
    ),
    "2_trajectory_feature_extraction.ipynb": notebook(
        "Trajectory Feature Extraction",
        "Aggregates user-level trajectories and exposes behavioral trend features.",
        [
            md("## User Trajectory Profiles"),
            code(
                """\
trajectory = (
    features.sort_values(["Id", "date"])
    .groupby("Id")
    .agg(
        avg_steps=("TotalSteps", "mean"),
        avg_sleep=("TotalMinutesAsleep", "mean"),
        avg_hr=("RestingHeartRate", "mean"),
        step_volatility=("TotalSteps", "std"),
        sleep_volatility=("TotalMinutesAsleep", "std"),
        observation_days=("date", "nunique"),
    )
    .reset_index()
)
trajectory.to_csv(OUTPUT_DIR / "user_trajectory_features.csv", index=False)
trajectory.head()
"""
            ),
            code(
                """\
plt.figure(figsize=(8, 5))
sns.scatterplot(data=trajectory, x="avg_steps", y="avg_sleep", size="step_volatility", hue="avg_hr", palette="viridis")
plt.title("User Trajectory Map")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "trajectory_feature_map.png", dpi=140)
plt.show()
"""
            ),
        ],
    ),
    "3_clustering_models.ipynb": notebook(
        "Clustering Models",
        "Trains and compares K-Means, Gaussian Mixture Models, DBSCAN, and hierarchical clustering.",
        [
            md("## Model Comparison"),
            code(
                """\
comparison, labels = compare_clustering_models(features, n_clusters=3)
comparison.round(3)
"""
            ),
            code(
                """\
projection = create_projection(features)
fig, axes = plt.subplots(2, 2, figsize=(13, 10))
for ax, (name, values) in zip(axes.ravel(), labels.items()):
    sns.scatterplot(x=projection["PC1"], y=projection["PC2"], hue=values.astype(str), ax=ax, palette="Set2", s=35, linewidth=0)
    ax.set_title(name)
    ax.legend(title="cluster", loc="best")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "clustering_model_comparison.png", dpi=140)
plt.show()
"""
            ),
        ],
    ),
    "3_fixed_clustering_hyperparams.ipynb": notebook(
        "Fixed Clustering Hyperparameters",
        "Uses reproducible seeds, explicit K-Means restarts, scaling, and held-out diagnostics.",
        [
            md("## Reproducible Pipeline"),
            code(
                """\
model, labeled, metrics = train_kmeans(features, n_clusters=3)
pd.DataFrame([metrics]).round(3)
"""
            ),
            code(
                """\
profiles = profile_clusters(labeled)
profiles.to_csv(OUTPUT_DIR / "cluster_profiles.csv", index=False)
profiles
"""
            ),
        ],
    ),
    "3_silhouette_analysis.ipynb": notebook(
        "Silhouette Analysis",
        "Inspects cluster quality across candidate K values.",
        [
            md("## Silhouette Scores"),
            code(
                """\
scores = elbow_scores(features, 2, 8)
scores[["k", "silhouette"]].sort_values("silhouette", ascending=False).round(3)
"""
            ),
            code(
                """\
plt.figure(figsize=(8, 5))
sns.barplot(data=scores, x="k", y="silhouette", color="#2563eb")
plt.title("Silhouette by Cluster Count")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "silhouette_by_k.png", dpi=140)
plt.show()
"""
            ),
        ],
    ),
    "4_anomaly_detection.ipynb": notebook(
        "Anomaly Detection",
        "Detects unusual daily health patterns with Isolation Forest and interpretable scores.",
        [
            md("## Isolation Forest Results"),
            code(
                """\
anomalies, anomaly_metrics = detect_anomalies(features)
pd.DataFrame([anomaly_metrics]).round(4)
"""
            ),
            code(
                """\
projection = create_projection(features)
projection["anomaly"] = anomalies["anomaly"]
plt.figure(figsize=(9, 6))
sns.scatterplot(data=projection, x="PC1", y="PC2", hue="anomaly", palette={"Normal": "#14b8a6", "Anomaly": "#e11d48"})
plt.title("Anomaly Detection in PCA Space")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "anomaly_pca_map.png", dpi=140)
plt.show()
anomalies.sort_values("anomaly_score").head(10)
"""
            ),
        ],
    ),
    "4_fixed_anomaly_detection.ipynb": notebook(
        "Fixed Anomaly Detection",
        "Runs anomaly detection with scaling, deterministic contamination, and score export.",
        [
            code(
                """\
anomalies, metrics = detect_anomalies(features, contamination=0.06)
anomalies.to_csv(OUTPUT_DIR / "anomaly_scores.csv", index=False)
print(metrics)
anomalies["anomaly"].value_counts(normalize=True).rename("rate")
"""
            ),
            code(
                """\
plt.figure(figsize=(8, 4))
sns.histplot(anomalies["anomaly_score"], bins=35, color="#0f766e")
plt.title("Isolation Forest Decision Scores")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "anomaly_score_distribution.png", dpi=140)
plt.show()
"""
            ),
        ],
    ),
    "5_model_evaluation.ipynb": notebook(
        "Model Evaluation",
        "Collects unsupervised metrics and profile summaries for model selection.",
        [
            code(
                """\
comparison, _ = compare_clustering_models(features, n_clusters=3)
_, labeled, kmeans_metrics = train_kmeans(features, n_clusters=3)
evaluation = comparison.assign(
    production_note=lambda df: df["model"].map({
        "K-Means": "Fast baseline with stable cluster centers",
        "GMM": "Soft probabilistic assignment",
        "DBSCAN": "Noise-aware density grouping",
        "Hierarchical": "Tree-based cluster structure",
    })
)
evaluation.round(3)
"""
            ),
            code(
                """\
profile_clusters(labeled)
"""
            ),
        ],
    ),
    "6_production_fixes.ipynb": notebook(
        "Production Fixes",
        "Validates reproducibility, exportable artifacts, and clean output contracts.",
        [
            code(
                """\
required = {"Id", "date", *FEATURE_COLUMNS}
missing = required.difference(features.columns)
assert not missing, f"Missing required columns: {missing}"
assert features[FEATURE_COLUMNS].notna().all().all()
_, labeled, metrics = train_kmeans(features)
labeled.to_csv(OUTPUT_DIR / "production_labeled_features.csv", index=False)
print("Validated production feature contract.")
pd.DataFrame([metrics]).round(3)
"""
            ),
            code(
                """\
artifacts = sorted(path.name for path in OUTPUT_DIR.glob("*"))
pd.DataFrame({"artifact": artifacts})
"""
            ),
        ],
    ),
    "7_validation_framework.ipynb": notebook(
        "Validation Framework",
        "Runs end-to-end checks for data loading, preprocessing, modeling, and dashboard-ready outputs.",
        [
            code(
                """\
checks = []
checks.append(("feature_rows", len(features) > 0))
checks.append(("no_missing_model_features", features[FEATURE_COLUMNS].notna().all().all()))
_, labeled, metrics = train_kmeans(features)
checks.append(("valid_silhouette", metrics["silhouette"] > -1))
anomalies, anomaly_metrics = detect_anomalies(features)
checks.append(("anomaly_rate_in_range", 0 < anomaly_metrics["anomaly_rate"] < 0.2))
rl = q_learning_demo()
checks.append(("rl_rewards_generated", len(rl) == 220 and rl["reward"].notna().all()))
validation = pd.DataFrame(checks, columns=["check", "passed"])
assert validation["passed"].all(), validation
validation
"""
            ),
            code(
                """\
print("All notebook validation checks passed.")
"""
            ),
        ],
    ),
}


def main() -> None:
    TARGET.mkdir(exist_ok=True)
    for name, nb in NOTEBOOKS.items():
        nbf.write(nb, TARGET / name)
    print(f"Wrote {len(NOTEBOOKS)} notebooks to {TARGET}")


if __name__ == "__main__":
    main()

