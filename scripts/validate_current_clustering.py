from __future__ import annotations

import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.services.inference import analyze_trajectory
from backend.app.services.model_store import ModelStore
from backend.app.services.upload import _build_feature_dataframe, _clean_dataframe


TARGET_DATASETS = {
    "full_data": "*full_data.csv",
    "missing_hr": "*missing_hr.csv",
    "missing_sleep": "*missing_sleep.csv",
    "poor_quality": "*poor_quality.csv",
}


def latest_uploads(upload_dir: Path) -> dict[str, Path]:
    resolved: dict[str, Path] = {}
    for name, suffix in TARGET_DATASETS.items():
        matches = sorted(upload_dir.glob(f"upload_*_{suffix}"))
        if not matches:
            raise FileNotFoundError(f"No uploads found for {name} using pattern {suffix}")
        resolved[name] = matches[-1]
    return resolved


def feature_frame_from_upload(csv_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict, list[dict], dict, list[str]]:
    raw_df = pd.read_csv(csv_path)
    cleaned_df, _, warnings, quality, capabilities, missing_features = _clean_dataframe(raw_df)
    feature_df = _build_feature_dataframe(cleaned_df)
    return raw_df, cleaned_df, feature_df, warnings, quality, missing_features


def label_cluster_behavior(cluster_frame: pd.DataFrame, global_frame: pd.DataFrame) -> str:
    if cluster_frame.empty:
        return "empty"

    tags: list[str] = []

    def q(column: str, value: float) -> str | None:
        if column not in global_frame or pd.isna(value):
            return None
        low = float(global_frame[column].quantile(0.33))
        high = float(global_frame[column].quantile(0.67))
        if value >= high:
            return "high"
        if value <= low:
            return "low"
        return "mid"

    steps_band = q("TotalSteps__mean", cluster_frame["TotalSteps__mean"].mean()) if "TotalSteps__mean" in cluster_frame else None
    sleep_band = q("TotalMinutesAsleep__mean", cluster_frame["TotalMinutesAsleep__mean"].mean()) if "TotalMinutesAsleep__mean" in cluster_frame else None
    hr_band = q("hr_mean__mean", cluster_frame["hr_mean__mean"].mean()) if "hr_mean__mean" in cluster_frame else None
    step_std_band = q("TotalSteps__std", cluster_frame["TotalSteps__std"].mean()) if "TotalSteps__std" in cluster_frame else None
    sleep_std_band = q("TotalMinutesAsleep__std", cluster_frame["TotalMinutesAsleep__std"].mean()) if "TotalMinutesAsleep__std" in cluster_frame else None

    if steps_band == "high":
        tags.append("high activity")
    elif steps_band == "low":
        tags.append("low activity")
    else:
        tags.append("moderate activity")

    if sleep_band == "high":
        tags.append("better sleep")
    elif sleep_band == "low":
        tags.append("reduced sleep")

    if hr_band == "high":
        tags.append("higher heart rate")
    elif hr_band == "low":
        tags.append("lower heart rate")

    if step_std_band == "high" or sleep_std_band == "high":
        tags.append("irregular pattern")
    elif step_std_band == "low" and sleep_std_band == "low":
        tags.append("stable pattern")

    return ", ".join(dict.fromkeys(tags))


def evaluate_dataset(name: str, csv_path: Path, output_dir: Path) -> dict:
    raw_df, cleaned_df, feature_df, warnings, quality, missing_features = feature_frame_from_upload(csv_path)
    if feature_df.empty:
        raise ValueError(f"No feature rows built for {csv_path.name}")

    feature_matrix = feature_df.reindex(columns=ModelStore.feature_cols, fill_value=0.0)
    assert list(feature_matrix.columns) == ModelStore.feature_cols

    X = feature_matrix.to_numpy(dtype=float)
    X_scaled = ModelStore.scaler.transform(X)
    pca_coords = ModelStore.project_pca(X_scaled)
    cluster_input = ModelStore.transform_cluster_input(X_scaled)

    raw_labels = np.asarray(ModelStore.cluster_model.predict(cluster_input))
    labels = ModelStore.normalize_cluster_labels(raw_labels)
    labels_run2 = ModelStore.normalize_cluster_labels(np.asarray(ModelStore.cluster_model.predict(cluster_input)))
    pca_run2 = ModelStore.project_pca(X_scaled)

    deterministic = bool(np.array_equal(labels, labels_run2) and np.allclose(pca_coords, pca_run2))
    counts = Counter(labels.tolist())
    imbalance = max(counts.values()) / max(len(labels), 1)
    used_clusters = len(counts)

    silhouette = None
    db_index = None
    if 1 < used_clusters < len(labels):
        silhouette = float(silhouette_score(cluster_input, labels))
        db_index = float(davies_bouldin_score(cluster_input, labels))

    max_scan_k = min(6, len(labels) - 1)
    local_k_scan: list[dict] = []
    for k in range(2, max_scan_k + 1):
        km = KMeans(n_clusters=k, random_state=ModelStore.random_state, n_init=20)
        km_labels = km.fit_predict(cluster_input)
        local_k_scan.append(
            {
                "k": k,
                "silhouette": float(silhouette_score(cluster_input, km_labels)),
                "davies_bouldin": float(davies_bouldin_score(cluster_input, km_labels)),
            }
        )

    best_local = max(local_k_scan, key=lambda row: row["silhouette"]) if local_k_scan else None

    scatter_df = pd.DataFrame(
        {
            "user_id": feature_df["user_id"].astype(str),
            "label": labels.astype(int),
            "pca_x": pca_coords[:, 0],
            "pca_y": pca_coords[:, 1],
        }
    )

    centroid_distances = []
    within_spreads = []
    for cluster_id in sorted(counts):
        cluster_points = pca_coords[labels == cluster_id]
        centroid = cluster_points.mean(axis=0)
        scatter_df.loc[scatter_df["label"] == cluster_id, "dist_to_centroid"] = np.linalg.norm(cluster_points - centroid, axis=1)
        within_spreads.append(float(np.mean(np.linalg.norm(cluster_points - centroid, axis=1))))
        centroid_distances.append((cluster_id, centroid))

    min_centroid_gap = None
    if len(centroid_distances) >= 2:
        min_gap = None
        for i in range(len(centroid_distances)):
            for j in range(i + 1, len(centroid_distances)):
                gap = float(np.linalg.norm(centroid_distances[i][1] - centroid_distances[j][1]))
                min_gap = gap if min_gap is None else min(min_gap, gap)
        min_centroid_gap = min_gap

    mean_within_spread = float(np.mean(within_spreads)) if within_spreads else None
    separation_ratio = (
        float(min_centroid_gap / max(mean_within_spread, 1e-8))
        if min_centroid_gap is not None and mean_within_spread is not None
        else None
    )

    trajectory_rows = []
    for row_index, (_, user_df) in enumerate(cleaned_df.groupby("user_id")):
        user_id = str(user_df.iloc[0]["user_id"])
        response = None
        anomaly_score = None
        is_anomaly = None
        risk_level = None
        pattern = None
        anomaly_method = "api"
        try:
            response = analyze_trajectory(user_df.to_dict(orient="records"))
        except Exception:
            anomaly_method = "dense_fallback"

        if response is not None:
            anomaly_score = float(response.anomaly_score)
            is_anomaly = bool(response.is_anomaly)
            risk_level = response.risk_level
            pattern = response.pattern
        else:
            vec_scaled = X_scaled[row_index : row_index + 1]
            if_score = float(np.clip(-ModelStore.isolation_forest.score_samples(vec_scaled)[0], 0.0, 1.0))
            dense_error = 0.0
            dense_score = 0.0
            dense_flag = False
            if ModelStore.autoencoder is not None:
                recon = ModelStore.autoencoder.predict(vec_scaled, verbose=0)
                dense_error = float(np.mean((vec_scaled - recon) ** 2))
                dense_score = float(np.clip(dense_error / max(ModelStore.ae_threshold, 1e-8), 0.0, 1.0))
                dense_flag = dense_error > ModelStore.ae_threshold
            anomaly_score = round((if_score + dense_score) / 2.0, 4)
            is_anomaly = bool((ModelStore.isolation_forest.predict(vec_scaled)[0] == -1) and dense_flag)
            risk_level = "HIGH" if anomaly_score >= 0.65 else ("MEDIUM" if anomaly_score >= 0.35 else "LOW")
            pattern = label_cluster_behavior(feature_df.loc[[row_index]], feature_df)

        trajectory_rows.append(
            {
                "user_id": user_id,
                "cluster_id": int(labels[row_index]),
                "anomaly_score": float(anomaly_score),
                "is_anomaly": bool(is_anomaly),
                "risk_level": risk_level,
                "pattern": pattern,
                "anomaly_method": anomaly_method,
            }
        )
    trajectory_df = pd.DataFrame(trajectory_rows)
    scatter_df = scatter_df.merge(trajectory_df, on=["user_id"], how="left")

    extreme_points = (
        scatter_df.assign(origin_distance=np.linalg.norm(scatter_df[["pca_x", "pca_y"]].to_numpy(), axis=1))
        .sort_values("origin_distance", ascending=False)
        .head(3)[["user_id", "label", "origin_distance", "is_anomaly", "anomaly_score", "pattern"]]
        .to_dict(orient="records")
    )

    interpretability = []
    for cluster_id in sorted(counts):
        cluster_frame = feature_df.loc[labels == cluster_id]
        interpretability.append(
            {
                "cluster": int(cluster_id),
                "size": int(counts[cluster_id]),
                "behavior": label_cluster_behavior(cluster_frame, feature_df),
                "avg_steps": round(float(cluster_frame["TotalSteps__mean"].mean()), 1) if "TotalSteps__mean" in cluster_frame else None,
                "avg_sleep": round(float(cluster_frame["TotalMinutesAsleep__mean"].mean()), 1)
                if "TotalMinutesAsleep__mean" in cluster_frame
                else None,
                "avg_hr": round(float(cluster_frame["hr_mean__mean"].mean()), 1) if "hr_mean__mean" in cluster_frame else None,
            }
        )

    if separation_ratio is None:
        visual_status = "insufficient clusters"
    elif separation_ratio >= 2.0:
        visual_status = "clear"
    elif separation_ratio >= 1.2:
        visual_status = "moderate overlap"
    else:
        visual_status = "heavy overlap"

    verdict = "Yes" if (silhouette is not None and silhouette >= 0.35 and imbalance < 0.8 and used_clusters >= 2) else "No"

    fig, ax = plt.subplots(figsize=(8, 6))
    cmap = plt.cm.get_cmap("tab10", max(used_clusters, 1))
    for idx, cluster_id in enumerate(sorted(counts)):
        cluster_points = scatter_df.loc[scatter_df["label"] == cluster_id]
        ax.scatter(
            cluster_points["pca_x"],
            cluster_points["pca_y"],
            s=70,
            alpha=0.9,
            label=f"Cluster {cluster_id} ({counts[cluster_id]})",
            color=cmap(idx),
            edgecolors="black",
            linewidths=0.5,
        )
        for _, row in cluster_points.iterrows():
            ax.annotate(row["user_id"], (row["pca_x"], row["pca_y"]), fontsize=8, alpha=0.85, xytext=(4, 3), textcoords="offset points")

    ax.set_title(f"{name} PCA Cluster Separation")
    ax.set_xlabel("PCA 1")
    ax.set_ylabel("PCA 2")
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    plot_path = output_dir / f"{name}_pca.png"
    fig.savefig(plot_path, dpi=180)
    plt.close(fig)

    scatter_df.to_csv(output_dir / f"{name}_scatter_points.csv", index=False)

    return {
        "dataset": name,
        "source_file": csv_path.name,
        "rows": int(len(raw_df)),
        "users": int(feature_df["user_id"].nunique()),
        "quality_score": quality["score"],
        "warnings_count": len(warnings),
        "missing_features": missing_features,
        "capabilities": {
            "clustering": "TotalSteps" not in missing_features,
            "anomaly_detection": all(f not in missing_features for f in ["TotalSteps", "TotalMinutesAsleep", "hr_mean"]),
        },
        "deterministic": deterministic,
        "cluster_counts": dict(sorted(counts.items())),
        "used_clusters": int(used_clusters),
        "imbalance_ratio": round(float(imbalance), 4),
        "silhouette": None if silhouette is None else round(silhouette, 4),
        "davies_bouldin": None if db_index is None else round(db_index, 4),
        "separation_ratio": None if separation_ratio is None else round(separation_ratio, 4),
        "visual_separation": visual_status,
        "best_local_k": best_local,
        "interpretability": interpretability,
        "extreme_points": extreme_points,
        "verdict": verdict,
        "plot_path": str(plot_path),
    }


def main() -> None:
    root = ROOT
    output_dir = root / "analysis_outputs" / f"clustering_validation_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    output_dir.mkdir(parents=True, exist_ok=True)

    ModelStore.load()
    uploads = latest_uploads(root / "dataset" / "uploads")

    results = [evaluate_dataset(name, path, output_dir) for name, path in uploads.items()]
    summary = {
        "generated_at": datetime.now().isoformat(),
        "model": {
            "cluster_source": ModelStore.cluster_model_source,
            "cluster_algorithm": ModelStore.cluster_algorithm,
            "cluster_input_mode": ModelStore.cluster_input_mode,
            "feature_count": len(ModelStore.feature_cols),
            "reference_best_k": ModelStore.best_k,
            "reference_silhouette": ModelStore.silhouette,
        },
        "datasets": results,
    }

    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved outputs to: {output_dir}")


if __name__ == "__main__":
    main()
