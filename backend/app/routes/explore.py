from fastapi import APIRouter, HTTPException, Query
from fastapi.concurrency import run_in_threadpool
import numpy as np
import pandas as pd
from typing import Dict, Any, List
from functools import lru_cache

from backend.app.services.logger import get_logger
from src.health_ml.pipeline import (
    build_feature_table,
    create_projection,
    train_kmeans,
    elbow_scores,
    compare_clustering_models,
    feature_matrix,
    profile_clusters,
    detect_anomalies,
    RANDOM_STATE,
    FEATURE_COLUMNS
)
from sklearn.mixture import GaussianMixture
from scipy.cluster.hierarchy import linkage

router = APIRouter()
log = get_logger(__name__)

@lru_cache(maxsize=1)
def _load_base_data():
    features = build_feature_table()
    projection = create_projection(features)
    _, x_scaled = feature_matrix(features)
    return features, projection, x_scaled

# ... [Keep previous endpoints unchanged: kmeans, gmm, dbscan, hierarchical, rl]

@router.get("/kmeans", tags=["explore"])
async def get_kmeans_explore(n_clusters: int = Query(3, ge=2, le=8)):
    try:
        def compute():
            features, projection, _ = _load_base_data()
            model, labeled, metrics = train_kmeans(features, n_clusters=n_clusters)
            elbow_df = elbow_scores(features, k_min=2, k_max=8)
            
            proj_w_labels = projection.copy()
            proj_w_labels['cluster'] = labeled['cluster']
            centroids = proj_w_labels.groupby('cluster')[['PC1', 'PC2']].mean().reset_index()

            return {
                "scatter": {
                    "x": projection["PC1"].tolist(),
                    "y": projection["PC2"].tolist(),
                    "cluster": labeled["cluster"].tolist(),
                    "ids": projection["Id"].tolist()
                },
                "centroids": {
                    "x": centroids["PC1"].tolist(),
                    "y": centroids["PC2"].tolist(),
                    "cluster": centroids["cluster"].tolist()
                },
                "elbow": {
                    "k": elbow_df["k"].tolist(),
                    "inertia": elbow_df["inertia"].tolist()
                },
                "metrics": metrics
            }
        return await run_in_threadpool(compute)
    except Exception as e:
        log.exception("Error in kmeans explore")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/gmm", tags=["explore"])
async def get_gmm_explore(n_components: int = Query(3, ge=2, le=8)):
    try:
        def compute():
            features, projection, x_scaled = _load_base_data()
            pca_coords = projection[["PC1", "PC2"]].values
            
            gmm_full = GaussianMixture(n_components=n_components, random_state=RANDOM_STATE)
            labels_full = gmm_full.fit_predict(x_scaled)
            log_likelihood = gmm_full.score(x_scaled) * len(features)
            
            gmm_2d = GaussianMixture(n_components=n_components, random_state=RANDOM_STATE)
            gmm_2d.fit(pca_coords)
            
            x_min, x_max = float(pca_coords[:, 0].min() - 1), float(pca_coords[:, 0].max() + 1)
            y_min, y_max = float(pca_coords[:, 1].min() - 1), float(pca_coords[:, 1].max() + 1)
            xx, yy = np.meshgrid(np.linspace(x_min, x_max, 50), np.linspace(y_min, y_max, 50))
            
            Z = -gmm_2d.score_samples(np.c_[xx.ravel(), yy.ravel()])
            Z = Z.reshape(xx.shape)

            return {
                "scatter": {
                    "x": projection["PC1"].tolist(),
                    "y": projection["PC2"].tolist(),
                    "cluster": labels_full.tolist(),
                },
                "contours": {
                    "x": np.linspace(x_min, x_max, 50).tolist(),
                    "y": np.linspace(y_min, y_max, 50).tolist(),
                    "z": Z.tolist()
                },
                "metrics": {
                    "log_likelihood": float(log_likelihood),
                    "aic": float(gmm_full.aic(x_scaled)),
                    "bic": float(gmm_full.bic(x_scaled))
                }
            }
        return await run_in_threadpool(compute)
    except Exception as e:
        log.exception("Error in gmm explore")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/dbscan", tags=["explore"])
async def get_dbscan_explore(eps: float = Query(1.45, ge=0.1, le=5.0), min_samples: int = Query(6, ge=2, le=20)):
    try:
        def compute():
            from sklearn.cluster import DBSCAN
            from sklearn.metrics import silhouette_score
            features, projection, x_scaled = _load_base_data()
            
            dbscan = DBSCAN(eps=eps, min_samples=min_samples)
            labels = dbscan.fit_predict(x_scaled)
            
            n_clusters_ = len(set(labels)) - (1 if -1 in labels else 0)
            
            silhouette = None
            if n_clusters_ > 1:
                silhouette = float(silhouette_score(x_scaled, labels))
                
            return {
                "scatter": {
                    "x": projection["PC1"].tolist(),
                    "y": projection["PC2"].tolist(),
                    "cluster": labels.tolist(),
                },
                "metrics": {
                    "clusters": int(n_clusters_),
                    "noise_points": int(sum(labels == -1)),
                    "silhouette": silhouette
                }
            }
        return await run_in_threadpool(compute)
    except Exception as e:
        log.exception("Error in dbscan explore")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/hierarchical", tags=["explore"])
async def get_hierarchical_explore(linkage_method: str = Query('ward'), n_clusters: int = Query(3, ge=2, le=8)):
    try:
        def compute():
            from scipy.cluster.hierarchy import dendrogram, fcluster
            from sklearn.metrics import silhouette_score, davies_bouldin_score
            features, projection, x_scaled = _load_base_data()
            sample_size = min(150, len(features))
            sample_features = features.head(sample_size)
            _, sample_x_scaled = feature_matrix(sample_features)
            
            Z = linkage(sample_x_scaled, method=linkage_method)
            dendro = dendrogram(Z, no_plot=True)
            
            Z_full = linkage(x_scaled, method=linkage_method)
            labels = fcluster(Z_full, t=n_clusters, criterion='maxclust')
            
            silhouette = float(silhouette_score(x_scaled, labels)) if len(set(labels)) > 1 else None
            davies = float(davies_bouldin_score(x_scaled, labels)) if len(set(labels)) > 1 else None

            return {
                "scatter": {
                    "x": projection["PC1"].tolist(),
                    "y": projection["PC2"].tolist(),
                    "cluster": labels.tolist(),
                },
                "dendrogram": {
                    "icoord": dendro['icoord'],
                    "dcoord": dendro['dcoord'],
                    "color_list": dendro['color_list']
                },
                "metrics": {
                    "silhouette": silhouette,
                    "davies_bouldin": davies
                }
            }
        return await run_in_threadpool(compute)
    except Exception as e:
        log.exception("Error in hierarchical explore")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/rl", tags=["explore"])
async def get_rl_explore(episodes: int = Query(220, ge=10, le=1000)):
    try:
        def compute():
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
            
            df = pd.DataFrame(rows)
            return {
                "progress": {
                    "episode": df["episode"].tolist(),
                    "reward": df["reward"].tolist(),
                    "rolling_reward": df["rolling_reward"].tolist()
                },
                "q_table": q.tolist()
            }
        return await run_in_threadpool(compute)
    except Exception as e:
        log.exception("Error in rl explore")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/insights", tags=["explore"])
async def get_insights():
    try:
        def compute():
            features, _, _ = _load_base_data()
            
            # 1. Dataset Stats
            num_samples = len(features)
            num_features = len(FEATURE_COLUMNS)
            
            # 2. Cluster Profiles (K=3 baseline)
            model, labeled, _ = train_kmeans(features, n_clusters=3)
            summary_df = profile_clusters(labeled)
            
            # Calculate global means
            global_means = features[FEATURE_COLUMNS].mean()
            
            # Generate Interpretations
            interpretations = []
            for _, row in summary_df.iterrows():
                cluster_id = int(row['cluster'])
                members = int(row['members'])
                
                # Compare features to global means
                deviations = []
                for col in FEATURE_COLUMNS:
                    c_mean = row[col]
                    g_mean = global_means[col]
                    # avoid division by zero
                    if g_mean == 0:
                        continue
                    pct_diff = ((c_mean - g_mean) / g_mean) * 100
                    
                    if abs(pct_diff) > 15: # threshold for significance
                        deviations.append({
                            "feature": col,
                            "pct_diff": float(pct_diff),
                            "direction": "High" if pct_diff > 0 else "Low"
                        })
                
                # Sort deviations by magnitude to find defining features
                deviations.sort(key=lambda x: abs(x['pct_diff']), reverse=True)
                top_deviations = deviations[:3]
                
                # Dynamically construct label based on top deviations
                label = "Average/Mixed Profile"
                if len(top_deviations) > 0:
                    top_feature = top_deviations[0]
                    if top_feature['feature'] in ['TotalSteps', 'VeryActiveMinutes', 'ActiveMinutes'] and top_feature['direction'] == 'High':
                        label = "Highly Active Segment"
                    elif top_feature['feature'] in ['SedentaryMinutes'] and top_feature['direction'] == 'High':
                        label = "Sedentary Segment"
                    elif top_feature['feature'] in ['TotalMinutesAsleep'] and top_feature['direction'] == 'High':
                        label = "High Sleep/Rest Segment"
                    elif top_feature['feature'] in ['RestingHeartRate'] and top_feature['direction'] == 'High':
                        label = "Elevated Heart Rate Segment"
                
                interpretations.append({
                    "cluster_id": cluster_id,
                    "members": members,
                    "percentage": round((members / num_samples) * 100, 1),
                    "label": label,
                    "key_features": top_deviations
                })
                
            # 3. Fault Tolerance
            scored, anomaly_metrics = detect_anomalies(features)
            
            return {
                "dataset": {
                    "samples": num_samples,
                    "features": num_features,
                    "preprocessing": ["StandardScaler (Mean=0, Var=1)", "Median Imputation for Nulls", "PCA Dimensionality Reduction"]
                },
                "interpretations": interpretations,
                "anomalies": {
                    "anomaly_rate": float(anomaly_metrics['anomaly_rate']),
                    "total_anomalies": int(len(scored[scored['anomaly'] == 'Anomaly']))
                }
            }
            
        return await run_in_threadpool(compute)
    except Exception as e:
        log.exception("Error in insights explore")
        raise HTTPException(status_code=500, detail=str(e))
