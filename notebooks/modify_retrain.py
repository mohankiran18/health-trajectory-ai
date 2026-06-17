import re
from pathlib import Path

file_path = Path("d:/LPU 2026/UNSUPERVISED/health-trajectory-ai/health-trajectory-ai/notebooks/retrain_realworld_pipeline.py")
content = file_path.read_text(encoding="utf-8")

# 1. Add feature filtering to main() and modify X_train fetching
main_replacement = """
def select_features(features_df, threshold=0.9):
    import numpy as np
    corr = features_df[FEATURE_COLS].corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = [col for col in upper.columns if any(upper[col] > threshold)]
    kept_cols = [col for col in FEATURE_COLS if col not in to_drop]
    return features_df.drop(columns=to_drop), kept_cols

def score_cluster_partition(X: np.ndarray, labels: np.ndarray) -> dict | None:
    valid = labels != -1
    unique = np.unique(labels[valid])
    if valid.sum() < 10 or len(unique) < 2:
        return None
    X_eval = X[valid]
    labels_eval = labels[valid]
    return {
        "Silhouette ↑": float(silhouette_score(X_eval, labels_eval)),
        "Davies-Bouldin ↓": float(davies_bouldin_score(X_eval, labels_eval)),
        "Calinski-Harabasz ↑": float(calinski_harabasz_score(X_eval, labels_eval)),
        "Noise Rate": float((labels == -1).mean()),
        "Clusters": int(len(unique)),
    }

def evaluate_clustering(X_train_scaled: np.ndarray, X_val_scaled: np.ndarray) -> tuple[pd.DataFrame, dict, PCA]:
    results, models = [], []
    
    for n in range(2, min(8, X_train_scaled.shape[1])):
        pca = PCA(n_components=n, random_state=RANDOM_STATE)
        X_train_pca = pca.fit_transform(X_train_scaled)
        X_val_pca = pca.transform(X_val_scaled)
        
        # Outlier removal using Isolation Forest
        iso = IsolationForest(contamination=0.05, random_state=RANDOM_STATE)
        train_mask = iso.fit_predict(X_train_pca) == 1
        X_train_clean = X_train_pca[train_mask]
        
        val_mask = iso.predict(X_val_pca) == 1
        X_val_clean = X_val_pca[val_mask]
        
        for k in CLUSTER_K_RANGE:
            # KMeans
            km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=20)
            km.fit(X_train_clean)
            km_labels = km.predict(X_val_clean)
            km_scores = score_cluster_partition(X_val_clean, km_labels)
            if km_scores:
                results.append({
                    "Algorithm": f"KMeans(k={k},pca={n})",
                    "deployable": True,
                    "model_family": "kmeans",
                    "k": k,
                    "pca_components": n,
                    "explained_variance": float(sum(pca.explained_variance_ratio_)),
                    **km_scores
                })
                models.append(("kmeans", k, n, pca))
            
            # GMM
            gmm = GaussianMixture(n_components=k, covariance_type="full", random_state=RANDOM_STATE)
            gmm.fit(X_train_clean)
            gmm_labels = gmm.predict(X_val_clean)
            gmm_scores = score_cluster_partition(X_val_clean, gmm_labels)
            if gmm_scores:
                results.append({
                    "Algorithm": f"GMM(k={k},pca={n})",
                    "deployable": True,
                    "model_family": "gmm",
                    "k": k,
                    "pca_components": n,
                    "explained_variance": float(sum(pca.explained_variance_ratio_)),
                    **gmm_scores
                })
                models.append(("gmm", k, n, pca))

    eval_df = pd.DataFrame(results).sort_values(
        by=["deployable", "Silhouette ↑", "Davies-Bouldin ↓", "Calinski-Harabasz ↑"],
        ascending=[False, False, True, False],
    )
    best = eval_df.iloc[0].to_dict()
    best_tuple = [m for m in models if m[0] == best["model_family"] and m[1] == best["k"] and m[2] == best["pca_components"]][0]
    return eval_df, best, best_tuple[3]
"""

# Replace evaluate_clustering and score_cluster_partition
# Use regex to find score_cluster_partition and evaluate_clustering
import re
content = re.sub(
    r"def score_cluster_partition.*?(?=def build_autoencoder)", 
    main_replacement, 
    content, 
    flags=re.DOTALL
)

# 2. Add KEEP_COLS usage logic to make_split
content = content.replace(
    'X = features[FEATURE_COLS].to_numpy(dtype=float)',
    'X = features[kept_cols].to_numpy(dtype=float)'
)
content = content.replace(
    'def make_split(features: pd.DataFrame) -> SplitData:',
    'def make_split(features: pd.DataFrame, kept_cols: list) -> SplitData:'
)

# 3. Add to inject_feature_anomalies
content = content.replace(
    'df = pd.DataFrame(X_raw, columns=FEATURE_COLS)',
    'df = pd.DataFrame(X_raw, columns=kept_cols)'
)
content = content.replace(
    'def inject_feature_anomalies(X_raw: np.ndarray) -> np.ndarray:',
    'def inject_feature_anomalies(X_raw: np.ndarray, kept_cols: list) -> np.ndarray:'
)
content = content.replace(
    'return out[FEATURE_COLS].to_numpy(dtype=float)',
    'return out[kept_cols].to_numpy(dtype=float)'
)

# 4. evaluate_anomaly_methods needs kept_cols
content = content.replace(
    'def evaluate_anomaly_methods(',
    'def evaluate_anomaly_methods(\n    kept_cols: list,'
)
content = content.replace(
    'X_anom_scaled = scaler.transform(inject_feature_anomalies(X_test_raw))',
    'X_anom_scaled = scaler.transform(inject_feature_anomalies(X_test_raw, kept_cols))'
)

# 5. fit_selected_cluster_model using PCA space
# The clustering model must be fit on X_train_pca!
content = content.replace(
    'def fit_selected_cluster_model(best_cluster: dict, X_train_scaled: np.ndarray):',
    'def fit_selected_cluster_model(best_cluster: dict, X_train_scaled: np.ndarray, pca: PCA):'
)
content = content.replace(
    'model.fit(X_train_scaled)',
    'X_train_pca = pca.transform(X_train_scaled)\n    iso = IsolationForest(contamination=0.05, random_state=RANDOM_STATE)\n    train_mask = iso.fit_predict(X_train_pca) == 1\n    X_train_clean = X_train_pca[train_mask]\n    model.fit(X_train_clean)'
)

# 6. assign_cluster_labels using PCA space
content = content.replace(
    'def assign_cluster_labels(model, X_scaled: np.ndarray) -> np.ndarray:',
    'def assign_cluster_labels(model, X_scaled: np.ndarray, pca: PCA) -> np.ndarray:'
)
content = content.replace(
    'labels = model.predict(X_scaled)',
    'labels = model.predict(pca.transform(X_scaled))'
)

# 7. save_outputs needs kept_cols
content = content.replace(
    'def save_outputs(',
    'def save_outputs(\n    kept_cols: list,'
)
content = content.replace(
    'X_all_raw = features[FEATURE_COLS].to_numpy(dtype=float)',
    'X_all_raw = features[kept_cols].to_numpy(dtype=float)'
)
content = content.replace(
    'cluster_labels = assign_cluster_labels(cluster_model, X_all_scaled)',
    'cluster_labels = assign_cluster_labels(cluster_model, X_all_scaled, pca)'
)
content = content.replace(
    'features[["user_id", "window_end", *FEATURE_COLS]].to_csv(PROCESSED_DIR / "features.csv", index=False)',
    'features[["user_id", "window_end", *kept_cols]].to_csv(PROCESSED_DIR / "features.csv", index=False)'
)
content = content.replace(
    'with open(MODEL_DIR / "feature_cols.json", "w", encoding="utf-8") as fh:\n        json.dump(FEATURE_COLS, fh, indent=2)',
    'with open(MODEL_DIR / "feature_cols.json", "w", encoding="utf-8") as fh:\n        json.dump(kept_cols, fh, indent=2)'
)
content = content.replace(
    '"input_dim": len(FEATURE_COLS),',
    '"input_dim": len(kept_cols),'
)
content = content.replace(
    '"best_k": int(best_cluster["k"]),',
    '"best_k": int(best_cluster["k"]),\n        "pca_components": int(best_cluster["pca_components"]),\n        "silhouette": float(best_cluster["Silhouette ↑"]),'
)


# 8. Update main() body
main_body = """
    daily, audit = build_realworld_daily_dataset()
    features = build_features(daily)
    features, kept_cols = select_features(features)
    split = make_split(features, kept_cols)

    scaler = StandardScaler()
    scaler.fit(split.X_train)
    X_train_scaled = scaler.transform(split.X_train)
    X_val_scaled = scaler.transform(split.X_val)

    cluster_eval, best_cluster, pca = evaluate_clustering(X_train_scaled, X_val_scaled)
    cluster_model = fit_selected_cluster_model(best_cluster, X_train_scaled, pca)

    anomaly_choice, iso, _, autoencoder, ae_threshold = evaluate_anomaly_methods(
        kept_cols,
        X_train_scaled,
        X_val_scaled,
        split.X_test,
        scaler,
    )

    save_outputs(
        kept_cols=kept_cols,
        daily=daily,
        features=features,
        split=split,
        scaler=scaler,
        pca=pca,
        cluster_eval=cluster_eval,
        best_cluster=best_cluster,
        cluster_model=cluster_model,
        anomaly_choice=anomaly_choice,
        iso=iso,
        autoencoder=autoencoder,
        ae_threshold=ae_threshold,
    )
"""
content = re.sub(r'def main\(\) -> None:.*?pca = PCA\(n_components=2, random_state=RANDOM_STATE\)\s+pca\.fit\(X_train_scaled\).*?save_outputs\(', 
                 'def main() -> None:\n    set_seeds()\n' + main_body + '\n    save_outputs(\n', content, flags=re.DOTALL)

# Because we used a regex that might miss parts, let's just make the main body replacement cleaner:
# actually let's re-read and use split
import sys
content_parts = content.split('def main() -> None:')
new_main = 'def main() -> None:\n    set_seeds()\n' + main_body + content_parts[1].split('save_outputs(')[1]
content = content_parts[0] + new_main

file_path.write_text(content, encoding="utf-8")
print("Successfully modified retrain_realworld_pipeline.py!")
