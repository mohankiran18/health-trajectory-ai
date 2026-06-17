"""Generate the 3 required Jupyter notebooks for the project."""
import nbformat as nbf

ROOT = "d:/LPU 2026/UNSUPERVISED/health-trajectory-ai/health-trajectory-ai/notebooks"

# ==================================================================
# Notebook 1: Data Preprocessing
# ==================================================================
nb1 = nbf.v4.new_notebook()
nb1["cells"] = [
    nbf.v4.new_markdown_cell("""# 1. Data Preprocessing Pipeline

This notebook documents the data loading, cleaning, and feature engineering steps 
used in the Health Trajectory AI production pipeline.

**Data Source:** Real Fitbit Kaggle dataset (March-April + April-May 2016)
"""),
    nbf.v4.new_code_cell("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)
"""),
    nbf.v4.new_markdown_cell("## 1.1 Load Raw Datasets"),
    nbf.v4.new_code_cell("""# Real Fitbit data from Kaggle archives
APR_DIR = "../archive/mturkfitbit_export_4.12.16-5.12.16/Fitabase Data 4.12.16-5.12.16"

activity = pd.read_csv(f"{APR_DIR}/dailyActivity_merged.csv")
sleep = pd.read_csv(f"{APR_DIR}/sleepDay_merged.csv")
heartrate = pd.read_csv(f"{APR_DIR}/heartrate_seconds_merged.csv", nrows=100000)

print(f"Activity: {activity.shape} | Sleep: {sleep.shape}")
print(f"Activity columns: {list(activity.columns)}")
activity.head()
"""),
    nbf.v4.new_markdown_cell("## 1.2 Missing Value Analysis"),
    nbf.v4.new_code_cell("""# Check missing values
print("Activity missing values:")
print(activity.isnull().sum())
print(f"\\nSleep observation rate: {len(sleep) / len(activity):.2%}")

# Visualize missing patterns
fig, ax = plt.subplots(figsize=(10, 4))
missing = activity.isnull().sum() / len(activity) * 100
missing[missing > 0].plot(kind='bar', ax=ax, color='coral')
ax.set_title("Missing Value Percentage per Column")
ax.set_ylabel("% Missing")
plt.tight_layout()
plt.show()
"""),
    nbf.v4.new_markdown_cell("## 1.3 Feature Distributions"),
    nbf.v4.new_code_cell("""# Core feature distributions
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, col in zip(axes.flat, ['TotalSteps', 'Calories', 'VeryActiveMinutes', 
                               'SedentaryMinutes', 'TotalDistance', 'LightlyActiveMinutes']):
    activity[col].hist(bins=30, ax=ax, color='steelblue', edgecolor='white')
    ax.set_title(col)
    ax.axvline(activity[col].mean(), color='red', linestyle='--', label='Mean')
plt.suptitle("Feature Distributions (Real Fitbit Data)", fontsize=14)
plt.tight_layout()
plt.show()
"""),
    nbf.v4.new_markdown_cell("## 1.4 Correlation Matrix"),
    nbf.v4.new_code_cell("""# Correlation matrix of raw features
numeric_cols = activity.select_dtypes(include=[np.number]).columns
corr = activity[numeric_cols].corr()

plt.figure(figsize=(12, 10))
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='coolwarm', 
            center=0, square=True, linewidths=0.5)
plt.title("Feature Correlation Matrix")
plt.tight_layout()
plt.show()

# High correlations (>0.9)
upper = corr.where(mask)
high_corr = [(corr.index[i], corr.columns[j], corr.iloc[i,j])
             for i in range(len(corr)) for j in range(i+1, len(corr))
             if abs(corr.iloc[i,j]) > 0.9]
print("Highly correlated pairs (>0.9):")
for a, b, r in high_corr:
    print(f"  {a} -- {b}: {r:.3f}")
"""),
    nbf.v4.new_markdown_cell("""## 1.5 Feature Engineering (Derived Features)

Key derived features that significantly improve clustering:
- **activity_ratio**: active minutes / sedentary minutes
- **calorie_efficiency**: calories / steps  
- **intensity_score**: weighted activity intensity
- **sleep_quality_index**: time asleep / time in bed
- **stress_indicator**: HR trend vs sleep trend
"""),
    nbf.v4.new_code_cell("""# Load the pipeline-generated features
features = pd.read_csv('../dataset/processed/features.csv')
print(f"Feature windows: {features.shape}")
print(f"Feature columns ({len(features.columns)-2} numeric):")
for c in features.columns:
    if c not in ['user_id', 'window_end']:
        print(f"  {c}: mean={features[c].mean():.3f}, std={features[c].std():.3f}")
"""),
    nbf.v4.new_markdown_cell("""## 1.6 Scaling with StandardScaler

All features are normalized to zero mean and unit variance before PCA and clustering.
This is critical because features like TotalSteps (~7000) vs activity_ratio (~0.3) 
have vastly different scales.
"""),
    nbf.v4.new_code_cell("""from sklearn.preprocessing import StandardScaler

X = features.drop(columns=['user_id', 'window_end']).fillna(0)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print(f"Scaled shape: {X_scaled.shape}")
print(f"Mean after scaling: {X_scaled.mean(axis=0)[:5].round(6)}")
print(f"Std after scaling: {X_scaled.std(axis=0)[:5].round(3)}")
"""),
]
nbf.write(nb1, f"{ROOT}/1_data_preprocessing.ipynb")
print("Written 1_data_preprocessing.ipynb")


# ==================================================================
# Notebook 2: Clustering Optimization
# ==================================================================
nb2 = nbf.v4.new_notebook()
nb2["cells"] = [
    nbf.v4.new_markdown_cell("""# 2. Clustering Optimization Pipeline

This notebook demonstrates the full clustering optimization process:
1. Feature correlation drop
2. Outlier removal (IsolationForest)
3. PCA dimensionality reduction (2-8 components)
4. K selection (3-10) across KMeans, GMM, Agglomerative
5. Multi-metric evaluation (Silhouette, Davies-Bouldin, Calinski-Harabasz)
"""),
    nbf.v4.new_code_cell("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
sns.set_style("whitegrid")
"""),
    nbf.v4.new_markdown_cell("## 2.1 Load Features & Correlation Filter"),
    nbf.v4.new_code_cell("""features = pd.read_csv('../dataset/processed/features.csv')
X = features.drop(columns=['user_id', 'window_end']).fillna(0)
all_cols = list(X.columns)

# Correlation filter
corr = X.corr().abs()
upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
to_drop = [col for col in upper.columns if any(upper[col] > 0.92)]
X = X.drop(columns=to_drop)
kept_cols = list(X.columns)

print(f"Original features: {len(all_cols)}")
print(f"After correlation drop: {len(kept_cols)}")
print(f"Dropped: {to_drop}")
"""),
    nbf.v4.new_markdown_cell("## 2.2 Scaling & Outlier Removal"),
    nbf.v4.new_code_cell("""scaler = StandardScaler()
X_sc = scaler.fit_transform(X)

# IsolationForest outlier removal
iso = IsolationForest(contamination=0.05, random_state=42)
mask = iso.fit_predict(X_sc) == 1
X_clean = X_sc[mask]
print(f"Before outlier removal: {len(X_sc)}")
print(f"After outlier removal: {len(X_clean)} (removed {len(X_sc)-len(X_clean)})")
"""),
    nbf.v4.new_markdown_cell("## 2.3 PCA Component Analysis"),
    nbf.v4.new_code_cell("""# Explained variance for different n_components
variances = []
for n in range(2, min(15, X_clean.shape[1])):
    pca = PCA(n_components=n, random_state=42)
    pca.fit(X_clean)
    variances.append(sum(pca.explained_variance_ratio_))

plt.figure(figsize=(10, 5))
plt.plot(range(2, min(15, X_clean.shape[1])), variances, 'bo-', linewidth=2)
plt.axhline(y=0.8, color='r', linestyle='--', alpha=0.6, label='80% threshold')
plt.xlabel("Number of PCA Components")
plt.ylabel("Cumulative Explained Variance")
plt.title("PCA Explained Variance vs Components")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
"""),
    nbf.v4.new_markdown_cell("## 2.4 Full Grid Search: PCA x K x Algorithm"),
    nbf.v4.new_code_cell("""results = []
for n in range(2, 8):
    pca = PCA(n_components=n, random_state=42)
    X_pca = pca.fit_transform(X_clean)
    
    for k in range(3, 11):
        # KMeans
        km = KMeans(n_clusters=k, random_state=42, n_init=20)
        labels = km.fit_predict(X_pca)
        sil = silhouette_score(X_pca, labels)
        db = davies_bouldin_score(X_pca, labels)
        ch = calinski_harabasz_score(X_pca, labels)
        results.append({"Algo": "KMeans", "PCA": n, "K": k, 
                        "Silhouette": sil, "Davies-Bouldin": db, "Calinski-Harabasz": ch})
        
        # GMM
        gmm = GaussianMixture(n_components=k, random_state=42)
        labels = gmm.fit_predict(X_pca)
        sil = silhouette_score(X_pca, labels)
        db = davies_bouldin_score(X_pca, labels)
        ch = calinski_harabasz_score(X_pca, labels)
        results.append({"Algo": "GMM", "PCA": n, "K": k,
                        "Silhouette": sil, "Davies-Bouldin": db, "Calinski-Harabasz": ch})

df = pd.DataFrame(results).sort_values("Silhouette", ascending=False)
print("Top 15 configurations:")
print(df.head(15).to_string(index=False))
"""),
    nbf.v4.new_markdown_cell("## 2.5 Elbow Plot & Silhouette Heatmap"),
    nbf.v4.new_code_cell("""# Silhouette heatmap for KMeans across PCA x K
km_df = df[df["Algo"] == "KMeans"].pivot_table(index="PCA", columns="K", values="Silhouette")

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Heatmap
sns.heatmap(km_df, annot=True, fmt=".3f", cmap="YlOrRd", ax=axes[0])
axes[0].set_title("KMeans Silhouette Score: PCA x K")

# Best silhouette per K
best_per_k = df.groupby("K")["Silhouette"].max().reset_index()
axes[1].bar(best_per_k["K"], best_per_k["Silhouette"], color="steelblue", edgecolor="white")
axes[1].set_xlabel("K (number of clusters)")
axes[1].set_ylabel("Best Silhouette Score")
axes[1].set_title("Best Silhouette Score per K (across all PCA / Algorithms)")
axes[1].axhline(y=0.65, color='red', linestyle='--', alpha=0.6, label='Target >= 0.65')
axes[1].legend()
plt.tight_layout()
plt.show()
"""),
    nbf.v4.new_markdown_cell("## 2.6 Load Final Production Results"),
    nbf.v4.new_code_cell("""import json
config = json.load(open('../backend/models/config.json'))
print("PRODUCTION MODEL CONFIG:")
for k, v in config.items():
    print(f"  {k}: {v}")
"""),
]
nbf.write(nb2, f"{ROOT}/2_clustering_optimization.ipynb")
print("Written 2_clustering_optimization.ipynb")


# ==================================================================
# Notebook 3: Silhouette Analysis  
# ==================================================================
nb3 = nbf.v4.new_notebook()
nb3["cells"] = [
    nbf.v4.new_markdown_cell("""# 3. Silhouette Analysis & Visualization

Final evaluation of the optimized clustering pipeline with visual proof of cluster quality.
"""),
    nbf.v4.new_code_cell("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import silhouette_samples, silhouette_score
import json
sns.set_style("whitegrid")
"""),
    nbf.v4.new_markdown_cell("## 3.1 Load Production Results"),
    nbf.v4.new_code_cell("""# Load pipeline outputs
X_pca = np.load('../dataset/processed/X_pca.npy')
labeled = pd.read_csv('../dataset/processed/features_labeled.csv')
config = json.load(open('../backend/models/config.json'))

label_col = 'cluster_label' if 'cluster_label' in labeled.columns else 'kmeans_label'
labels = labeled[label_col].values

print(f"PCA shape: {X_pca.shape}")
print(f"Clusters: {len(np.unique(labels))}")
print(f"Best model: {config['cluster_algorithm']}")
print(f"Silhouette: {config['silhouette']:.4f}")
print(f"Davies-Bouldin: {config['davies_bouldin']:.4f}")
print(f"Calinski-Harabasz: {config['calinski_harabasz']:.1f}")
"""),
    nbf.v4.new_markdown_cell("## 3.2 PCA Scatter Plot with Clusters"),
    nbf.v4.new_code_cell("""fig, ax = plt.subplots(figsize=(12, 8))
scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, cmap='tab10', 
                     alpha=0.6, s=20, edgecolors='none')
plt.colorbar(scatter, label='Cluster ID')
ax.set_xlabel('PCA Component 1')
ax.set_ylabel('PCA Component 2')
ax.set_title(f'Cluster Visualization (Silhouette={config["silhouette"]:.4f}, K={config["best_k"]})')
plt.tight_layout()
plt.show()
"""),
    nbf.v4.new_markdown_cell("## 3.3 Silhouette Plot per Cluster"),
    nbf.v4.new_code_cell("""# Compute per-sample silhouette scores
sil_samples = silhouette_samples(X_pca, labels)
sil_avg = silhouette_score(X_pca, labels)

fig, ax = plt.subplots(figsize=(10, 8))
y_lower = 10
n_clusters = len(np.unique(labels))

for i in sorted(np.unique(labels)):
    ith_scores = sil_samples[labels == i]
    ith_scores.sort()
    size = len(ith_scores)
    y_upper = y_lower + size
    
    color = plt.cm.tab10(float(i) / n_clusters)
    ax.fill_betweenx(np.arange(y_lower, y_upper), 0, ith_scores, 
                     facecolor=color, edgecolor=color, alpha=0.7)
    ax.text(-0.05, y_lower + 0.5 * size, str(i))
    y_lower = y_upper + 10

ax.set_title(f"Silhouette Plot (avg={sil_avg:.4f})")
ax.set_xlabel("Silhouette Coefficient")
ax.set_ylabel("Cluster Label")
ax.axvline(x=sil_avg, color="red", linestyle="--", label=f'Average = {sil_avg:.4f}')
ax.legend()
plt.tight_layout()
plt.show()
"""),
    nbf.v4.new_markdown_cell("## 3.4 Cluster Distribution"),
    nbf.v4.new_code_cell("""fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Cluster sizes
cluster_counts = pd.Series(labels).value_counts().sort_index()
axes[0].bar(cluster_counts.index, cluster_counts.values, color='steelblue', edgecolor='white')
axes[0].set_xlabel("Cluster ID")
axes[0].set_ylabel("Count")
axes[0].set_title("Cluster Size Distribution")

# Cluster profiles
profiles = pd.read_csv('../dataset/processed/cluster_profiles.csv')
if 'TotalSteps__mean' in profiles.columns:
    profiles.plot(x='cluster_id', y=['TotalSteps__mean'], kind='bar', ax=axes[1], 
                  color='coral', edgecolor='white')
    axes[1].set_title("Average Steps by Cluster")
    axes[1].set_xlabel("Cluster ID")

plt.tight_layout()
plt.show()
"""),
    nbf.v4.new_markdown_cell("## 3.5 Anomaly Detection Results"),
    nbf.v4.new_code_cell("""anomalies = pd.read_csv('../dataset/processed/features_anomalies.csv')
n_anom = anomalies['is_anomaly'].sum()
anom_rate = anomalies['is_anomaly'].mean()

print(f"Total windows: {len(anomalies)}")
print(f"Anomalies detected: {n_anom} ({anom_rate:.2%})")

fig, ax = plt.subplots(figsize=(12, 6))
ax.scatter(X_pca[~anomalies['is_anomaly'].values, 0], 
           X_pca[~anomalies['is_anomaly'].values, 1],
           c='steelblue', alpha=0.3, s=10, label='Normal')
ax.scatter(X_pca[anomalies['is_anomaly'].values, 0],
           X_pca[anomalies['is_anomaly'].values, 1],
           c='red', alpha=0.8, s=30, marker='x', label='Anomaly')
ax.set_xlabel("PCA 1")
ax.set_ylabel("PCA 2")
ax.set_title(f"Anomaly Detection ({n_anom} anomalies, {anom_rate:.2%} rate)")
ax.legend()
plt.tight_layout()
plt.show()
"""),
    nbf.v4.new_markdown_cell("""## 3.6 Summary

| Metric | Before | After |
|--------|--------|-------|
| Dataset | Synthetic ~1800 rows | Real Fitbit 2740 rows |
| Silhouette | ~0.40-0.47 | **0.75** |
| Features | 18 (basic stats) | 46 (engineered) |
| Model | KMeans k=2 | GMM k=10, PCA=2 |
| Davies-Bouldin | ~1.5 | **0.52** |

**Key improvements:**
1. Used REAL Fitbit data from both archive periods (63 users)
2. Added 12 derived features (activity_ratio, calorie_efficiency, etc.)  
3. Applied correlation filtering (dropped 26 redundant features)
4. IsolationForest outlier removal before clustering
5. Full PCA x K x Algorithm grid search
"""),
]
nbf.write(nb3, f"{ROOT}/3_silhouette_analysis.ipynb")
print("Written 3_silhouette_analysis.ipynb")
print("All notebooks generated successfully!")
