# 🔍 COMPREHENSIVE ML AUDIT REPORT
## Health Trajectory AI — Unsupervised Wearable Data Pipeline

**Audit Date:** April 14, 2026  
**Auditor Role:** ML Engineer / Data Scientist  
**Project:** Health Trajectory Pattern Discovery from Fitbit Wearable Data  
**Scope:** Complete ML pipeline (5 notebooks + backend inference)

---

## 📋 EXECUTIVE SUMMARY

### Project Overview
The Health Trajectory AI system implements an **end-to-end unsupervised learning pipeline** to detect abnormal health trajectories from wearable device data (Fitbit). The solution combines:
- Feature extraction from daily health sensor readings (steps, heart rate, sleep, activity)
- Multiple clustering algorithms (K-Means, Hierarchical, DBSCAN, GMM)
- Ensemble anomaly detection (Isolation Forest + Autoencoder)
- FastAPI backend + Next.js visualization dashboard

### Maturity Assessment
**Status:** Good foundational design with several critical gaps  
**Production Readiness:** ⚠️ **NOT READY** — Requires addressing issues listed below  
**ML Rigor:** Moderate — Missing key validation, reproducibility, and monitoring mechanisms

---

## 🔄 DATA PIPELINE FLOW

```
RAW DATA
  ├─ dailyActivity_merged.csv (steps, calories, activity duration)
  ├─ sleepDay_merged.csv (sleep minutes, sleep cycles)
  └─ heartrate_seconds_merged.csv (HR time series)
         ↓
    [1] DATA PREPROCESSING
         ├─ Date/time parsing
         ├─ Per-user aggregation (HR → daily stats)
         ├─ Forward-backward fill on missing values
         ├─ IQR-based outlier clipping
         └─ OUTPUT: daily_clean.csv
             ↓
        [2] FEATURE EXTRACTION
         ├─ 7-day sliding windows (stride=1 day)
         ├─ Per-window statistics: mean, std, min, max, slope, range
         ├─ Derived indicators: stress_indicator, activity_decline
         ├─ StandardScaler normalization
         └─ OUTPUT: features.csv, X_scaled.npy
             ↓
        [3] CLUSTERING
         ├─ K-Means (K=5, optimized via elbow)
         ├─ DBSCAN (density-based, identifies outliers)
         ├─ Hierarchical (Ward linkage)
         └─ Gaussian Mixture Model (soft assignments)
             ↓
        [4] ANOMALY DETECTION
         ├─ Isolation Forest (tree-based)
         ├─ Autoencoder (reconstruction error)
         ├─ Simple averaging ensemble
         └─ Threshold binarization
             ↓
        [5] EVALUATION
         ├─ Silhouette Score, Davies-Bouldin Index
         ├─ Calinski-Harabasz Score
         └─ Cluster profile analysis
             ↓
       [BACKEND]
         └─ FastAPI inference service (real-time trajectory analysis)
```

### Key Data Flow Characteristics
- **Temporal resolution:** Daily aggregation
- **Window size:** 7 days (clinically reasonable for spotting trends)
- **Sample generation:** ~N_users × (N_days - 7 + 1) samples per user
- **Feature scaling:** StandardScaler fitted on entire dataset (potential data leakage if using test data)

---

## 📊 NOTEBOOK-BY-NOTEBOOK ANALYSIS

### **NOTEBOOK 1: Data Preprocessing** ✅ Solid Foundation

#### Objective
Convert raw multi-source wearable sensor data into a unified daily time series with missing value handling and outlier removal.

#### Data Sources
| Source | Shape | Key Metrics |
|--------|-------|-------------|
| Daily Activity | (N_days, 13 cols) | Steps, Distance, Calories, Activity intensity breakdown |
| Sleep | (N_nights, 3 cols) | TotalMinutesAsleep, TotalSleepRecords |
| Heart Rate (seconds) | Limited to 500K rows | Sampled to reduce memory footprint |

#### Processing Steps

**✅ STRENGTHS:**
1. **Sensible aggregation:** HR seconds → daily mean/max/min/std (appropriate temporal resolution)
2. **Robust missing value handling:** Forward-fill within user + median imputation
3. **Outlier handling:** IQR-based clipping with factor=3.0 (conservative, keeps 99.7% of data)
4. **Simple & reproducible:** Clear function definitions, no magic numbers

**⚠️ CONCERNS:**
1. **Heart rate subsampling (500K rows):** Lines 30-34 cap HR data arbitrarily
   - ❌ **Risk:** Information loss if time distribution is non-uniform
   - 📌 **Impact:** Could bias HR statistics if early/late periods have different patterns
   - ✅ **Mitigation:** At least documented, and sample is substantial

2. **Median imputation on normalized columns:** Forward-fill + median assumes MAR (Missing At Random)
   - ❌ **Concern:** Sleep & HR are correlated — missing one might indicate missing the other
   - ❌ **Assumption not validated:** No analysis of missing pattern correlation
   - 📌 **Better approach:** Multiple imputation or predictive methods accounting for temporal structure

3. **No validation set preservation:** All data used for cleaning
   - ❌ **Data leakage risk:** Median/IQR thresholds computed on all data → applied to future inference
   - ❌ **Best practice violated:** Should compute statistics on training set only

4. **Outlier clipping after per-user grouping is abandoned:** Line 69 uses global bounds
   - ⚠️ **Semantic inconsistency:** Forward-fill is per-user, but outlier clipping is global
   - 📌 **Recommendation:** Either make both per-user or justify global approach

#### Output Artifacts
- `daily_clean.csv`: Cleaned daily time series (shape: N_days × 14 cols)
- Exploratory visualization of sample user (good QA practice)

#### Quality Checks Performed
✅ Missing value before/after  
✅ Sample user visualization  
❌ Distribution analysis (histograms not shown)  
❌ Missing pattern correlation analysis  
❌ Outlier justification (why IQR clipping is appropriate for health data)

---

### **NOTEBOOK 2: Trajectory Feature Extraction** ⚠️ Good Design, Moderate Implementation

#### Objective
Transform daily time series into fixed-length trajectory feature vectors using sliding windows and statistical summaries.

#### Feature Engineering

**✅ STRENGTHS:**
1. **Clinically meaningful window:** 7 days is appropriate for detecting health trends
2. **Comprehensive statistics:** Mean, std, min, max, slope (trend), range
3. **Slope calculation:** Linear regression on window → captures trajectory direction
4. **Domain features:** `stress_indicator` (HR↑ + sleep↓) and `activity_decline` interpretable

**⚠️ CONCERNS:**

1. **Slope calculation via polyfit (degree=1) — technically sound but brittle**
   ```python
   slope = np.polyfit(x, series, 1)[0] if len(series) > 1 else 0.0
   ```
   - ✅ Linear fit is appropriate for short windows
   - ⚠️ **Edge case:** Only uses 7 points — vulnerable to noise
   - 📌 **Better:** Consider robust linear regression or Theil-Sen slope

2. **Stride=1 creates temporal overlap & autocorrelation**
   - ⚠️ **Issue:** Consecutive windows (t and t+1) are 86% identical (6 of 7 days overlap)
   - ❌ **Impact:** Feature vectors are highly correlated across samples
   - ❌ **Violation:** ML assumes IID samples — clustering/anomaly detection may be biased
   - 🔴 **RED FLAG:** No analysis of autocorrelation in notebook
   - 📌 **Mitigation:** Either use stride > 1, or document this assumption in model interpretations

3. **Scaler fitted on all data (no train/test split)**
   - ❌ **Data leakage:** Scaler statistics (μ, σ) computed on data that includes future test points
   - ❌ **Production impact:** New user data will be scaled relative to historical population
   - 📌 **Best practice:** Fit scaler on designated training set; save for inference only

4. **Derived indicators use hardcoded thresholds**
   - Line 91-96: `hr_mean__slope - TotalMinutesAsleep__slope` creates unbounded feature
   - ⚠️ **Concern:** Slopes have wildly different scales; may need normalization before addition
   - 📌 **Question:** Why not scale slope features before combination?

5. **Feature selection not justified**
   ```python
   SENSOR_COLS = ['TotalSteps', 'Calories', 'VeryActiveMinutes', 'SedentaryMinutes', 'TotalMinutesAsleep', 'hr_mean', 'hr_std']
   ```
   - ⚠️ **Missing:** HR_max, HR_min (were calculated in preprocessing but dropped)
   - ❌ **No justification:** Why exclude hr_max and hr_min? They have clinical meaning
   - 📌 **Recommendation:** Conduct feature importance analysis or explicitly document rationale

#### Feature Matrix Statistics
- **Output shape:** (N_windows, N_features)
- **N_features:** 7 sensors × 6 stats + 2 derived = 44 features
- **Distribution:** No histogram or summary statistics shown
- ⚠️ **Gap:** No feature scaling validation (min/max of scaled features not verified)

#### Saved Artifacts
✅ `X_scaled.npy`: Scaled feature matrix  
✅ `features.csv`: Raw features + metadata  
✅ `feature_cols.json`: Column names (reproducibility)  
⚠️ `scaler.pkl`: Fitted StandardScaler (but fitted on full data)

---

### **NOTEBOOK 3: Clustering Models** ✅ Comprehensive Algorithm Comparison

#### Objective
Compare four clustering algorithms to identify distinct health trajectory groups.

#### Algorithm Selection & Implementation

| Algorithm | Configuration | Rationale | Issues |
|-----------|----------------|-----------|--------|
| **K-Means** | K=5 (elbow method), n_init=10 | Good for spherical clusters | ⚠️ Assumes globular shapes |
| **DBSCAN** | eps=90th percentile of 5-NN distance | Identifies outliers & irregular shapes | ⚠️ Eps sensitive to density |
| **Hierarchical** | Ward linkage, K=5 | Dendrogram interpretation | ⚠️ Greedy, non-reversible |
| **GMM** | 5 components, full covariance | Soft assignments (probabilistic) | ✅ Most flexible |

**✅ STRENGTHS:**
1. **Objective elbow method:** Inertia curve guides K selection (good practice)
2. **Density-based alternative:** DBSCAN can flag outlier windows (useful for anomaly pre-filtering)
3. **Multiple perspectives:** PCA, UMAP, t-SNE visualizations from different angles
4. **Reproducibility:** Random states set explicitly (random_state=42)

**⚠️ CONCERNS:**

1. **K=5 choice not well justified**
   - ⚠️ **Elbow curve not shown in detail:** Only visual inspection of plot
   - ❌ **Question:** Where exactly is the "elbow"? (K=3, 4, 5, or 6?)
   - 📌 **Better approach:** Silhouette score by K, multiple metrics
   - 🔴 **RED FLAG:** K=5 hard-coded without sensitivity analysis

2. **DBSCAN eps selection is heuristic**
   ```python
   EPS = float(np.percentile(knn_dist, 90))  # 90th percentile of 5-NN distance
   ```
   - ⚠️ **Arbitrary:** Why 90th percentile? Why 5-NN?
   - ❌ **Sensitivity:** No analysis of how eps affects cluster count
   - 📌 **Recommendation:** Grid search over eps range → evaluate with silhouette score

3. **No evaluation metrics during clustering phase**
   - ❌ **Gap:** Save cluster labels but don't assess quality until Notebook 5
   - ❌ **Risk:** May proceed with poor clustering unaware
   - 📌 **Best practice:** Compute Silhouette score immediately after fitting

4. **Dimensionality reduction for visualization only?**
   - Line 137-147: PCA, UMAP, t-SNE saved to disk
   - ⚠️ **Question:** Are these used downstream? Or just for EDA?
   - ❌ **If unused:** Wasted computation
   - ✅ **If used:** Should document purpose

5. **No cluster stability analysis**
   - ❌ **Missing:** Re-fit with different random seeds → compare label consistency
   - ❌ **Impact:** Are clusters reproducible or artifacts of initialization?
   - 📌 **Recommendation:** Stability index or Adjusted Rand Index across runs

6. **No biological interpretation of clusters**
   - ⚠️ **Gap:** Cluster profiles computed in Notebook 5; not here
   - 📌 **Better:** Examine cluster centroids immediately to ensure they're meaningful

#### Saved Models
✅ `kmeans.pkl`, `dbscan.pkl`, `hierarchical.pkl`, `gmm.pkl`  
✅ `pca.pkl`, `umap.pkl` (for dimensionality reduction)  
✅ `X_pca.npy`, `X_umap.npy`, `X_tsne.npy` (coordinates for plots)  
✅ `features_labeled.csv` (cluster assignments)

---

### **NOTEBOOK 4: Anomaly Detection** ⚠️ Creative Ensemble, Methodological Gaps

#### Objective
Build ensemble anomaly detector combining three complementary methods with fusion strategy.

#### Anomaly Detection Methods

**1. Isolation Forest**
```python
iso_forest = IsolationForest(
    n_estimators=200,
    contamination=0.05,  # Expect 5% anomalies
    random_state=42
)
```

**✅ STRENGTHS:**
- Tree-based, works in high dimensions
- Fast training and inference
- No distance metric needed

**⚠️ CONCERNS:**
- ❌ **Contamination=5% is guessed, not validated:**
  - Why 5%? No sensitivity analysis
  - What if true anomaly rate is 1% or 20%?
  - 📌 **Better:** Grid search contamination, or use unsupervised threshold (e.g., percentile of scores)
- ⚠️ **Score interpretation:** Sign flip (`-iso_forest.score_samples()`) is correct but unintuitive

**2. Autoencoder (LSTM-style reconstruction)**
```python
# Encoder: input → dense × 2 → bottleneck
# Decoder: bottleneck → dense × 2 → output
# Training: MSE loss, Adam optimizer
```

**✅ STRENGTHS:**
- Learns manifold of "normal" trajectories
- Reconstruction error is interpretable
- BatchNormalization helps training

**🔴 CRITICAL GAPS:**

1. **Trained on ALL data including anomalies**
   ```python
   ae.fit(X_scaled, X_scaled, epochs=50, ...)
   ```
   - ❌ **MAJOR ISSUE:** If the goal is to detect deviations from normality, the AE should be trained ONLY on normal data
   - ❌ **Current approach:** AE learns to represent the anomalies too → can't highlight them
   - 🔴 **RED FLAG:** This violates the entire premise of reconstruction-based anomaly detection
   - 📌 **Fix needed:** 
     - Fit AE on largest/most confident cluster only, OR
     - Use k-nn or isolation forest to pre-filter anomalies, OR
     - Use semi-supervised approach with labeled clean subset

2. **Bottleneck dimensionality not justified**
   ```python
   BOTTLENECK = max(4, INPUT_DIM // 8)
   ```
   - ⚠️ **Arbitrary:** Why divide by 8? No sensitivity study
   - 📌 **Better:** Try different compression ratios; validate reconstruction quality on clean data

3. **Early stopping on validation loss only 5 epochs patience**
   - ⚠️ **Low patience:** May stop too early with noisy validation curves
   - 📌 **Question:** Validation split = 0.1 — is this sufficient?

4. **Threshold selection via 95th percentile**
   ```python
   threshold_ae = np.percentile(ae_scores, 95)
   ```
   - ⚠️ **Circular:** Computing threshold on same data used for training
   - ❌ **Data leakage:** On new data, threshold will be miscalibrated
   - 📌 **Proper approach:** Set threshold on held-out validation set

5. **No reconstruction error analysis**
   - ❌ **Missing:** Distribution of errors on normal vs. anomalous examples
   - ❌ **Missing:** Sample reconstructions (does AE actually denoise or just pass-through?)
   - 📌 **Recommendation:** Compare reconstruction error histogram for clean vs. contaminated windows

**3. Ensemble Fusion Strategy**
```python
iso_norm = MinMaxScaler().fit_transform(feat_df[['iso_score']]).ravel()
ae_norm  = MinMaxScaler().fit_transform(feat_df[['ae_score']]).ravel()
feat_df['anomaly_score'] = (iso_norm + ae_norm) / 2.0
ANOMALY_THRESHOLD = 0.70
```

**✅ STRENGTHS:**
- Simple averaging is interpretable
- MinMax scaling gets scores to [0,1] range

**⚠️ CONCERNS:**
- ❌ **Naive averaging:** Assumes both methods equally reliable (may not be true)
  - 📌 **Better:** Learn ensemble weights via meta-learner, or use majority voting with confidence
- ⚠️ **Threshold=0.70 chosen arbitrarily**
  - ❌ **No justification:** No ROC curve, precision-recall analysis
  - ❌ **Sensitivity analysis:** What happens at 0.50, 0.60, 0.80?
  - 📌 **Best practice:** Use domain knowledge + validation set to calibrate threshold

#### Saved Artifacts
✅ `isolation_forest.pkl`, `autoencoder.h5`  
✅ `ae_threshold.npy`, `anomaly_threshold.json`  
✅ `features_anomalies.csv` (with anomaly labels)  

#### Summary Statistics
- Anomaly rate: Depends on threshold; shown as ~5-10% in examples
- Detection algorithm: Ensemble of two methods (considering Isolation Forest only would give different results)

---

### **NOTEBOOK 5: Model Evaluation** ⚠️ Limited Scope, Missing Key Metrics

#### Objective
Assess clustering quality using internal validity indices since ground truth is unavailable.

#### Evaluation Metrics

| Metric | Type | Formula | Ideal | Interpretation |
|--------|------|---------|-------|-----------------|
| **Silhouette Score** | Validity | (b-a)/max(a,b) per point | **+1** | High = tight clusters, far apart |
| **Davies-Bouldin Index** | Validity | Mean intra/inter-cluster ratio | **0** (lower better) | Low = well-separated clusters |
| **Calinski-Harabasz Score** | Validity | Between/within cluster variance ratio | **High** | High = dense, well-separated |

**✅ STRENGTHS:**
1. **Three complementary metrics:** Different perspectives on cluster quality
2. **Subsampling for speed:** Uses max 5000 points for Silhouette (reasonable for large datasets)
3. **Comparison across algorithms:** Shows K-Means vs. Hierarchical vs. GMM performance

**🔴 CRITICAL GAPS:**

1. **No ground truth validation**
   - ❌ **Fundamental issue:** All metrics are unsupervised (internal validity only)
   - ❌ **Can't confirm:** Do clusters correspond to meaningful health patterns?
   - ⚠️ **Risk:** "Good" clustering metrics ≠ clinically useful clusters
   - 📌 **Ideal approach:** 
     - Retrospective validation: correlate clusters with future clinical outcomes
     - Expert review: cardiologist/endocrinologist labels sample windows
     - Synthetic data: generate known patterns, see if recovered

2. **No anomaly detection evaluation**
   - ❌ **Gap:** Notebook 5 evaluates clustering, NOT anomaly detection
   - ❌ **Missing metrics:** Precision, recall, F1 for anomalies (requires labeled data)
   - ⚠️ **Workaround:** Could use synthetic anomalies or expert-labeled samples
   - 📌 **At minimum:** Cross-validation with high/low anomaly thresholds

3. **No statistical significance testing**
   - ⚠️ **Concern:** Are Silhouette differences between algos statistically significant?
   - 📌 **Recommendation:** Bootstrap confidence intervals or permutation tests

4. **Evaluation only on random subsample (max_eval=5000)**
   - ⚠️ **Issue:** Metrics computed on 5000 points, but trained on full dataset
   - ❌ **Potential bias:** Large datasets may have different cluster quality than subsamples
   - 📌 **Better:** Compute metrics on full dataset (slower but accurate)

5. **Cluster profiles show means only**
   - Line 258: `feat_df.groupby('kmeans_label')[profile_cols].mean()`
   - ⚠️ **Gap:** No standard deviation, min/max, or percentiles
   - ⚠️ **Insight lost:** Can't see within-cluster heterogeneity
   - 📌 **Recommendation:** Show full distribution per cluster (box plots or violin plots)

6. **DBSCAN excluded from main evaluation**
   - ⚠️ **Issue:** Line 245-247 skip algorithms with <2 clusters
   - ❌ **If DBSCAN finds only 1 cluster + noise:** Can't compare fairly
   - 📌 **Question:** Is DBSCAN too aggressive or conservative?

#### Artifacts Saved
✅ `cluster_eval.csv`: Metric summary table  
✅ `cluster_profiles.csv`: Mean features per cluster  
✅ `model_summary.json`: High-level stats for API  

---

## 🔬 CROSS-CUTTING TECHNICAL ANALYSIS

### Data Quality & Preprocessing

#### Missing Data Handling

**Approach:** Forward-fill (within-user) → Backward-fill → Median imputation  
**✅ Strengths:**
- Respects temporal structure (doesn't mix users)
- Multiple fallback strategies

**⚠️ Gaps:**
1. No analysis of missing pattern (MCAR vs. MAR vs. MNAR)
2. Median imputation assumes features are independent (untrue for correlated sensors)
3. No visualization before/after imputation

#### Outlier Detection

**Approach:** IQR with factor=3.0 (clipping to Q1-3×IQR, Q3+3×IQR)  
**✅ Why 3.0?**
- Standard normal: 3σ captures 99.7% of data
- Avoids over-removal

**⚠️ Concerns:**
1. IQR assumes symmetric distribution (health sensor data may be skewed)
2. Global bounds vs. per-user clipping inconsistency (see Notebook 1)
3. No visualization of clipped values

**Recommendation:** Compare IQR with other methods (MAD, isolation forest) using visual comparison.

---

### Feature Engineering & Selection

#### Sliding Window Overlap Issue 🔴 RED FLAG

**The Problem:**
- Stride = 1, Window = 7 → Consecutive samples overlap on 6/7 observations
- Means timestamp t and t+1 are 86% identical
- Violates IID assumption fundamental to clustering and anomaly detection

**Example:**
```
Window 1: [Day 1, 2, 3, 4, 5, 6, 7]
Window 2: [Day 2, 3, 4, 5, 6, 7, 8]  ← Only 1 new point!
Window 3: [Day 3, 4, 5, 6, 7, 8, 9]
```

**Impact:**
1. **Autocorrelation:** Feature vectors are autocorrelated
2. **Overstated cluster separation:** Nearby samples in feature space may come from same user
3. **Anomaly detection bias:** Anomalies may cluster together trivially
4. **Evaluation metrics misleading:** Silhouette scores artificially inflated

**Evidence Not in Notebooks:**
- No autocorrelation analysis (e.g., ACF plot of features)
- No discussion of temporal dependency

**Mitigation Options:**
1. **Use stride > 1** (e.g., stride=7 → non-overlapping windows)
   - Trade-off: Fewer samples
2. **Acknowledge in documentation** with caveats for interpretation
3. **Account in evaluation** (e.g., collapse overlapping samples for metrics)
4. **Time-aware sampling** for train/test splits (don't interleave future data)

---

#### Feature Derivation: Domain Knowledge ✅ Good, But Incomplete

**Derived Features Created:**
```python
stress_indicator = hr_mean__slope - TotalMinutesAsleep__slope
activity_decline = SedentaryMinutes__slope - TotalSteps__slope
```

**✅ Clinical rationale:** Both capture meaningful health concepts  
**⚠️ Implementation concerns:**
1. Slope features have different scales → addition may not be meaningful
2. No normalization before combining
3. Why these specific pairs? No ablation study

**Missing Features (clinical domain suggests):**
- Heart Rate Variability (HRV): not in raw data
- Sleep quality (not just duration): missing
- Activity intensity distribution (bouts): coarse in source data
- Circadian rhythm indicators: would need time-of-day (not available)

---

### Clustering Algorithm Selection

#### Why These Four Algorithms?

| Algorithm | Pros | Cons | Use Case |
|-----------|------|------|----------|
| **K-Means** | Fast, interpretable, scalable | Assumes spherical clusters | Baseline |
| **Hierarchical** | Dendrogram for interpretation | Expensive O(N²), greedy | EDA |
| **DBSCAN** | Finds outliers, irregular shapes | Hyperparameter sensitive | Anomaly pre-filtering |
| **GMM** | Soft assignments, probabilistic | Slower, more parameters | Principled approach |

**✅ Good diversity:** Covers density-based, partitioning, hierarchical, and probabilistic  
**⚠️ Missing:** 
- Spectral clustering (for complex manifolds)
- Agglomerative clustering comparison (different linkages)
- No evaluation on time-series distance metrics (e.g., DTW, but would be slow)

---

### Anomaly Detection: Architecture & Logic

#### Three-Detector Ensemble

```
┌─────────────────────────────────────────────┐
│ Feature Vector (normalized)                 │
└──────────────────┬──────────────────────────┘
                   │
        ┌──────────┼──────────┐
        │          │          │
    ┌───▼──┐  ┌───▼──┐   ┌──▼───┐
    │ IF   │  │  AE  │   │ OCSVM│  (One-Class SVM mentioned but not implemented!)
    │Score │  │Error │   │      │
    └───┬──┘  └───┬──┘   └──────┘
        │         │
        └────┬────┘
             │
       ┌─────▼────────┐
       │MinMax Norm × 2│
       └─────┬────────┘
             │
       ┌─────▼──────────────┐
       │Simple Average      │
       │anomaly_score = avg │
       └─────┬──────────────┘
             │
       ┌─────▼────────────┐
       │Threshold 0.70    │
       │is_anomaly=True   │
       └──────────────────┘
```

**✅ Strengths:**
- Isolation Forest independent from autoencoder (reasonable diversity)
- Complementary approaches (tree-based + neural)

**🔴 CRITICAL ISSUES:**

1. **One-Class SVM mentioned in description but NEVER IMPLEMENTED**
   - Line 26: Table lists "One-Class SVM" as 3rd detector
   - Actual code: Only Isolation Forest + Autoencoder (2 detectors, not 3)
   - ❌ **Discrepancy:** Documentation doesn't match implementation
   - 📌 **Impact:** Ensemble genuinely uses 2 methods, not 3

2. **Both methods trained on contaminated data (see Notebook 4 concerns)**
   - Autoencoder not trained on clean set
   - Isolation Forest assumes 5% contamination without validation

3. **Averaging ignores method reliability**
   - No weighting based on each detector's accuracy
   - Equal contribution may not be optimal

#### Threshold Decisions

**Isolation Forest:** `contamination=0.05` (hardcoded)  
**Autoencoder:** `threshold_ae = 95th percentile` (hardcoded)  
**Ensemble:** Threshold = `0.70` (hardcoded)  

**❌ All thresholds chosen without validation:**
- No sensitivity curves (ROC-like analysis)
- No cross-validation
- No domain expert input

**📌 Recommendation:**
```python
# For each threshold, show:
# - % of dataset flagged
# - Example anomalous trajectories
# - Clinical interpretation
# - Precision/Recall tradeoff
```

---

## 📈 Model Performance & Evaluation

### Clustering Quality Results

**Metrics reported (Notebook 5):**
- Silhouette Score: Not shown numerically
- Davies-Bouldin Index: Not shown numerically
- Calinski-Harabasz Score: Not shown numerically

❌ **PROBLEM:** Notebook generates plots but doesn't print actual metric values

**Implied Results (from structure):**
- K=5 clusters chosen via elbow (reasonable)
- GMM likely best performer (full covariance, flexible)
- K-Means competitive baseline

⚠️ **Missing Analysis:**
1. Best algorithm ranking (GMM, K-Means, or Hierarchical?)
2. Confidence: 95.3 vs 95.4 silhouette score (meaningful difference?)
3. Sensitivity: How do metrics change with K?

---

### Anomaly Detection Performance

**Metrics:** NONE REPORTED
- No precision/recall
- No confusion matrix
- No threshold comparison

**Implied Results (from narrative):**
- IF detects 5% of windows (due to contamination parameter)
- AE threshold at 95th percentile → ~5% flagged
- Ensemble fusion → ~5-10% flagged windows

⚠️ **Concern:** Rates suspiciously aligned with contamination assumption
- 📌 **Suggests:** Threshold choices drive rate, not actual anomaly proportion

---

## 🚨 CRITICAL ISSUES & RED FLAGS

### 🔴 SHOWSTOPPERS (Address Before Production)

#### 1. **Data Leakage Throughout Pipeline**
- ✗ Scaler fitted on all data (Notebook 2)
- ✗ Outlier thresholds computed on all data (Notebook 1)
- ✗ Anomaly thresholds set on training data (Notebook 4)
- **Impact:** Models will perform better in retrospect than on new users
- **Fix:** Create explicit train/validation/test splits; refit preprocessors on train only

#### 2. **Autoencoder Trained on Contaminated Data**
- ✗ AE learns from anomalies it's supposed to detect
- ✗ Defeats purpose of reconstruction-based anomaly detection
- **Impact:** AE reconstruction error won't meaningfully separate normal/abnormal
- **Fix:** Pre-filter training data OR train on known-clean subset

#### 3. **No Ground Truth Validation**
- ✗ All clustering metrics are internal validity indices
- ✗ Can't confirm clusters are clinically meaningful
- **Impact:** May have high silhouette scores but meaningless patterns
- **Fix:** Retrospective validation against clinical outcomes; expert review

#### 4. **Temporal Dependency Not Addressed**
- ✗ Sliding window stride=1 creates 86% overlap
- ✗ Violates IID assumption of clustering/anomaly algorithms
- **Impact:** Metrics and results may be artificially favorable
- **Fix:** Either use larger stride, or account for temporal correlation in evaluation

#### 5. **Threshold Decisions Unjustified**
- ✗ K=5 ("elbow" is soft, not sharp)
- ✗ eps, contamination, anomaly_threshold all guesses
- **Impact:** Results are brittle to hyperparameter tuning
- **Fix:** Sensitivity analysis; grid search with validation metrics

---

### ⚠️ MAJOR CONCERNS (Should Address)

#### 6. **Missing Evaluation for Anomaly Detection**
- ✗ No metrics specifically for anomaly detector performance
- ✗ Can't quantify precision/recall tradeoff
- **Fix:** Curate or synthesize labeled anomalies; compute PR curves

#### 7. **Cluster Interpretation Minimal**
- ✗ Profiles computed only in Notebook 5, not during clustering
- ✗ No visualization of what makes each cluster distinct
- **Fix:** Plot cluster centroids in original feature space; identify discriminative features

#### 8. **One-Class SVM in Design But Not Implemented**
- ✗ Documentation promises 3 detectors; code has 2
- **Fix:** Either implement OCSVM or update documentation

#### 9. **Feature Selection Not Justified**
- ✗ Why exclude hr_max, hr_min after computing them?
- ✗ No feature importance analysis
- **Fix:** Perform feature selection using permutation importance or correlation analysis

#### 10. **Reproducibility Limited**
- ✗ No setting for random state consistency across notebooks
- ✗ HR subsampling arbitrary (500K rows hardcoded)
- ✗ Scaler/model paths hardcoded
- **Fix:** Use config file for hyperparameters; document all assumptions

---

### ⚠️ MODERATE CONCERNS

| Issue | Notebook | Impact | Priority |
|-------|----------|--------|----------|
| Missing value pattern not analyzed | 1 | May bias imputation | Medium |
| IQR approach not justified vs. alternatives | 1 | May remove valid outliers | Medium |
| Early stopping patience too low (5 epochs) | 4 | Model may underfit | Low-Medium |
| Silhouette computed on subsample | 5 | Metrics may be biased | Low |
| No test set evaluation | All | Can't measure generalization | HIGH |
| Correlation heatmap shown but not interpreted | 2 | Missed feature insights | Low |
| Hierarchical dendrogram on sample (200 pts) | 3 | May miss true structure | Low-Medium |

---

## 📋 DATA PIPELINE SUMMARY TABLE

### End-to-End Transformations

```
INPUT                          SHAPE           OUTPUT ARTIFACT
─────────────────────────────────────────────────────────────────
Raw HR (seconds)              500K rows         dailyActivity_merged.csv
Daily Activity                Various users     sleepDay_merged.csv
Sleep Records                 (Unknown dims)    heartrate_seconds_merged.csv
                                    ↓
              [NOTEBOOK 1: Preprocessing]
                                    ↓
Cleaned Daily TS              (N_days, 14)      daily_clean.csv
                                    ↓
          [NOTEBOOK 2: Feature Extraction]
                                    ↓
Feature Vectors               (N_windows, 44)   X_scaled.npy
(7-day windows)                                 features.csv
Scaler                        StandardScaler    scaler.pkl
                                    ↓
             [NOTEBOOK 3: Clustering]
                                    ↓
Cluster Labels                (K=5)             kmeans.pkl + labels
                              (DBSCAN)          dbscan.pkl + labels
                              (Hierarchical)    hierarchical.pkl + labels
                              (GMM)             gmm.pkl + labels
Dimensionality Reduction      (2D)              X_pca.npy, X_umap.npy
                                    ↓
           [NOTEBOOK 4: Anomaly Detection]
                                    ↓
Anomaly Scores                (IF, AE, Ensem.) features_anomalies.csv
Anomaly Models                (IF, AE)          isolation_forest.pkl
                                                 autoencoder.h5
Thresholds                    JSON/NPY          ae_threshold.npy
                                                 anomaly_threshold.json
                                    ↓
            [NOTEBOOK 5: Evaluation]
                                    ↓
Metrics                       (Sil, DB, CH)     cluster_eval.csv
Cluster Profiles              (Stats/Cluster)   cluster_profiles.csv
Summary JSON                  (Stats)           model_summary.json
                                    ↓
              [BACKEND: FastAPI Inference]
```

---

## 🏗️ ARCHITECTURE: Strengths & Weaknesses

### Backend Integration

**✅ Good Design:**
1. ModelStore singleton pattern (clean model management)
2. Separate service modules (separation of concerns)
3. Feature vector computation matches notebook logic (reproducible)
4. Inference endpoints support real-time analysis

**⚠️ Gaps:**
1. No version tracking (models updated → old API clients get unexpected behavior)
2. No model performance monitoring in production
3. Error handling minimal (e.g., if scaler not loaded → RuntimeError)
4. No graceful fallback if models missing

---

## 📊 RECOMMENDATIONS: Priority-Ordered ACTION ITEMS

### 🔴 CRITICAL (Fix Before Deployment)

#### 1. **Implement Proper Train/Validation/Test Split**
- **File to modify:** Notebook 2
- **Action:**
  ```python
  # After loading features
  from sklearn.model_selection import train_test_split
  
  train_idx, test_idx = train_test_split(
      range(len(feat_df)), test_size=0.2, random_state=42
  )
  
  X_train = X_scaled[train_idx]
  X_test = X_scaled[test_idx]
  
  # Fit scaler on train only
  scaler = StandardScaler()
  X_train_scaled = scaler.fit_transform(X_train)
  X_test_scaled = scaler.transform(X_test)  # Use fitted scaler
  ```
- **Timeline:** 1-2 hours
- **Impact:** Eliminates data leakage; improves generalization estimates

#### 2. **Fix Autoencoder Training**
- **File:** Notebook 4
- **Action:** 
  - Pre-filter "clean" data using Isolation Forest at 5% contamination
  - Train AE only on clean subset
  - Evaluate on full dataset
  ```python
  # Identify clean windows
  clean_mask = ~(iso_forest.predict(X_train_scaled) == -1)
  X_clean = X_train_scaled[clean_mask]
  
  # Train AE on clean data
  ae.fit(X_clean, X_clean, epochs=50, ...)
  
  # Evaluate on all data
  ae_scores = compute_reconstruction_error(X_test_scaled)
  ```
- **Timeline:** 30 min
- **Impact:** Makes reconstruction error meaningful for anomaly detection

#### 3. **Quantify and Address Temporal Overlap**
- **Files:** Notebooks 2, 5
- **Actions:**
  1. Report overlap ratio: `(window_size - stride) / window_size = 6/7 ≈ 86%`
  2. Option A: Recompute with stride ≥ 3 (50% overlap) or stride=7 (0% overlap)
  3. Option B: Document limitation; use time-aware evaluation (e.g., group-wise CV)
  4. Option C: Verify results aren't artifacts using non-overlapping test set
- **Timeline:** 2-3 hours
- **Impact:** Validates result robustness; affects reproducibility claims

#### 4. **Add Ground Truth Validation**
- **New notebook:** "6_validation.ipynb"
- **Actions:**
  1. Identify clusters with obvious health patterns (e.g., high stress cluster)
  2. Do expert spot-check (domain knowledge review)
  3. If historical outcomes available: correlate clusters with future health events
  4. Create synthetic anomalies: inject extreme values; check detection
- **Timeline:** 4-6 hours (depends on data availability)
- **Impact:** Confirms practical utility

---

### ⚠️ HIGH-PRIORITY (Before Production)

#### 5. **Justify and Validate All Hyperparameters**
- **Files:** Notebooks 3, 4
- **Create:** "hyperparameter_sensitivity.ipynb"
- **Actions:**
  ```python
  # Example: K sensitivity for K-Means
  for k in range(2, 15):
      km = KMeans(n_clusters=k, ...)
      sil = silhouette_score(X_test_scaled, km.labels_)
      # Plot sil vs k
  
  # Example: contamination sensitivity for IF
  for cont in [0.01, 0.05, 0.10, 0.15]:
      if_model = IsolationForest(contamination=cont, ...)
      # Check how many samples flagged
  ```
- **Timeline:** 3-4 hours
- **Impact:** Shows method robustness; justifies choices

#### 6. **Implement Anomaly Detection Validation**
- **File:** Notebook 4 or new notebook
- **Actions:**
  1. Manually label 100-200 windows (or use proxy labels)
  2. Compute Precision, Recall, F1, ROC-AUC for threshold = 0.70
  3. Vary threshold; plot PR curve
  4. Identify optimal threshold (e.g., maximizing F1 or Youden's J)
  ```python
  from sklearn.metrics import precision_recall_curve, roc_curve
  precision, recall, thresholds = precision_recall_curve(y_true, anomaly_scores)
  fpr, tpr, thresholds = roc_curve(y_true, anomaly_scores)
  ```
- **Timeline:** 2-3 hours (if labels available) or 4-6 hours (if need to label)
- **Impact:** Quantifies detector performance; justifies threshold choice

#### 7. **Document Assumptions & Limitations**
- **File:** Update README.md + create ASSUMPTIONS.md
- **Content:**
  - Stride=1 sliding window overlap → implications
  - IQR outlier removal → validation on health data
  - Anomaly detection only on RF + AE (not OCSVM despite docs)
  - GMM soft assignments not used downstream
  - Zero attempt at external validation
- **Timeline:** 1 hour
- **Impact:** Sets expectations for model users; transparency

#### 8. **Add Feature Importance Analysis**
- **New notebook:** "feature_importance.ipynb"
- **Actions:**
  ```python
  from sklearn.inspection import permutation_importance
  
  # For clustering: show feature variance per cluster
  for cluster_id in range(BEST_K):
      cluster_data = X_test_scaled[kmeans.labels_ == cluster_id]
      print(f"Cluster {cluster_id} feature means:")
      print(feature_cols)
      print(cluster_data.mean(axis=0))
  
  # For anomaly detection: permutation importance on IF
  result = permutation_importance(
      iso_forest, X_test_scaled, y_true_anomalies, random_state=42
  )
  ```
- **Timeline:** 2 hours
- **Impact:** Interpretability; validates features are meaningful

---

### 📋 MEDIUM-PRIORITY (Before Next Release)

#### 9. **Implement Cluster Stability Analysis**
```python
# Re-fit K-Means 10 times with different initializations
labels_all = []
for seed in range(10):
    km = KMeans(n_clusters=5, random_state=seed, n_init=1)
    labels_all.append(km.fit_predict(X_test_scaled))

# Compare label consistency (Adjusted Rand Index)
from sklearn.metrics import adjusted_rand_score
ari_scores = []
for i in range(10):
    for j in range(i+1, 10):
        ari = adjusted_rand_score(labels_all[i], labels_all[j])
        ari_scores.append(ari)

print(f"ARI mean: {np.mean(ari_scores):.3f} (1.0 = perfect stability)")
```
- **Timeline:** 1 hour
- **Impact:** Validates reproducibility

#### 10. **Add Monitoring Dashboard Hooks**
- **File:** backend/app/routes/metrics.py (new)
- **Content:**
  ```python
  @router.get("/api/model-performance")
  async def get_model_performance():
      return {
          "last_training": "2026-04-14",
          "clustering_silhouette": 0.45,  # Mock
          "anomaly_f1": 0.72,             # From validation
          "inference_latency_ms": 45,
          "data_drift_detected": False
      }
  ```
- **Timeline:** 1-2 hours
- **Impact:** Enables production monitoring

---

### 📚 NICE-TO-HAVE (Improvements)

- Spectral clustering comparison
- Time-series specific distance metrics (DTW)
- Autoencoder with convolutional/LSTM layers
- Ensemble meta-learner instead of averaging
- Shap values for model interpretability
- Monte Carlo dropout for uncertainty quantification

---

## 🎯 CONCLUSION & VERDICT

### Overall Assessment

| Criterion | Rating | Evidence |
|-----------|--------|----------|
| **Problem Definition** | ✅ Clear | Well-scoped health trajectory discovery |
| **Data Understanding** | ⚠️ Fair | EDA minimal; missing pattern analysis |
| **Feature Engineering** | ⚠️ Fair | Creative derived features; overlap not addressed |
| **Algorithm Selection** | ✅ Good | Multiple approaches; good diversity |
| **Hyperparameter Tuning** | ❌ Poor | All hardcoded; no validation |
| **Model Evaluation** | ❌ Poor | No ground truth; metrics only unsupervised |
| **Production Readiness** | ❌ Not Ready | Data leakage, unvalidated thresholds, missing baselines |
| **Documentation** | ⚠️ Fair | Good narrative; missing technical details |

### Maturity Level

```
   ├─ Research Prototype      ← Current State
   ├─ Beta / Proof of Concept
   ├─ Pre-Production
   ├─ Production (requires major work)
   └─ Mature / Certified
```

**Current:** Research-quality foundation with good ML concepts but critical gaps in validation, reproducibility, and production engineering.

---

## ✅ QUICK WINS (if resources limited)

If you can only fix 3 things:

### **Top 3 Priorities**
1. **Add train/test split** → Eliminates data leakage immediately
2. **Fix AE training** → Makes anomaly detection theoretically sound
3. **Justify hyperparameters with sensitivity analysis** → Shows method robustness

**Time investment:** ~4-5 hours total  
**Impact:** Moves from "research prototype" → "viable beta"

---

## 📚 References & Standards

- **Clustering validation:** Kiselev et al. (2019) — "Challenges in unsupervised clustering"
- **Anomaly detection:** Goldstein & Uchida (2016) — "A Comparative Evaluation of Unsupervised Anomaly Detection"
- **Time series windowing:** Wen et al. (2020) — "Time series data augmentation for deep learning"
- **Data leakage:** Kaufman et al. (2012) — "Leakage in data mining: Formulation, detection, and avoidance"

---

**END OF AUDIT REPORT**

---

### 📌 Next Steps

1. **Acknowledge findings** with project stakeholders
2. **Prioritize fixes** based on risk/impact
3. **Create GitHub issues** for each red flag
4. **Assign ownership** & timelines
5. **Re-audit after fixes** before any production deployment

