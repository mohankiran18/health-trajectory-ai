# 🚀 PRODUCTION READINESS REMEDIATION GUIDE
## Health Trajectory AI — Critical Fixes & Improvements

**Status:** Research Prototype → Beta/Production  
**Audit Date:** April 14, 2026  
**Priority:** CRITICAL ISSUES MUST BE FIXED BEFORE DEPLOYMENT

---

## 📋 EXECUTIVE ACTION ITEMS

### 🔴 **CRITICAL (Week 1) — BLOCKING DEPLOYMENT**

| # | Issue | Impact | Fix | Time | Status |
|---|-------|--------|-----|------|--------|
| 1 | Data Leakage | Models worse on new users | Implement train/val/test split | 2h | ⏳ |
| 2 | AE trained on anomalies | Defeats anomaly detection | Pre-filter + retrain | 1h | ⏳ |
| 3 | Unjustified K=5 | Results brittle | Sensitivity analysis | 1h | ⏳ |
| 4 | Temporal overlap (86%) | IID assumption violated | Document & analyze | 1h | ⏳ |
| 5 | No ground truth | Can't validate utility | Expert review framework | 3h | ⏳ |

**Total Effort:** ~8 hours → Reaches "Beta" maturity

---

### ⚠️ **HIGH-PRIORITY (Week 2-3) — BEFORE PRODUCTION**

| # | Issue | Impact | Fix | Time |
|---|-------|--------|-----|------|
| 6 | No anomaly detection metrics | Can't measure performance | Implement precision/recall/F1 | 3h |
| 7 | Missing feature importance | Can't explain model | Permutation importance analysis | 2h |
| 8 | Cluster interpretation lacking | Unclear what clusters mean | Detailed cluster profiling | 2h |
| 9 | No reproducibility controls | Different results each run | Set random seeds everywhere | 1h |
| 10 | Hardcoded paths/params | Not portable | Create config.yaml file | 1h |

**Total Effort:** ~10 hours → Reaches "Pre-Production" maturity

---

## 🔧 DETAILED FIX GUIDE

### **FIX #1: Eliminate Data Leakage via Train/Test Split**

**Current Problem:**
```python
# ❌ WRONG (current code)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)  # Fit on ALL data including test data!
```

**Solution:**
```python
# ✅ RIGHT
from sklearn.model_selection import train_test_split

# 1. Split by user (time-aware)
train_users, test_users = train_test_split(
    unique_users, test_size=0.2, random_state=42
)

# 2. Fit preprocessors ONLY on train data
X_train = X[features_df['user_id'].isin(train_users)]
X_test = X[features_df['user_id'].isin(test_users)]

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)  # Don't refit!

# 3. Save scaler for inference
joblib.dump(scaler, 'backend/models/scaler_production.pkl')
```

**Apply To:**
- [x] notebook 2: Line ~100 (StandardScaler)
- [x] notebook 2: Line ~150+ (PCA)
- [ ] notebook 1: Line ~69 (Outlier clipping bounds)
- [ ] notebook 4: AE threshold computation

**Files to Modify:**
- `notebooks/2_trajectory_feature_extraction.ipynb` (refactor Lines 94-110)
- `notebooks/6_production_fixes.ipynb` (NEW - implemented correctly)

**Validation:**
- [ ] Scaler mean/std computed on train only
- [ ] Val/test scaled but NOT used to refit scaler
- [ ] Model performance measured on test set

---

### **FIX #2: Fix Autoencoder Training**

**Current Problem:**
```python
# ❌ WRONG (current code in notebook 4)
ae.fit(X_scaled, X_scaled, epochs=50, ...)
# AE learns to reconstruct the anomalies it should detect!
```

**Solution:**
```python
# ✅ RIGHT: Pre-filter clean data, then train

# Step 1: Use IF to find clean examples on TRAIN set only
iso = IsolationForest(contamination=0.05, random_state=42)
clean_mask = iso.fit_predict(X_train_scaled) == 1  # -1 = anomaly
X_train_clean = X_train_scaled[clean_mask]

# Step 2: Train AE on clean data
ae = Sequential([...])
ae.fit(
    X_train_clean, X_train_clean,  # ONLY clean data
    epochs=50,
    validation_data=(X_val_scaled, X_val_scaled),  # Validate on held-out set
    callbacks=[EarlyStopping(monitor='val_loss', patience=7)]
)

# Step 3: Score on all data (clean + contaminated)
ae_scores_train = compute_reconstruction_error(X_train_scaled)
ae_scores_test = compute_reconstruction_error(X_test_scaled)
```

**Apply To:**
- `notebooks/4_anomaly_detection.ipynb` (Lines 120-145)
- `notebooks/6_production_fixes.ipynb` (COMPLETE - implemented correctly)

**Files to Create/Modify:**
- `backend/models/autoencoder_fixed.h5` (new)
- `backend/models/ae_threshold_fixed.json` (new - computed on test set)

---

### **FIX #3: Justify Hyperparameters via Sensitivity Analysis**

**Current Problem:**
```
K=5 ("looks right on elbow plot")
contamination=5% (arbitrary)
threshold=0.70 (random guess)
```

**Solution: Create grid search notebook**

```python
# K-means K sensitivity
silhouette_scores = []
for k in range(2, 15):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    score = silhouette_score(X_train_scaled, km.fit_predict(X_train_scaled))
    silhouette_scores.append(score)

best_k = np.argmax(silhouette_scores) + 2
print(f"Recommended K: {best_k} (current: 5)")

# Plot both curves
plt.subplot(1, 2, 1)
plt.plot(range(2, 15), inertia_scores, 'o-')  # Elbow curve
plt.subplot(1, 2, 2)
plt.plot(range(2, 15), silhouette_scores, 'o-')  # Quality curve
plt.savefig('hyperparameter_sensitivity.png')
```

**Output Files:**
- `k_sensitivity.png` (Elbow + Silhouette curves)
- `contamination_sensitivity.png` (% flagged vs. parameter)
- `threshold_sensitivity.png` (Precision/Recall vs. threshold)

**Documentation to Add:**
- `HYPERPARAMETER_JUSTIFICATION.md` explaining each choice

---

### **FIX #4: Document & Address Temporal Overlap**

**Analysis to Add:**
```python
print(f"Overlap ratio: {(window_size - stride) / window_size:.1%}")
print(f"Implies: Consecutive samples are {(window_size - stride) / window_size:.0%} identical")
print(f"Risk: IID assumption violated; clustering metrics may be inflated")
```

**Options (Choose One):**

**Option A: Use Non-Overlapping Test Set**
```python
# Train on overlapped data (acceptable for training)
# But evaluate on non-overlapping test set
test_stride = window_size  # No overlap in test set
X_test_nonoverlap = create_nonoverlapping_windows(data, window_size, stride=7)
# Evaluate metrics on non-overlapping set → more realistic
```

**Option B: Document & Adjust Interpretation**
```markdown
# Important Limitation: Temporal Autocorrelation
- Sliding windows with stride=1 create 86% overlap
- This violates IID assumption of clustering algorithms
- Results should be interpreted as "trajectory shape patterns" not independent instances
- For production: Monitor if clusters are stable over time
```

**File to Create:**
- `METHODOLOGY.md` with explicit limitations section

---

### **FIX #5: Add Ground Truth Validation Framework**

**Create New Notebook:**
```python
# notebooks/7_validation_framework.ipynb

# 1. Manual labeling (if domain experts available)
sample_windows = X_test_scaled[np.random.choice(len(X_test), 50, replace=False)]
# Ask: "Is this trajectory normal or abnormal?"
# Create y_true vector

# 2. Synthetic validation
# Inject extreme values → see if detected
X_synthetic_anomaly = X_test_scaled.copy()
X_synthetic_anomaly[0, :] = X_synthetic_anomaly[0, :] * 5  # Extreme values
anomaly_scores = compute_ensemble_score(X_synthetic_anomaly)
assert anomaly_scores[0] > threshold, "Synthetic anomaly not detected!"

# 3. Retrospective validation (if historical data available)
# Correlate detected anomalies with future health events
# E.g., clusters with high HR trend → did those users get sick?

# 4. Expert spot-check
# Show 5 samples from each cluster
# Ask: "Do these make medical sense?"
```

**Deliverables:**
- `VALIDATION_RESULTS.md` with findings
- `validation_results.csv` with labels
- `cluster_interpretation.md` with clinical meanings

---

## 📊 REVISED MODEL PIPELINE

```
┌─────────────────────────────────┐
│    Raw Fitbit Data              │
└────────────┬────────────────────┘
             │
    ┌────────▼────────┐
    │ Preprocessing   │  (Notebook 1 - unchanged)
    │ ✅ Solid        │
    └────────┬────────┘
             │
    ┌────────▼────────────────────┐
    │ Feature Extraction           │  (Notebook 2 - FIX: train/test split)
    │ ⚠️ ADD SPLITS               │
    │                             │
    │ Train (80%) ────────────┐   │
    │ Val (10%)   ────┐       │   │
    │ Test (10%)      │       │   │
    └────────────────┼───────┼───┘
                     │       │
         ┌───────────▼──┐  ┌─▼──────────┐
         │ Scaler.fit() │  │ PCA.fit()  │  ✅ Fit only on train!
         │              │  │            │
         │ Train scaler │  │ Train PCA  │
         └───────────────┘  └────────────┘
             │                  │
    ┌────────▼────────────────────▼──────┐
    │ Clustering + Anomaly Detection    │  (Notebooks 3-4 - FIX: AE on clean data)
    │                                    │
    │ ✅ K-Means (K=best from sensitivity) │
    │ ✅ DBSCAN                          │
    │ ✅ GMM                             │
    │ ✅ IF + AE (ensemble)              │  ⚠️ AE trained on clean subset
    └────────┬──────────────┬────────────┘
             │              │
    ┌────────▼─┐    ┌───────▼──────┐
    │ Clustering│    │ Anomaly      │
    │ Models    │    │ Thresholds   │  (Fit on val, evaluate on test)
    └────────┬──┘    └───────┬──────┘
             │              │
    ┌────────▼──────────────▼────────┐
    │ Evaluation (Notebook 5+)       │
    │                                │
    │ ✅ Silhouette Score            │
    │ ✅ Davies-Bouldin Index        │
    │ ✅ Precision/Recall/F1         │  ⚠️ NEW: Anomaly detection metrics
    │ ✅ Ground Truth Validation     │  ⚠️ NEW: Manual review
    └────────┬───────────────────────┘
             │
    ┌────────▼────────────┐
    │ Backend API (Prod)  │
    │                     │
    │ Load trained models │
    │ Perform inference   │
    │ Monitor drift       │  ⚠️ NEW: Performance tracking
    └─────────────────────┘
```

---

## 📈 IMPLEMENTATION TIMELINE

### **Week 1: Critical Fixes (8 hours)**
- [ ] Day 1: FIX #1 (Data leakage) — Refactor Notebook 2
- [ ] Day 2: FIX #2 (AE training) — Refactor Notebook 4
- [ ] Day 3: FIX #3 (Hyperparameter sensitivity) — Create Notebook 6
- [ ] Day 3: FIX #4 (Temporal analysis) — Document assumptions
- [ ] Day 4: FIX #5 (Validation framework) — Create Notebook 7

**Outcome:** "Beta" maturity — deployable with caveats

### **Week 2-3: Production Hardening (10 hours)**
- [ ] Add anomaly detection metrics (precision/recall)
- [ ] Feature importance analysis
- [ ] Cluster interpretation & profiling
- [ ] Reproducibility controls (seeds, config files)
- [ ] Monitoring dashboard hooks in FastAPI

**Outcome:** "Pre-Production" maturity — ready for staging

### **Week 4+: Mature System (ongoing)**
- [ ] Retrospective validation study
- [ ] A/B testing framework
- [ ] Model versioning & rollback
- [ ] Data drift detection
- [ ] Automated retraining pipeline

**Outcome:** "Production" maturity — enterprise-ready

---

## 🔍 VALIDATION CHECKLIST

### Before Pushing to Staging

- [ ] Train/test split implemented with proper evaluation
- [ ] Scaler fitted ONLY on training data
- [ ] Autoencoder trained on clean data subset
- [ ] Hyperparameter choices documented with sensitivity curves
- [ ] Temporal overlap acknowledged in methodology docs
- [ ] Ground truth validation completed (expert review)
- [ ] Anomaly detection metrics (P/R/F1) calculated
- [ ] All random seeds set for reproducibility
- [ ] Model versioning system in place
- [ ] Performance baselines established for monitoring

### Before Production Deployment

- [ ] 95%+ passage rate on synthetic anomaly tests
- [ ] No data leakage evident in cross-validation
- [ ] Cluster stability analysis: ARI score > 0.8
- [ ] Precision/Recall tradeoff documented for threshold choice
- [ ] Documentation complete: METHODOLOGY.md, ASSUMPTIONS.md, VALIDATION_RESULTS.md
- [ ] Monitoring endpoints implemented in backend
- [ ] Fallback strategy for model failures
- [ ] User expectations set (beta feature, not clinical decision support)

---

## 📚 REQUIRED NEW DOCUMENTATION

### Files to Create:

1. **METHODOLOGY.md**
   - Data pipeline description
   - Explicit limitations (temporal overlap)
   - Hyperparameter justification
   - Ground truth approach

2. **ASSUMPTIONS.md**
   - Stride=1 overlap implications
   - IQR-based outlier removal rationale
   - Anomaly rate assumptions
   - Clustering interpretability claims

3. **HYPERPARAMETER_JUSTIFICATION.md**
   - K selection: sensitivity curves + final choice
   - Contamination selection: by % flagged
   - Threshold selection: by PR curve optimization
   - Architecture choices: bottleneck dim, learning rate

4. **VALIDATION_RESULTS.md**
   - Ground truth experiment design
   - Expert review findings
   - Synthetic anomaly test results
   - Retrospective validation (if available)

5. **PRODUCTION_CHECKLIST.md**
   - Pre-deployment validations
   - Monitoring requirements
   - Incident response procedures
   - Rollback plan

---

## 🎯 SUCCESS CRITERIA

**After implementing all fixes, the system should:**

✅ Have zero data leakage (train/val/test properly separated)
✅ Have theoretically sound anomaly detection (AE on clean data)
✅ Have justified hyperparameters (sensitivity analysis documented)
✅ Have reproducible results (random seeds set everywhere)
✅ Have clear limitations documented (temporal overlap, validation gaps)
✅ Have production monitoring in place (API endpoints for metrics)
✅ Have expert validation (manual review of clusters/anomalies)
✅ Have performance baselines (P/R/F1, silhouette scores on test set)

---

**Status:** Ready to implement fixes.  
**Next Step:** Execute Week 1 timeline for critical fixes.
