"""
Visualization script: PCA scatter, anomaly score distribution, feature distributions.
Generates PNG plots in scripts/plots/ directory.
"""
import json, sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from backend.app.services.trajectory import build_feature_row, WINDOW_SIZE

MODEL_DIR = PROJECT_ROOT / "backend" / "models"
TEST_CSV_DIR = PROJECT_ROOT / "test_csv"
PLOT_DIR = PROJECT_ROOT / "scripts" / "plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

def load_artifacts():
    scaler = joblib.load(MODEL_DIR / "scaler_production.pkl")
    pca = joblib.load(MODEL_DIR / "pca_production.pkl")
    iso = joblib.load(MODEL_DIR / "anomaly_model.pkl")
    feat_cols = json.loads((MODEL_DIR / "feature_cols.json").read_text())
    ae = None
    try:
        import tensorflow as tf
        for p in ["autoencoder_fixed.h5", "autoencoder.h5"]:
            if (MODEL_DIR / p).exists():
                ae = tf.keras.models.load_model(str(MODEL_DIR / p), compile=False)
                break
    except Exception:
        pass
    return scaler, pca, iso, ae, feat_cols

def process_csv(csv_path, feature_cols):
    df = pd.read_csv(csv_path)
    if "Id" in df.columns and "user_id" not in df.columns:
        df = df.rename(columns={"Id": "user_id"})
    if "ActivityDate" in df.columns and "date" not in df.columns:
        df = df.rename(columns={"ActivityDate": "date"})
    if "date" not in df.columns or "user_id" not in df.columns:
        return None
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["hr_observed"] = df["hr_mean"].notna().astype(float) if "hr_mean" in df.columns else 0.0
    df["sleep_observed"] = df["TotalMinutesAsleep"].notna().astype(float) if "TotalMinutesAsleep" in df.columns else 0.0
    df = df.sort_values(["user_id", "date"]).reset_index(drop=True)
    windows = []
    for uid, udf in df.groupby("user_id"):
        udf = udf.sort_values("date").reset_index(drop=True)
        for s in range(0, len(udf) - WINDOW_SIZE + 1):
            windows.append(build_feature_row(udf.iloc[s:s+WINDOW_SIZE]))
    if not windows:
        return None
    X = pd.DataFrame(windows).reindex(columns=feature_cols, fill_value=0.0).to_numpy(dtype=float)
    return np.nan_to_num(X, nan=0.0)

def main():
    scaler, pca, iso, ae, feat_cols = load_artifacts()
    ae_thresh = 1.4064
    csvs = sorted(TEST_CSV_DIR.glob("*.csv"))
    
    all_data = {}
    for p in csvs:
        X = process_csv(p, feat_cols)
        if X is not None:
            all_data[p.stem] = X

    # ── Plot 1: PCA Scatter ──
    fig, ax = plt.subplots(figsize=(12, 8))
    colors = plt.cm.tab10(np.linspace(0, 1, len(all_data)))
    for i, (name, X) in enumerate(all_data.items()):
        Xs = scaler.transform(X)
        coords = pca.transform(Xs)
        ax.scatter(coords[:, 0], coords[:, 1], c=[colors[i]], label=name, alpha=0.7, s=40, edgecolors='white', linewidth=0.5)
    ax.set_xlabel("PCA Component 1", fontsize=12)
    ax.set_ylabel("PCA Component 2", fontsize=12)
    ax.set_title("PCA Projection: All Test CSV Profiles", fontsize=14, fontweight='bold')
    ax.legend(fontsize=8, loc='upper right', framealpha=0.9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "pca_scatter.png", dpi=150)
    print(f"  Saved: {PLOT_DIR / 'pca_scatter.png'}")

    # ── Plot 2: Anomaly Score Distribution ──
    fig, ax = plt.subplots(figsize=(12, 6))
    names, scores = [], []
    for name, X in all_data.items():
        Xs = scaler.transform(X)
        if_s = np.clip(-iso.score_samples(Xs), 0, 1)
        ae_s = np.zeros(len(X))
        if ae is not None:
            recon = ae.predict(Xs, verbose=0)
            ae_s = np.clip(np.mean((Xs - recon)**2, axis=1) / ae_thresh, 0, 1)
        combined = (if_s + ae_s) / 2.0
        names.append(name)
        scores.append(combined)
    
    bp = ax.boxplot(scores, labels=names, patch_artist=True, vert=True)
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    ax.axhline(y=0.50, color='green', linestyle='--', alpha=0.7, label='LOW/MED threshold (0.50)')
    ax.axhline(y=0.72, color='red', linestyle='--', alpha=0.7, label='MED/HIGH threshold (0.72)')
    ax.set_ylabel("Combined Anomaly Score", fontsize=12)
    ax.set_title("Anomaly Score Distribution by Profile", fontsize=14, fontweight='bold')
    ax.legend(fontsize=9)
    plt.xticks(rotation=45, ha='right', fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "anomaly_scores.png", dpi=150)
    print(f"  Saved: {PLOT_DIR / 'anomaly_scores.png'}")

    # ── Plot 3: Key Feature Distributions (z-scores) ──
    key_feats = ["TotalSteps__mean", "SedentaryMinutes__mean", "TotalMinutesAsleep__mean", "hr_mean__mean"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for ax_i, feat in enumerate(key_feats):
        ax = axes[ax_i // 2][ax_i % 2]
        idx = feat_cols.index(feat) if feat in feat_cols else None
        if idx is None:
            continue
        for i, (name, X) in enumerate(all_data.items()):
            Xs = scaler.transform(X)
            z_vals = Xs[:, idx]
            ax.hist(z_vals, bins=12, alpha=0.5, label=name, color=colors[i])
        ax.axvline(x=0, color='black', linestyle='-', linewidth=1.5, alpha=0.5)
        ax.axvline(x=-2, color='red', linestyle=':', alpha=0.5)
        ax.axvline(x=2, color='red', linestyle=':', alpha=0.5)
        ax.set_title(feat, fontsize=11, fontweight='bold')
        ax.set_xlabel("Z-score (std devs from training mean)")
        ax.legend(fontsize=6, loc='upper right')
        ax.grid(True, alpha=0.2)
    fig.suptitle("Feature Z-Score Distributions (New vs Old CSVs)", fontsize=14, fontweight='bold')
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "feature_distributions.png", dpi=150)
    print(f"  Saved: {PLOT_DIR / 'feature_distributions.png'}")

    # ── Plot 4: Before/After Comparison ──
    old_csvs = ["athlete_user", "ideal_user", "sedentary_user", "irregular_user"]
    new_csvs = ["athlete_high_activity", "healthy_normal", "sedentary_office_worker", "noisy_edge_case"]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    for ax, csv_list, title in [(ax1, old_csvs, "BEFORE: Old CSVs"), (ax2, new_csvs, "AFTER: New Calibrated CSVs")]:
        for i, name in enumerate(csv_list):
            if name not in all_data:
                continue
            X = all_data[name]
            Xs = scaler.transform(X)
            coords = pca.transform(Xs)
            ax.scatter(coords[:, 0], coords[:, 1], label=name, alpha=0.7, s=50)
        ax.set_xlabel("PCA 1")
        ax.set_ylabel("PCA 2")
        ax.set_title(title, fontsize=13, fontweight='bold')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    
    fig.suptitle("Before/After: PCA Cluster Spread Comparison", fontsize=14, fontweight='bold')
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "before_after_pca.png", dpi=150)
    print(f"  Saved: {PLOT_DIR / 'before_after_pca.png'}")
    
    print(f"\n  All plots saved to {PLOT_DIR.resolve()}")

if __name__ == "__main__":
    main()
