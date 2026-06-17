import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def markdown_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip().splitlines()],
    }


def code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.strip().splitlines()],
    }


def notebook(cells: list[dict]) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


NOTEBOOKS = {
    "01_data_loading_cleaning.ipynb": [
        markdown_cell(
            """
            # 01 Data Loading and Cleaning

            This notebook documents the same raw-data ingestion and cleaning logic used by the backend pipeline.

            Steps:
            1. Load Fitbit archive sources
            2. Merge activity, sleep, and heart-rate tables
            3. Track observation coverage
            4. Apply user-aware imputation
            5. Save a reproducible daily dataset
            """
        ),
        code_cell(
            """
            from pathlib import Path
            import pandas as pd

            ROOT = Path('..').resolve()
            DAILY_PATH = ROOT / 'dataset' / 'processed' / 'daily_clean.csv'
            daily = pd.read_csv(DAILY_PATH, parse_dates=['date'])
            daily.head()
            """
        ),
        code_cell(
            """
            summary = {
                'rows': len(daily),
                'users': daily['user_id'].nunique(),
                'date_min': str(daily['date'].min().date()),
                'date_max': str(daily['date'].max().date()),
                'sleep_observed_rate': float(daily['sleep_observed'].mean()) if 'sleep_observed' in daily else None,
                'hr_observed_rate': float(daily['hr_observed'].mean()) if 'hr_observed' in daily else None,
            }
            summary
            """
        ),
    ],
    "02_feature_engineering.ipynb": [
        markdown_cell(
            """
            # 02 Feature Engineering

            This notebook mirrors the backend feature builder in `backend/app/services/trajectory.py`.

            Outputs:
            - Window-level statistical features
            - Derived balance and intensity features
            - Day-of-week context
            - Feature ordering aligned with `backend/models/feature_cols.json`
            """
        ),
        code_cell(
            """
            import json
            from pathlib import Path
            import pandas as pd

            ROOT = Path('..').resolve()
            features = pd.read_csv(ROOT / 'dataset' / 'processed' / 'features.csv')
            feature_cols = json.loads((ROOT / 'backend' / 'models' / 'feature_cols.json').read_text())
            features[feature_cols].head()
            """
        ),
        code_cell(
            """
            feature_audit = {
                'n_windows': len(features),
                'n_features': len(feature_cols),
                'missing_values': int(features[feature_cols].isna().sum().sum()),
            }
            feature_audit
            """
        ),
    ],
    "03_scaling_pca_clustering.ipynb": [
        markdown_cell(
            """
            # 03 Scaling, PCA, and Clustering

            This notebook inspects the trained production artifacts used by the backend:
            1. StandardScaler
            2. PCA projection
            3. Gaussian Mixture clustering
            4. Cluster distribution and separation metrics
            """
        ),
        code_cell(
            """
            import json
            from collections import Counter
            from pathlib import Path
            import joblib
            import pandas as pd

            ROOT = Path('..').resolve()
            model_dir = ROOT / 'backend' / 'models'
            scaler = joblib.load(model_dir / 'scaler_production.pkl')
            pca = joblib.load(model_dir / 'pca_production.pkl')
            cluster_model = joblib.load(model_dir / 'clustering_model.pkl')
            features = pd.read_csv(ROOT / 'dataset' / 'processed' / 'features.csv')
            feature_cols = json.loads((model_dir / 'feature_cols.json').read_text())
            X = scaler.transform(features[feature_cols])
            X_pca = pca.transform(X)
            labels = cluster_model.predict(X_pca)
            Counter(labels)
            """
        ),
        code_cell(
            """
            {
                'cluster_input_dim': getattr(cluster_model, 'n_features_in_', None),
                'pca_components': getattr(pca, 'n_components_', None),
                'explained_variance': float(getattr(pca, 'explained_variance_ratio_', [0, 0]).sum()),
            }
            """
        ),
    ],
    "04_anomaly_evaluation.ipynb": [
        markdown_cell(
            """
            # 04 Anomaly Detection and Evaluation

            This notebook aligns with the backend anomaly stack:
            1. Isolation Forest
            2. Dense autoencoder threshold
            3. Ensemble score interpretation
            4. Quality and warning analysis for uploads
            """
        ),
        code_cell(
            """
            from pathlib import Path
            import pandas as pd

            ROOT = Path('..').resolve()
            anomalies = pd.read_csv(ROOT / 'dataset' / 'processed' / 'features_anomalies.csv')
            anomalies[['anomaly_score', 'is_anomaly']].head()
            """
        ),
        code_cell(
            """
            {
                'rows': len(anomalies),
                'anomalies': int(anomalies['is_anomaly'].sum()),
                'anomaly_rate': float(anomalies['is_anomaly'].mean()),
                'max_score': float(anomalies['anomaly_score'].max()),
            }
            """
        ),
    ],
}


README = """# Refined Notebooks

These notebooks are lightweight, reproducible audit companions for the production backend.

Files:
- `01_data_loading_cleaning.ipynb`
- `02_feature_engineering.ipynb`
- `03_scaling_pca_clustering.ipynb`
- `04_anomaly_evaluation.ipynb`

They are intentionally aligned with:
- `backend/app/services/trajectory.py`
- `backend/app/services/model_store.py`
- `notebooks/retrain_realworld_pipeline.py`
"""


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "README.md").write_text(README, encoding="utf-8")

    for filename, cells in NOTEBOOKS.items():
        path = ROOT / filename
        path.write_text(json.dumps(notebook(cells), indent=2), encoding="utf-8")
        print(f"wrote {path.name}")


if __name__ == "__main__":
    main()
