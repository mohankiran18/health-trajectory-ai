"""
ml_pipeline_utils.py
Utilities for production-ready ML pipeline with proper train/val/test splits,
reproducibility controls, and validation helpers.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Dict, List
import joblib
import json
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import warnings

warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION & REPRODUCIBILITY
# ============================================================================

class MLConfig:
    """Central configuration for reproducible ML pipeline."""
    
    # Paths
    DATA_DIR = Path('dataset/processed')
    MODEL_DIR = Path('backend/models')
    NOTEBOOK_DIR = Path('notebooks')
    
    # Random seeds (for reproducibility)
    RANDOM_STATE = 42
    NUMPY_SEED = 42
    
    # Data split ratios
    TRAIN_RATIO = 0.80
    VAL_RATIO = 0.10
    TEST_RATIO = 0.10
    
    # Feature engineering
    WINDOW_SIZE = 7
    WINDOW_STRIDE = 1
    
    # Clustering
    BEST_K = 5  # Will be updated by sensitivity analysis
    
    # Anomaly detection
    CONTAMINATION = 0.05
    ANOMALY_THRESHOLD = 0.70
    AE_THRESHOLD_PERCENTILE = 95  # For setting reconstruction error threshold
    
    # Validation
    VALIDATION_SAMPLE_SIZE = 5000  # For faster metric computation
    
    @classmethod
    def save(cls, filepath: Path):
        """Save config to JSON for reproducibility."""
        config = {
            'random_state': cls.RANDOM_STATE,
            'train_ratio': cls.TRAIN_RATIO,
            'val_ratio': cls.VAL_RATIO,
            'test_ratio': cls.TEST_RATIO,
            'window_size': cls.WINDOW_SIZE,
            'window_stride': cls.WINDOW_STRIDE,
            'best_k': cls.BEST_K,
            'contamination': cls.CONTAMINATION,
            'anomaly_threshold': cls.ANOMALY_THRESHOLD,
        }
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(config, f, indent=2)
    
    @classmethod
    def load(cls, filepath: Path):
        """Load config from JSON."""
        with open(filepath) as f:
            config = json.load(f)
        for key, value in config.items():
            if hasattr(cls, key.upper()):
                setattr(cls, key.upper(), value)


def set_seeds(seed: int = 42):
    """Set all random seeds for reproducibility."""
    np.random.seed(seed)
    # For tensorflow/torch if used
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


# ============================================================================
# DATA SPLITTING & LOADING
# ============================================================================

def load_features_and_metadata() -> Tuple[np.ndarray, pd.DataFrame]:
    """
    Load pre-computed features and metadata.
    
    Returns:
        X: Feature matrix (N_samples, N_features)
        metadata: DataFrame with user_id, date, kmeans_label, etc.
    """
    X = np.load(MLConfig.DATA_DIR / 'X_scaled.npy')
    metadata = pd.read_csv(MLConfig.DATA_DIR / 'features_labeled.csv')
    
    assert len(X) == len(metadata), "Feature/metadata mismatch"
    return X, metadata


def create_user_stratified_split(
    metadata: pd.DataFrame,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Create train/val/test split stratified by user.
    
    This ensures that all windows from a user go to the same set,
    preventing data leakage.
    
    Args:
        metadata: DataFrame with 'user_id' column
        train_ratio: Proportion for training (default 0.80)
        val_ratio: Proportion for validation (default 0.10)
        test_ratio: Proportion for testing (default 0.10)
        random_state: Seed for reproducibility
    
    Returns:
        train_mask, val_mask, test_mask: Boolean arrays indexing each set
    """
    from sklearn.model_selection import train_test_split
    
    # Get unique users
    unique_users = metadata['user_id'].unique()
    np.random.seed(random_state)
    
    # Split users
    train_users, temp_users = train_test_split(
        unique_users,
        test_size=(1.0 - train_ratio),
        random_state=random_state
    )
    
    # Split remaining into val and test
    val_test_ratio = test_ratio / (val_ratio + test_ratio)
    val_users, test_users = train_test_split(
        temp_users,
        test_size=val_test_ratio,
        random_state=random_state
    )
    
    # Create boolean masks
    train_mask = metadata['user_id'].isin(train_users).values
    val_mask = metadata['user_id'].isin(val_users).values
    test_mask = metadata['user_id'].isin(test_users).values
    
    print(f"✅ DATA SPLIT SUMMARY (User-Stratified):")
    print(f"   Train: {train_mask.sum():6d} samples ({100*train_mask.sum()/len(metadata):5.1f}%) | {len(train_users):2d} users")
    print(f"   Val:   {val_mask.sum():6d} samples ({100*val_mask.sum()/len(metadata):5.1f}%) | {len(val_users):2d} users")
    print(f"   Test:  {test_mask.sum():6d} samples ({100*test_mask.sum()/len(metadata):5.1f}%) | {len(test_users):2d} users")
    print()
    
    return train_mask, val_mask, test_mask


def split_features(
    X: np.ndarray,
    masks: Tuple[np.ndarray, np.ndarray, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Split feature matrix using provided masks.
    
    Args:
        X: Feature matrix
        masks: Tuple of (train_mask, val_mask, test_mask)
    
    Returns:
        Dictionary with 'train', 'val', 'test' keys
    """
    train_mask, val_mask, test_mask = masks
    return {
        'train': X[train_mask],
        'val': X[val_mask],
        'test': X[test_mask],
        'masks': {'train': train_mask, 'val': val_mask, 'test': test_mask}
    }


# ============================================================================
# PREPROCESSOR FITTING (TRAIN ONLY)
# ============================================================================

def fit_scaler_on_train(X_train: np.ndarray) -> StandardScaler:
    """
    Fit StandardScaler on TRAINING data only.
    
    This is crucial to avoid data leakage:
    - Scaler statistics (μ, σ) learned from train set
    - Applied to val/test WITHOUT refitting
    
    Args:
        X_train: Training feature matrix
    
    Returns:
        Fitted scaler object
    """
    scaler = StandardScaler()
    scaler.fit(X_train)
    
    print(f"✅ SCALER FITTED (on train set only):")
    print(f"   Features: {len(scaler.mean_)}")
    print(f"   Mean (first 5): {scaler.mean_[:5]}")
    print(f"   Std (first 5):  {scaler.scale_[:5]}")
    print()
    
    return scaler


def fit_pca_on_train(X_train: np.ndarray, n_components: int = 2) -> PCA:
    """
    Fit PCA on TRAINING data only.
    
    Args:
        X_train: Training feature matrix
        n_components: Number of PCA components
    
    Returns:
        Fitted PCA object
    """
    pca = PCA(n_components=n_components, random_state=MLConfig.RANDOM_STATE)
    pca.fit(X_train)
    
    print(f"✅ PCA FITTED (on train set only):")
    print(f"   Components: {n_components}")
    print(f"   Explained variance ratio: {pca.explained_variance_ratio_}")
    print(f"   Cumulative variance: {pca.explained_variance_ratio_.sum():.1%}")
    print()
    
    return pca


def apply_train_fitted_preprocessors(
    splits: Dict[str, np.ndarray],
    scaler: StandardScaler,
    pca: PCA = None
) -> Dict[str, Dict[str, np.ndarray]]:
    """
    Apply train-fitted preprocessors to all sets (train, val, test).
    
    CRITICAL: Transform using scaler/PCA fit on train only.
    Never refit on val/test.
    
    Args:
        splits: Dictionary from split_features()
        scaler: Fitted StandardScaler
        pca: Optional fitted PCA
    
    Returns:
        Dictionary with scaled and optionally PCA-transformed features
    """
    train_mask = splits['masks']['train']
    val_mask = splits['masks']['val']
    test_mask = splits['masks']['test']
    
    # Scale all sets using train-fitted scaler
    X_train_scaled = scaler.transform(splits['train'])
    X_val_scaled = scaler.transform(splits['val'])
    X_test_scaled = scaler.transform(splits['test'])
    
    result = {
        'scaled': {
            'train': X_train_scaled,
            'val': X_val_scaled,
            'test': X_test_scaled,
        }
    }
    
    # Apply PCA if provided
    if pca is not None:
        result['pca'] = {
            'train': pca.transform(X_train_scaled),
            'val': pca.transform(X_val_scaled),
            'test': pca.transform(X_test_scaled),
        }
    
    print(f"✅ PREPROCESSING APPLIED:")
    print(f"   Train scaled shape: {X_train_scaled.shape}")
    print(f"   Val scaled shape:   {X_val_scaled.shape}")
    print(f"   Test scaled shape:  {X_test_scaled.shape}")
    if pca:
        print(f"   PCA components: {pca.n_components_}")
    print()
    
    return result


# ============================================================================
# VALIDATION UTILITIES
# ============================================================================

def check_no_data_leakage(splits: Dict[str, np.ndarray]) -> bool:
    """
    Sanity check: verify that splits don't overlap.
    
    Args:
        splits: Output from split_features()
    
    Returns:
        True if no leakage detected
    """
    train_mask = splits['masks']['train']
    val_mask = splits['masks']['val']
    test_mask = splits['masks']['test']
    
    # Check mutual exclusivity
    assert not (train_mask & val_mask).any(), "Train/Val overlap!"
    assert not (train_mask & test_mask).any(), "Train/Test overlap!"
    assert not (val_mask & test_mask).any(), "Val/Test overlap!"
    
    # Check coverage
    assert (train_mask | val_mask | test_mask).all(), "Not all samples covered!"
    
    print("✅ NO DATA LEAKAGE DETECTED (splits are mutually exclusive)")
    print()
    return True


def document_temporal_overlap(window_size: int = 7, stride: int = 1):
    """
    Document the temporal overlap issue and its implications.
    
    Args:
        window_size: Size of sliding windows
        stride: Stride between windows
    """
    overlap_ratio = (window_size - stride) / window_size
    
    print("⚠️  TEMPORAL OVERLAP DOCUMENTATION:")
    print(f"   Window size: {window_size} days")
    print(f"   Stride: {stride} day(s)")
    print(f"   Overlap: {overlap_ratio:.1%}")
    print()
    print("   Implications:")
    print(f"   - Consecutive samples are {overlap_ratio:.0%} identical")
    print("   - IID assumption partially violated")
    print("   - Clustering metrics may be slightly inflated")
    print()
    print("   Mitigation:")
    print("   - Use non-overlapping test set for rigorous evaluation (NOT YET IMPLEMENTED)")
    print("   - Document assumption in methodology")
    print("   - Monitor cluster stability over time in production")
    print()


def save_split_metadata(splits: Dict[str, np.ndarray], metadata: pd.DataFrame, filepath: Path):
    """
    Save split information for reproducibility.
    
    Args:
        splits: From split_features()
        metadata: Original metadata DataFrame
        filepath: Where to save the split info
    """
    split_info = {
        'train_indices': np.where(splits['masks']['train'])[0].tolist(),
        'val_indices': np.where(splits['masks']['val'])[0].tolist(),
        'test_indices': np.where(splits['masks']['test'])[0].tolist(),
        'n_samples': len(metadata),
        'n_features': 44,  # From notebook 2
        'timestamp': pd.Timestamp.now().isoformat(),
    }
    
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, 'w') as f:
        json.dump(split_info, f, indent=2)
    
    print(f"✅ Split metadata saved to {filepath}")


# ============================================================================
# SAVE ARTIFACTS FOR BACKEND
# ============================================================================

def save_production_artifacts(
    scaler: StandardScaler,
    pca: PCA,
    split_info: Dict,
    output_dir: Path = None
):
    """
    Save preprocessors and metadata for backend inference.
    
    Args:
        scaler: Fitted StandardScaler
        pca: Fitted PCA
        split_info: Dictionary with split information
        output_dir: Where to save (default: backend/models)
    """
    if output_dir is None:
        output_dir = Path('backend/models')
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save scaler
    scaler_path = output_dir / 'scaler_production.pkl'
    joblib.dump(scaler, scaler_path)
    print(f"✅ Saved: {scaler_path}")
    
    # Save PCA
    pca_path = output_dir / 'pca_production.pkl'
    joblib.dump(pca, pca_path)
    print(f"✅ Saved: {pca_path}")
    
    # Save split info
    split_info_path = output_dir / 'split_info.json'
    with open(split_info_path, 'w') as f:
        json.dump(split_info, f, indent=2, default=str)
    print(f"✅ Saved: {split_info_path}")
    
    # Save config
    config_path = output_dir / 'ml_config.json'
    MLConfig.save(config_path)
    print(f"✅ Saved: {config_path}")


if __name__ == '__main__':
    # Example usage
    set_seeds(MLConfig.RANDOM_STATE)
    X, metadata = load_features_and_metadata()
    masks = create_user_stratified_split(metadata)
    splits = split_features(X, masks)
    check_no_data_leakage(splits)
    document_temporal_overlap()
    scaler = fit_scaler_on_train(splits['train'])
    pca = fit_pca_on_train(splits['train'])
    preprocessed = apply_train_fitted_preprocessors(splits, scaler, pca)
