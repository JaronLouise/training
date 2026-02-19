"""
train.py
Main training script for Stage 1 binary classification

Refactored training pipeline with:
- Proper class imbalance handling
- Stable focal loss (no retracing)
- Medical-specific metrics
- Clean session management
- Comprehensive evaluation
"""

from __future__ import annotations

import os
import sys
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from pathlib import Path
from datetime import datetime
import warnings

# Suppress warnings
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Import custom modules
from config import *
from models import get_model
from data_loader import NumpyDataGenerator, load_fold_data
from evaluation import evaluate_model, generate_evaluation_report
from imbalance import (
    compute_medical_weights,
    analyze_class_distribution,
    get_recommended_weights
)
from losses import FocalLoss, WeightedCategoricalCrossentropy
from metrics import get_medical_metrics

# Fix Windows console encoding
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except:
        pass


def setup_gpu():
    """Configure GPU settings"""
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        for gpu in gpus:
            if GPU_MEMORY_GROWTH:
                tf.config.experimental.set_memory_growth(gpu, True)
        print(f"✓ GPU: {tf.test.gpu_device_name()}")
        return True
    else:
        print("⚠ Using CPU (training will be slower)")
        return False


def setup_reproducibility():
    """Set random seeds for reproducibility"""
    np.random.seed(RANDOM_SEED)
    tf.random.set_seed(RANDOM_SEED)
    print(f"✓ Random seed set to {RANDOM_SEED}")


def compute_class_weights(y_train: np.ndarray) -> dict:
    """
    Compute class weights based on configuration.
    
    Args:
        y_train: Training labels
    
    Returns:
        Dictionary of class weights
    """
    if WEIGHT_STRATEGY == "medical":
        weights = compute_medical_weights(
            y_train,
            positive_class=POSITIVE_CLASS_INDEX,
            sensitivity_weight=SENSITIVITY_WEIGHT,
            min_weight=MIN_WEIGHT,
            max_weight=MAX_WEIGHT
        )
    elif WEIGHT_STRATEGY == "balanced":
        from imbalance import compute_balanced_weights
        weights = compute_balanced_weights(y_train, strategy="sklearn")
    else:
        weights = get_recommended_weights(y_train, use_case="medical_binary")
    
    return weights


def create_loss_function(class_weights: dict) -> keras.losses.Loss:
    """
    Create loss function based on configuration.
    
    Args:
        class_weights: Dictionary of class weights
    
    Returns:
        Configured loss function
    """
    if LOSS_TYPE == "focal":
        # Convert weights to alpha array for focal loss
        alpha = [class_weights[0], class_weights[1]]
        loss_fn = FocalLoss(
            alpha=alpha,
            gamma=FOCAL_GAMMA,
            label_smoothing=LABEL_SMOOTHING
        )
    elif LOSS_TYPE == "weighted_ce":
        loss_fn = WeightedCategoricalCrossentropy(
            class_weights=class_weights,
            label_smoothing=LABEL_SMOOTHING
        )
    else:
        # Default to focal loss
        alpha = [class_weights[0], class_weights[1]]
        loss_fn = FocalLoss(alpha=alpha, gamma=FOCAL_GAMMA)
    
    return loss_fn


def train_one_fold(
    fold_num: int,
    master_index: pd.DataFrame,
    fold_splits: pd.DataFrame,
    output_dir: Path
) -> dict:
    """
    Train model on one fold.
    
    Args:
        fold_num: Fold number (1-5)
        master_index: Master patch index DataFrame
        fold_splits: Fold splits DataFrame
        output_dir: Output directory for this fold
    
    Returns:
        Dictionary of evaluation metrics
    """
    print("\n" + "="*70)
    print(f"FOLD {fold_num}/{N_FOLDS}")
    print("="*70)
    
    # Create fold output directory
    fold_output_dir = output_dir / f"fold{fold_num}"
    fold_output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load fold data
    train_df, val_df = load_fold_data(
        master_index,
        fold_splits,
        fold_num,
        REPO_ROOT
    )
    
    print(f"Train: {len(train_df)} patches | Val: {len(val_df)} patches")
    
    # Analyze class distribution
    y_train = train_df['label_stage1'].values
    analyze_class_distribution(y_train, class_names=CLASS_NAMES)
    
    # Compute class weights
    print("\n--- Computing Class Weights ---")
    class_weights = compute_class_weights(y_train)
    print(f"Class weights: {class_weights}")
    
    # Create data generators
    train_gen = NumpyDataGenerator(
        train_df,
        batch_size=BATCH_SIZE,
        shuffle=True,
        augment=AUGMENT_TRAIN
    )
    
    val_gen = NumpyDataGenerator(
        val_df,
        batch_size=BATCH_SIZE,
        shuffle=False,
        augment=AUGMENT_VAL
    )
    
    print(f"Train batches: {len(train_gen)} | Val batches: {len(val_gen)}")
    
    # Build model
    print(f"\n--- Building {MODEL_NAME} ---")
    keras.backend.clear_session()  # Clear any previous models
    
    model = get_model(
        MODEL_NAME,
        input_shape=INPUT_SHAPE,
        num_classes=NUM_CLASSES
    )
    
    print(f"Model parameters: {model.count_params():,}")
    
    # Create loss function
    loss_fn = create_loss_function(class_weights)
    print(f"Loss function: {LOSS_TYPE} (gamma={FOCAL_GAMMA if LOSS_TYPE == 'focal' else 'N/A'})")
    
    # Get metrics
    metrics = get_medical_metrics(positive_class_index=POSITIVE_CLASS_INDEX)
    
    # Compile model
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss=loss_fn,
        metrics=metrics
    )
    
    print("✓ Model compiled with medical metrics")
    
    # Callbacks
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            str(fold_output_dir / "best_model.h5"),
            monitor=CHECKPOINT_MONITOR,
            mode=CHECKPOINT_MODE,
            save_best_only=SAVE_BEST_ONLY,
            verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor=EARLY_STOPPING_MONITOR,
            patience=EARLY_STOPPING_PATIENCE,
            mode=EARLY_STOPPING_MODE,
            restore_best_weights=RESTORE_BEST_WEIGHTS,
            verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor=LR_REDUCTION_MONITOR,
            factor=LR_REDUCTION_FACTOR,
            patience=LR_REDUCTION_PATIENCE,
            min_lr=LR_REDUCTION_MIN_LR,
            verbose=1
        ),
        keras.callbacks.CSVLogger(
            str(fold_output_dir / "history.csv")
        )
    ]
    
    # Train
    print(f"\n{'='*70}")
    print(f"TRAINING - Fold {fold_num}")
    print(f"{'='*70}")
    
    start_time = datetime.now()
    
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1
        # Note: NO class_weight parameter - handled by loss function
    )
    
    elapsed = (datetime.now() - start_time).total_seconds()
    print(f"\n✓ Training complete ({elapsed:.0f}s)")
    
    # Evaluate
    print(f"\n{'='*70}")
    print(f"EVALUATION - Fold {fold_num}")
    print(f"{'='*70}")
    
    val_gen.reset()
    y_pred_proba = model.predict(val_gen, verbose=0)
    y_true = val_df['label_stage1'].values
    
    # Generate comprehensive report
    metrics_dict = generate_evaluation_report(
        y_true=y_true,
        y_pred_proba=y_pred_proba,
        threshold=THRESHOLD,
        class_names=CLASS_NAMES,
        save_dir=fold_output_dir,
        prefix=f"fold{fold_num}_"
    )
    
    # Add fold info
    metrics_dict['fold'] = fold_num
    metrics_dict['model'] = MODEL_NAME
    metrics_dict['train_samples'] = len(train_df)
    metrics_dict['val_samples'] = len(val_df)
    
    # Clean up
    del model
    keras.backend.clear_session()
    tf.keras.backend.clear_session()
    
    return metrics_dict


def main():
    """Main training function"""
    print("="*70)
    print("STAGE 1 TRAINING - REFACTORED PIPELINE")
    print("="*70)
    print(f"Model: {MODEL_NAME}")
    print(f"Loss: {LOSS_TYPE}")
    print(f"Weight strategy: {WEIGHT_STRATEGY}")
    print(f"Output: {OUTPUT_BASE_DIR}")
    print("="*70)
    
    # Setup
    setup_reproducibility()
    setup_gpu()
    
    # Load data
    print("\n--- Loading Data ---")
    if not MASTER_INDEX_PATH.exists():
        raise FileNotFoundError(f"Master index not found: {MASTER_INDEX_PATH}")
    if not FOLD_SPLITS_PATH.exists():
        raise FileNotFoundError(f"Fold splits not found: {FOLD_SPLITS_PATH}")
    
    master_index = pd.read_csv(MASTER_INDEX_PATH)
    fold_splits = pd.read_csv(FOLD_SPLITS_PATH)
    
    print(f"✓ Loaded {len(master_index)} patches from {master_index['sample_id'].nunique()} samples")
    
    # Create output directory
    OUTPUT_BASE_DIR.mkdir(parents=True, exist_ok=True)
    
    # Train on all folds
    all_results = []
    
    for fold_num in range(1, N_FOLDS + 1):
        try:
            results = train_one_fold(
                fold_num,
                master_index,
                fold_splits,
                OUTPUT_BASE_DIR
            )
            all_results.append(results)
            
            # Save incremental results
            results_df = pd.DataFrame(all_results)
            results_df.to_csv(OUTPUT_BASE_DIR / "all_results.csv", index=False)
            
        except Exception as e:
            print(f"\n✗ Error training fold {fold_num}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Summary
    if all_results:
        results_df = pd.DataFrame(all_results)
        
        print("\n" + "="*70)
        print("CROSS-VALIDATION SUMMARY")
        print("="*70)
        
        print(f"\nAverage Metrics Across {len(all_results)} Folds:")
        print(f"  Sensitivity:  {results_df['sensitivity'].mean():.4f} ± {results_df['sensitivity'].std():.4f}")
        print(f"  Specificity:   {results_df['specificity'].mean():.4f} ± {results_df['specificity'].std():.4f}")
        print(f"  Balanced Acc:  {results_df['balanced_accuracy'].mean():.4f} ± {results_df['balanced_accuracy'].std():.4f}")
        print(f"  F1-Score:      {results_df['f1_score'].mean():.4f} ± {results_df['f1_score'].std():.4f}")
        print(f"  AUC:           {results_df['auc'].mean():.4f} ± {results_df['auc'].std():.4f}")
        
        print(f"\n✓ All results saved to: {OUTPUT_BASE_DIR / 'all_results.csv'}")
        print(f"✓ Individual fold results in: {OUTPUT_BASE_DIR}")
    else:
        print("\n✗ No successful folds completed")


if __name__ == "__main__":
    main()
