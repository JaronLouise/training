"""
config.py
Centralized configuration for training pipeline

All hyperparameters and paths are defined here for easy modification.
"""

from __future__ import annotations

from pathlib import Path
from _paths import REPO_ROOT, DEFAULT_MASTER_INDEX_PATH, DEFAULT_FOLD_SPLITS_PATH, DEFAULT_OUTPUT_DIR


# ============================================
# DATA PATHS
# ============================================
MASTER_INDEX_PATH = DEFAULT_MASTER_INDEX_PATH
FOLD_SPLITS_PATH = DEFAULT_FOLD_SPLITS_PATH
OUTPUT_BASE_DIR = DEFAULT_OUTPUT_DIR / "stage1_refactored"


# ============================================
# TRAINING HYPERPARAMETERS
# ============================================
EPOCHS = 50
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
INPUT_SHAPE = (64, 64, 3)
NUM_CLASSES = 2

# Model selection
MODEL_NAME = 'EfficientNetB3'  # Options: 'EfficientNetB3', 'DenseNet121', 'ResNet50'

# ============================================
# CLASS IMBALANCE HANDLING
# ============================================
# Weight computation strategy
WEIGHT_STRATEGY = "medical"  # Options: "medical", "balanced", "sklearn"

# Medical weights parameters
SENSITIVITY_WEIGHT = 1.5  # Boost for positive class (1.5 = 50% boost)
MIN_WEIGHT = 0.5
MAX_WEIGHT = 5.0

# Loss function
LOSS_TYPE = "focal"  # Options: "focal", "weighted_ce", "sensitivity_specificity"
FOCAL_GAMMA = 2.5  # Focal loss focusing parameter (higher = more focus on hard examples)
LABEL_SMOOTHING = 0.05  # Label smoothing for regularization

# ============================================
# CALLBACKS
# ============================================
# Model checkpoint
CHECKPOINT_MONITOR = 'val_sensitivity'  # Primary metric for medical classification
CHECKPOINT_MODE = 'max'
SAVE_BEST_ONLY = True

# Early stopping
EARLY_STOPPING_MONITOR = 'val_sensitivity'
EARLY_STOPPING_PATIENCE = 10
EARLY_STOPPING_MODE = 'max'
RESTORE_BEST_WEIGHTS = True

# Learning rate reduction
LR_REDUCTION_MONITOR = 'val_loss'
LR_REDUCTION_FACTOR = 0.5
LR_REDUCTION_PATIENCE = 5
LR_REDUCTION_MIN_LR = 1e-7

# ============================================
# DATA AUGMENTATION
# ============================================
AUGMENT_TRAIN = True
AUGMENT_VAL = False

# ============================================
# REPRODUCIBILITY
# ============================================
RANDOM_SEED = 42

# ============================================
# GPU CONFIGURATION
# ============================================
GPU_MEMORY_GROWTH = True

# ============================================
# EVALUATION
# ============================================
CLASS_NAMES = ['No Ferning', 'Ferning']
POSITIVE_CLASS_INDEX = 1
THRESHOLD = 0.5  # Classification threshold

# ============================================
# CROSS-VALIDATION
# ============================================
N_FOLDS = 5
USE_STRATIFIED_KFOLD = True  # Ensure balanced class distribution per fold
