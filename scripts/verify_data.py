"""
Data Verification Script
Run this FIRST to verify your .npy files and CSV format.

This repo is structured so that machine-specific files (CSVs, outputs) live under `local/`.
By default, this script looks for:
- local/data/master_patch_index.csv
- local/data/fold_splits.csv
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from _paths import (
    DEFAULT_FOLD_SPLITS_PATH,
    DEFAULT_MASTER_INDEX_PATH,
    DEFAULT_OUTPUT_DIR,
    ensure_dir,
)

# ============================================
# CONFIGURATION
# ============================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify CSVs and .npy paths for training.")
    parser.add_argument(
        "--master-index",
        type=Path,
        default=DEFAULT_MASTER_INDEX_PATH,
        help="Path to master_patch_index.csv (default: local/data/master_patch_index.csv)",
    )
    parser.add_argument(
        "--fold-splits",
        type=Path,
        default=DEFAULT_FOLD_SPLITS_PATH,
        help="Path to fold_splits.csv (default: local/data/fold_splits.csv)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to write outputs (default: local/outputs)",
    )
    return parser.parse_args()


args = parse_args()
MASTER_INDEX_PATH = args.master_index
FOLD_SPLITS_PATH = args.fold_splits
OUTPUT_DIR = ensure_dir(args.output_dir)

print("="*60)
print("DATA VERIFICATION SCRIPT")
print("="*60)

# ============================================
# 1. CHECK CSV FILES
# ============================================
print("\n--- Checking CSV Files ---")

# Check master index
if not MASTER_INDEX_PATH.exists():
    print(f"✗ Master index not found: {MASTER_INDEX_PATH}")
    sys.exit(1)
else:
    print(f"✓ Master index found")
    master_index = pd.read_csv(MASTER_INDEX_PATH)
    print(f"  Rows: {len(master_index)}")
    print(f"  Columns: {list(master_index.columns)}")

# Check fold splits
if not FOLD_SPLITS_PATH.exists():
    print(f"✗ Fold splits not found: {FOLD_SPLITS_PATH}")
    sys.exit(1)
else:
    print(f"✓ Fold splits found")
    fold_splits = pd.read_csv(FOLD_SPLITS_PATH)
    print(f"  Rows: {len(fold_splits)}")
    print(f"  Columns: {list(fold_splits.columns)}")

# ============================================
# 2. CHECK REQUIRED COLUMNS
# ============================================
print("\n--- Checking Required Columns ---")

required_columns = ['sample_id', 'class', 'path', 'label_stage1']
missing_columns = [col for col in required_columns if col not in master_index.columns]

if missing_columns:
    print(f"✗ Missing columns: {missing_columns}")
    print("Available columns:", list(master_index.columns))
    sys.exit(1)
else:
    print(f"✓ All required columns present")

# ============================================
# 3. CHECK CLASS DISTRIBUTION
# ============================================
print("\n--- Class Distribution ---")

print("\n3-Class Distribution:")
print(master_index['class'].value_counts())

print("\nStage 1 Binary Distribution:")
stage1_dist = master_index['label_stage1'].value_counts()
print(f"  Ferning (PF+CF): {stage1_dist.get(1, 0)} patches")
print(f"  No Ferning (NF): {stage1_dist.get(0, 0)} patches")

# ============================================
# 4. CHECK FILE PATHS
# ============================================
print("\n--- Checking File Paths ---")

# Sample first 5 paths
sample_paths = master_index['path'].head(5).tolist()
print("\nSample paths:")
for i, path in enumerate(sample_paths, 1):
    print(f"  {i}. {path}")
    exists = os.path.exists(path)
    status = "✓" if exists else "✗"
    print(f"     {status} {'Exists' if exists else 'NOT FOUND'}")

# Check all paths
print("\nChecking all file paths...")
all_paths = master_index['path'].tolist()
existing = sum(1 for p in all_paths if os.path.exists(p))
missing = len(all_paths) - existing

print(f"  Total paths: {len(all_paths)}")
print(f"  ✓ Existing: {existing}")
print(f"  ✗ Missing: {missing}")

if missing > 0:
    print(f"\n⚠ WARNING: {missing} files not found!")
    print("Sample missing paths:")
    missing_paths = [p for p in all_paths if not os.path.exists(p)][:5]
    for path in missing_paths:
        print(f"  - {path}")

# ============================================
# 5. CHECK .NPY FILE FORMAT
# ============================================
print("\n--- Checking .npy File Format ---")

# Load first existing file
existing_paths = [p for p in all_paths if os.path.exists(p)]
if len(existing_paths) == 0:
    print("✗ No .npy files found to check!")
    sys.exit(1)

test_path = existing_paths[0]
print(f"\nLoading test file: {os.path.basename(test_path)}")

try:
    img = np.load(test_path)
    print(f"✓ Successfully loaded .npy file")
    print(f"  Shape: {img.shape}")
    print(f"  Data type: {img.dtype}")
    print(f"  Value range: [{img.min():.4f}, {img.max():.4f}]")
    
    # Expected format
    if img.shape == (64, 64, 3):
        print(f"  ✓ Shape is correct (64, 64, 3)")
    elif img.shape == (64, 64):
        print(f"  ⚠ Shape is (64, 64) - will add color channels")
    else:
        print(f"  ✗ Unexpected shape! Expected (64, 64, 3) or (64, 64)")
    
    # Value range check
    if img.max() <= 1.0:
        print(f"  ✓ Values normalized to [0, 1]")
    elif img.max() <= 255:
        print(f"  ⚠ Values in [0, 255] range - will normalize")
    else:
        print(f"  ✗ Unexpected value range!")
    
except Exception as e:
    print(f"✗ Error loading .npy file: {e}")
    sys.exit(1)

# ============================================
# 6. VISUALIZE SAMPLE PATCHES
# ============================================
print("\n--- Visualizing Sample Patches ---")

try:
    # Sample one from each class
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    for idx, class_name in enumerate(['PF', 'CF', 'NF']):
        class_samples = master_index[master_index['class'] == class_name]
        if len(class_samples) == 0:
            print(f"⚠ No samples found for class {class_name}")
            continue
        
        # Get first existing file for this class
        class_paths = class_samples['path'].tolist()
        class_path = next((p for p in class_paths if os.path.exists(p)), None)
        
        if class_path is None:
            print(f"✗ No existing files for class {class_name}")
            continue
        
        # Load and display
        img = np.load(class_path)
        
        # Handle grayscale
        if img.ndim == 2:
            img_display = np.stack([img] * 3, axis=-1)
        else:
            img_display = img
        
        # Normalize for display
        if img_display.max() > 1.0:
            img_display = img_display / 255.0
        
        axes[idx].imshow(img_display)
        axes[idx].set_title(f'{class_name} - {os.path.basename(class_path)}', fontsize=10)
        axes[idx].axis('off')
    
    plt.tight_layout()
    
    # Save visualization
    output_path = OUTPUT_DIR / "data_verification_samples.png"
    plt.savefig(str(output_path), dpi=150, bbox_inches='tight')
    print(f"✓ Sample visualization saved to: {output_path}")
    plt.close()
    
except Exception as e:
    print(f"⚠ Could not create visualization: {e}")

# ============================================
# 7. CHECK FOLD SPLITS
# ============================================
print("\n--- Checking Fold Splits ---")

for fold_num in range(1, 6):
    fold_data = fold_splits[fold_splits['fold'] == fold_num]
    train_samples = fold_data[fold_data['split'] == 'train']['sample_id'].tolist()
    val_samples = fold_data[fold_data['split'] == 'val']['sample_id'].tolist()
    
    train_df = master_index[master_index['sample_id'].isin(train_samples)]
    val_df = master_index[master_index['sample_id'].isin(val_samples)]
    
    print(f"\nFold {fold_num}:")
    print(f"  Train samples: {len(train_samples)} ({len(train_df)} patches)")
    print(f"  Val samples: {len(val_samples)} ({len(val_df)} patches)")
    
    # Check for leakage
    train_sample_set = set(train_df['sample_id'])
    val_sample_set = set(val_df['sample_id'])
    overlap = train_sample_set.intersection(val_sample_set)
    
    if len(overlap) > 0:
        print(f"  ✗ LEAKAGE DETECTED! {len(overlap)} samples in both train and val")
    else:
        print(f"  ✓ No leakage - image-level split maintained")

# ============================================
# SUMMARY
# ============================================
print("\n" + "="*60)
print("VERIFICATION SUMMARY")
print("="*60)

all_checks_passed = True

# Check 1: CSV files exist
if not (os.path.exists(MASTER_INDEX_PATH) and os.path.exists(FOLD_SPLITS_PATH)):
    print("✗ CSV files missing")
    all_checks_passed = False
else:
    print("✓ CSV files found")

# Check 2: Required columns
if missing_columns:
    print("✗ Required columns missing")
    all_checks_passed = False
else:
    print("✓ Required columns present")

# Check 3: File paths
if missing > 0:
    print(f"✗ {missing} .npy files not found")
    all_checks_passed = False
else:
    print("✓ All .npy files exist")

# Check 4: .npy format
if img.shape in [(64, 64, 3), (64, 64)]:
    print("✓ .npy file format is compatible")
else:
    print("✗ .npy file format is unexpected")
    all_checks_passed = False

print("="*60)

if all_checks_passed:
    print("\n🎉 ALL CHECKS PASSED!")
    print("✓ Your data is ready for training")
    print("\nNext step: Run scripts/train_stage1_npy.py")
else:
    print("\n⚠ SOME CHECKS FAILED")
    print("Please fix the issues above before training")

print("\n" + "="*60)