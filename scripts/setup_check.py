"""
Setup and Verification Script for stage1_simple.py
Run this before training to ensure all dependencies and files are ready
"""

import os
import sys

# Fix Windows console encoding for special characters
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except:
        pass

print("="*60)
print("SETUP AND VERIFICATION FOR STAGE1_SIMPLE.PY")
print("="*60)

# ============================================
# 1. CHECK PYTHON VERSION
# ============================================
print("\n--- Python Version ---")
python_version = sys.version_info
print(f"Python {python_version.major}.{python_version.minor}.{python_version.micro}")
if python_version.major < 3 or (python_version.major == 3 and python_version.minor < 8):
    print("[!] Warning: Python 3.8+ recommended")
else:
    print("[OK] Python version OK")

# ============================================
# 2. CHECK REQUIRED PACKAGES
# ============================================
print("\n--- Checking Required Packages ---")
required_packages = {
    'numpy': 'numpy',
    'pandas': 'pandas',
    'tensorflow': 'tensorflow',
    'sklearn': 'scikit-learn',
    'matplotlib': 'matplotlib',
    'seaborn': 'seaborn',
    'cv2': 'opencv-python'
}

missing_packages = []
for module_name, package_name in required_packages.items():
    try:
        __import__(module_name)
        print(f"[OK] {package_name}")
    except ImportError as e:
        print(f"[X] {package_name} - MISSING")
        print(f"    Error: {str(e)}")
        missing_packages.append(package_name)

if missing_packages:
    print(f"\n[!] Missing packages: {', '.join(missing_packages)}")
    print("Install them with: pip install -r requirements.txt")
else:
    print("\n[OK] All required packages installed")

# ============================================
# 3. CHECK DATA FILES
# ============================================
print("\n--- Checking Data Files ---")

FOLD_SPLITS_PATH = "C:/Users/Jaron/Downloads/training/fold_splits.csv"
MASTER_INDEX_PATH = "C:/Users/Jaron/Downloads/training/master_patch_index.csv"
DATA_DIR = "C:/Users/Jaron/Downloads/dataset/dataset"

# Check CSV files
if os.path.exists(FOLD_SPLITS_PATH):
    print(f"[OK] fold_splits.csv found")
else:
    print(f"[X] fold_splits.csv NOT FOUND at {FOLD_SPLITS_PATH}")

if os.path.exists(MASTER_INDEX_PATH):
    print(f"[OK] master_patch_index.csv found")
    # Check if it has required columns
    try:
        import pandas as pd
        df = pd.read_csv(MASTER_INDEX_PATH, nrows=1)
        required_cols = ['sample_id', 'class', 'path', 'label_stage1']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            print(f"  [!] Missing columns: {missing_cols}")
        else:
            print(f"  [OK] Required columns present")
    except Exception as e:
        print(f"  [!] Could not verify columns: {e}")
else:
    print(f"[X] master_patch_index.csv NOT FOUND at {MASTER_INDEX_PATH}")

# Check data directory
if os.path.exists(DATA_DIR):
    print(f"[OK] Data directory found: {DATA_DIR}")
    # Count .npy files
    npy_count = 0
    try:
        for root, dirs, files in os.walk(DATA_DIR):
            npy_count += len([f for f in files if f.endswith('.npy')])
        print(f"  [OK] Found {npy_count} .npy files")
    except Exception as e:
        print(f"  [!] Could not count files: {e}")
else:
    print(f"[X] Data directory NOT FOUND at {DATA_DIR}")

# ============================================
# 4. CHECK OUTPUT DIRECTORY
# ============================================
print("\n--- Checking Output Directory ---")
OUTPUT_DIR = "C:/Users/Jaron/Downloads/training"
if os.path.exists(OUTPUT_DIR):
    print(f"[OK] Output directory exists: {OUTPUT_DIR}")
else:
    print(f"[!] Output directory will be created: {OUTPUT_DIR}")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"  [OK] Created")

# ============================================
# SUMMARY
# ============================================
print("\n" + "="*60)
print("SETUP SUMMARY")
print("="*60)

if missing_packages:
    print("\n[!] ACTION REQUIRED:")
    print("   Install missing packages:")
    print("   pip install -r requirements.txt")
    print("\n   Then run this setup script again to verify.")
else:
    print("\n[OK] All dependencies installed")
    print("[OK] Ready to run stage1_simple.py")
    print("\nNext step: python stage1_simple.py")

print("\n" + "="*60)
