# Training Script Cleanup Guide

## 🎯 Which Script Solves Your Issues?

**✅ USE THIS: `scripts/train.py`** - This is the **refactored version** that solves ALL your issues:

- ✅ **Class imbalance handling** - Medical weights + Focal Loss
- ✅ **No specificity collapse** - Weight constraints prevent collapse
- ✅ **No tf.function retracing** - Stable loss implementation
- ✅ **Stable across folds** - Proper session management
- ✅ **Medical metrics** - Sensitivity, specificity, balanced accuracy
- ✅ **Clean modular design** - Easy to maintain

## 📁 Script Analysis

### ✅ KEEP - Main Training Script

**`scripts/train.py`** ⭐ **USE THIS ONE**
- **Purpose**: Main refactored training pipeline
- **Status**: ✅ Solves all issues
- **Features**: 
  - Proper class imbalance handling
  - Stable focal loss (no retracing)
  - Medical metrics
  - Clean session management
  - Comprehensive evaluation
- **Action**: **KEEP - This is your main script**

### ❌ ARCHIVE/DELETE - Superseded Scripts

**`scripts/train_improved.py`**
- **Purpose**: Earlier attempt at improvement
- **Status**: ❌ Superseded by `train.py`
- **Why**: `train.py` is more complete and better organized
- **Action**: **DELETE or ARCHIVE** (not needed anymore)

**`scripts/train_stage1_npy.py`**
- **Purpose**: Original simplified training script
- **Status**: ❌ Doesn't have all the fixes
- **Why**: Missing proper imbalance handling, retracing fixes
- **Action**: **DELETE or ARCHIVE** (superseded by `train.py`)

**`scripts/stage1_full_training.py`**
- **Purpose**: Trains multiple models across all folds
- **Status**: ⚠️ Works but doesn't have all fixes
- **Why**: Missing proper imbalance handling, retracing fixes
- **Action**: **ARCHIVE** (can be kept for reference, but `train.py` is better)

**`scripts/legacy_train_stage1_images.py`**
- **Purpose**: Legacy script for image files (not .npy)
- **Status**: ❌ Not used (you use .npy files)
- **Action**: **DELETE** (not relevant to your workflow)

### ✅ KEEP - Supporting Modules

**Core Modules (Required by `train.py`):**
- ✅ `scripts/models.py` - Model builders
- ✅ `scripts/data_loader.py` - Data loading utilities
- ✅ `scripts/evaluation.py` - Evaluation functions
- ✅ `scripts/config.py` - Configuration
- ✅ `scripts/imbalance.py` - Class weight computation
- ✅ `scripts/losses.py` - Custom loss functions
- ✅ `scripts/metrics.py` - Medical metrics
- ✅ `scripts/_paths.py` - Path utilities

**Utility Scripts (Useful for debugging/setup):**
- ✅ `scripts/check_gpu.py` - Check GPU availability
- ✅ `scripts/verify_data.py` - Verify data format
- ✅ `scripts/test_tensorflow.py` - Test TensorFlow installation
- ✅ `scripts/setup_check.py` - Setup verification

**Documentation:**
- ✅ `scripts/BEST_PRACTICES.py` - Best practices guide
- ✅ `scripts/README.md` - Module documentation

## 🗑️ Recommended Cleanup

### Option 1: Archive (Recommended)

Create an `archive/` folder and move old scripts there:

```bash
mkdir scripts/archive
mv scripts/train_improved.py scripts/archive/
mv scripts/train_stage1_npy.py scripts/archive/
mv scripts/stage1_full_training.py scripts/archive/
mv scripts/legacy_train_stage1_images.py scripts/archive/
```

### Option 2: Delete

If you're confident you don't need them:

```bash
# Delete superseded scripts
rm scripts/train_improved.py
rm scripts/train_stage1_npy.py
rm scripts/legacy_train_stage1_images.py

# Keep stage1_full_training.py if you want to train multiple models
# (but train.py is recommended)
```

## 📊 Script Comparison

| Script | Issues Fixed | Status | Action |
|--------|-------------|--------|--------|
| `train.py` | ✅ All | ✅ Current | **USE THIS** |
| `train_improved.py` | ⚠️ Partial | ❌ Old | Delete/Archive |
| `train_stage1_npy.py` | ❌ None | ❌ Old | Delete/Archive |
| `stage1_full_training.py` | ⚠️ Partial | ⚠️ Works | Archive |
| `legacy_train_stage1_images.py` | ❌ N/A | ❌ Legacy | Delete |

## 🚀 How to Use the Refactored Script

### Basic Usage

```bash
# From project root
python3 scripts/train.py
```

### Configuration

Edit `scripts/config.py` to customize:
- Model selection
- Loss function
- Training parameters
- Class weight strategy

### Output

Results saved to: `local/outputs/stage1_refactored/`

## ✅ Final Structure

After cleanup, your `scripts/` folder should look like:

```
scripts/
├── train.py              ← MAIN SCRIPT (use this)
├── models.py             ← Required
├── data_loader.py        ← Required
├── evaluation.py         ← Required
├── config.py             ← Required
├── imbalance.py          ← Required
├── losses.py             ← Required
├── metrics.py            ← Required
├── _paths.py             ← Required
├── check_gpu.py          ← Utility
├── verify_data.py        ← Utility
├── test_tensorflow.py    ← Utility
├── setup_check.py        ← Utility
├── BEST_PRACTICES.py     ← Documentation
└── README.md             ← Documentation
```

## 🎯 Summary

**Use:** `scripts/train.py` - This solves all your issues

**Delete/Archive:**
- `train_improved.py` (superseded)
- `train_stage1_npy.py` (superseded)
- `legacy_train_stage1_images.py` (not relevant)

**Optional:**
- `stage1_full_training.py` (archive if you want to keep for reference)

---

**Quick cleanup command:**

```bash
# Create archive folder
mkdir -p scripts/archive

# Move old scripts
mv scripts/train_improved.py scripts/archive/
mv scripts/train_stage1_npy.py scripts/archive/
mv scripts/legacy_train_stage1_images.py scripts/archive/

# Optional: Archive stage1_full_training.py too
mv scripts/stage1_full_training.py scripts/archive/
```

Then use `scripts/train.py` for all your training! 🚀
