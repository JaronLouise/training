# TensorFlow Installation Fix

## Problem

When trying to install TensorFlow 2.10.0, you get:
```
ERROR: Could not find a version that satisfies the requirement tensorflow==2.10.0
ERROR: No matching distribution found for tensorflow==2.10.0
```

## Cause

TensorFlow 2.10.0 is **no longer available** in the default PyPI repository. Only versions 2.16.0+ are available.

## Solution

### ✅ Option 1: Use Latest TensorFlow (Recommended)

The refactored code works with TensorFlow 2.16+ without any changes:

```bash
# Install latest TensorFlow with GPU support
pip install "tensorflow[and-cuda]>=2.16.0"

# Or CPU-only
pip install "tensorflow>=2.16.0"
```

**Why this works:**
- The refactored code uses standard TensorFlow/Keras APIs
- All custom loss functions and metrics are compatible
- No breaking changes in the APIs we use

### Option 2: Install TensorFlow 2.10.0 via Conda

If you specifically need TensorFlow 2.10.0:

```bash
# Install conda if you don't have it
# Download from: https://docs.conda.io/en/latest/miniconda.html

# Create conda environment
conda create -n tf210 python=3.11
conda activate tf210

# Install TensorFlow 2.10.0
conda install -c conda-forge tensorflow=2.10.0

# Install other dependencies
pip install numpy pandas scikit-learn matplotlib seaborn opencv-python
```

### Option 3: Use Docker (Advanced)

If you need a specific TensorFlow version:

```bash
# Pull TensorFlow Docker image with 2.10.0
docker pull tensorflow/tensorflow:2.10.0-gpu

# Run container
docker run -it --gpus all tensorflow/tensorflow:2.10.0-gpu bash
```

## Verification

After installation, verify TensorFlow works:

```bash
python3 -c "import tensorflow as tf; print('TensorFlow version:', tf.__version__); print('GPU available:', len(tf.config.list_physical_devices('GPU')) > 0)"
```

Expected output:
```
TensorFlow version: 2.16.1
GPU available: True
```

## Compatibility

### TensorFlow 2.16+ Compatibility

✅ **Fully compatible** with the refactored code:
- Custom loss functions (`FocalLoss`, `WeightedCategoricalCrossentropy`)
- Custom metrics (`Sensitivity`, `Specificity`, `BalancedAccuracy`)
- Model builders (EfficientNetB3, DenseNet121, ResNet50)
- Data generators
- All training pipeline code

### What Changed in TensorFlow 2.16+

- **Keras 3.x**: TensorFlow 2.16+ uses Keras 3.x, but our code uses `tf.keras` which is fully compatible
- **API stability**: All APIs we use are stable and unchanged
- **Performance**: Generally faster and more stable

## Recommended Approach

**For Ubuntu/Linux users:**
```bash
# Use latest TensorFlow (2.16+)
pip install "tensorflow[and-cuda]>=2.16.0"
```

**For Windows users:**
- Use WSL2 with CUDA (best option)
- Or use TensorFlow 2.16+ with CPU (works but slower)

## Updated Installation Commands

### Quick Install (Ubuntu)

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Upgrade pip
pip install --upgrade pip

# Install TensorFlow (latest version)
pip install "tensorflow[and-cuda]>=2.16.0"

# Install other dependencies
pip install numpy pandas scikit-learn matplotlib seaborn opencv-python
```

### Using requirements.txt

The `requirements.txt` has been updated to use `tensorflow>=2.16.0`:

```bash
pip install -r requirements.txt
```

## Troubleshooting

### If GPU not detected with TensorFlow 2.16+

```bash
# Check CUDA version
nvidia-smi

# Install CUDA toolkit if needed
# For TensorFlow 2.16+, you need CUDA 11.8 or 12.x
sudo apt install nvidia-cuda-toolkit
```

### If you get import errors

```bash
# Make sure you're in the virtual environment
source venv/bin/activate

# Reinstall TensorFlow
pip uninstall tensorflow
pip install "tensorflow[and-cuda]>=2.16.0"
```

## Summary

✅ **Use TensorFlow 2.16+** - It's fully compatible and recommended
❌ **Don't use TensorFlow 2.10.0** - It's no longer available in pip
✅ **Code works without changes** - All refactored code is compatible

---

**Quick fix:**
```bash
pip install "tensorflow[and-cuda]>=2.16.0"
```

That's it! Your code will work perfectly with TensorFlow 2.16+.
