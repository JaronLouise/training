# How to Enable GPU Support for TensorFlow on Windows

## ⚠️ Important Update

**The `tensorflow-directml-plugin` package is NOT available on PyPI** and cannot be installed via pip. This is why you're getting the "no matching distribution found" error.

## Your Options

### Option 1: Use WSL2 with CUDA (BEST PERFORMANCE) ⭐

**Recommended for best GPU performance**

1. Install WSL2 (Windows Subsystem for Linux 2)
2. Install CUDA toolkit in WSL2
3. Install TensorFlow in WSL2
4. Run your training in WSL2

This gives you full CUDA support with the latest TensorFlow versions.

### Option 2: Downgrade to TensorFlow 2.10 (EASIEST) ⭐

**Works on Windows but requires Python 3.10 or 3.11**

TensorFlow 2.10 was the last version with native Windows GPU support.

**Steps:**
1. Install Python 3.11 (not 3.13)
2. Create new virtual environment
3. Install CUDA Toolkit 11.2 and cuDNN 8.1.0
4. Install TensorFlow 2.10:
   ```bash
   pip install tensorflow==2.10.0
   ```

### Option 3: Continue with CPU (CURRENT STATE)

Your current setup works fine, just slower:
- ✅ Training script runs successfully
- ✅ All features work
- ❌ Uses CPU only (much slower than GPU)

## Why DirectML Didn't Work

The `tensorflow-directml-plugin` package:
- ❌ Is not available on PyPI
- ❌ Cannot be installed via `pip install`
- ❌ May not support Python 3.13
- ❌ Has limited/experimental availability

This is why you got the error: "no matching distribution found for tensorflow-directml-plugin"

## Recommendation

**For immediate use:** Your current CPU setup works fine. Training will be slower but functional.

**For GPU acceleration:** 
- **Best option:** Use WSL2 with CUDA (full support, best performance)
- **Easier option:** Downgrade to TensorFlow 2.10 with Python 3.11

## Current Status

- ✅ Your training script works (CPU mode)
- ✅ All features functional
- ✅ GPU hardware detected (RTX 4050)
- ❌ TensorFlow cannot use GPU on Windows with version 2.20
- ❌ DirectML plugin not available via pip

## Note

The oneDNN messages you see are normal and not errors - they're just informational messages about CPU optimizations.
