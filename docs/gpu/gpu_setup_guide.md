# GPU Setup Guide for TensorFlow on Windows

## Problem
You have an NVIDIA GeForce RTX 4050 GPU, but TensorFlow is not detecting it.

## Root Cause
**TensorFlow 2.11+ does NOT support NVIDIA GPUs on Windows Native.** TensorFlow 2.10 was the last version with Windows GPU support.

## Solutions

### Option 1: Use TensorFlow-DirectML (Recommended for Windows)
DirectML allows TensorFlow to use your GPU on Windows without CUDA.

```bash
pip uninstall tensorflow
pip install tensorflow-directml-plugin
```

**Note:** This uses DirectML instead of CUDA, but will utilize your GPU.

### Option 2: Use WSL2 with CUDA (Best Performance)
1. Install WSL2 on Windows
2. Install CUDA toolkit in WSL2
3. Install TensorFlow in WSL2
4. Run your training script in WSL2

This gives you full CUDA support and best performance.

### Option 3: Downgrade to TensorFlow 2.10 (Not Recommended)
- TensorFlow 2.10 was the last version with Windows GPU support
- But it doesn't support Python 3.13
- You'd need to downgrade Python to 3.10 or 3.11

## Current Status
- ✅ GPU Hardware: NVIDIA GeForce RTX 4050 (detected by nvidia-smi)
- ✅ CUDA Driver: 12.5 (installed)
- ❌ TensorFlow GPU Support: Not available (Windows + TF 2.20)
- ❌ Python 3.13: Very new, limited TensorFlow compatibility

## Recommended Action
**Use TensorFlow-DirectML** - it's the easiest solution for Windows:

```bash
pip uninstall tensorflow
pip install tensorflow-directml-plugin
```

Then verify with:
```python
import tensorflow as tf
print(tf.config.list_physical_devices('GPU'))
```

## Performance Note
- DirectML may be slightly slower than CUDA
- But still much faster than CPU-only training
- For best performance, consider WSL2 + CUDA setup
