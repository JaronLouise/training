"""
TensorFlow Diagnostic Script
Run this to test if TensorFlow is working correctly
"""

import sys
import os

print("="*60)
print("TENSORFLOW DIAGNOSTIC TEST")
print("="*60)

# Test 1: Import TensorFlow
print("\n[1] Testing TensorFlow import...")
try:
    import tensorflow as tf
    print(f"[OK] TensorFlow imported successfully")
    print(f"     Version: {tf.__version__}")
except Exception as e:
    print(f"[ERROR] Failed to import TensorFlow: {e}")
    sys.exit(1)

# Test 2: Check Python version compatibility
print("\n[2] Checking Python version...")
python_version = sys.version_info
print(f"     Python {python_version.major}.{python_version.minor}.{python_version.micro}")
if python_version.major == 3 and python_version.minor >= 13:
    print(f"     [!] Python 3.13 is very new - TensorFlow may have compatibility issues")
    print(f"     [!] Consider using Python 3.11 or 3.12 for better compatibility")

# Test 3: Check GPU availability
print("\n[3] Checking GPU availability...")
try:
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"[OK] GPU devices found: {len(gpus)}")
        for i, gpu in enumerate(gpus):
            print(f"     GPU {i}: {gpu.name}")
    else:
        print("[INFO] No GPU found - will use CPU")
except Exception as e:
    print(f"[WARNING] Could not check GPU: {e}")

# Test 4: Test basic TensorFlow operations
print("\n[4] Testing basic TensorFlow operations...")
try:
    # Create a simple tensor
    a = tf.constant([[1.0, 2.0], [3.0, 4.0]])
    b = tf.constant([[1.0, 1.0], [0.0, 1.0]])
    c = tf.matmul(a, b)
    result = c.numpy()
    print(f"[OK] Basic operations work")
    print(f"     Test result: {result}")
except Exception as e:
    print(f"[ERROR] Basic operations failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 5: Test Keras
print("\n[5] Testing Keras...")
try:
    from tensorflow import keras
    print(f"[OK] Keras imported successfully")
    print(f"     Keras version: {keras.__version__}")
except Exception as e:
    print(f"[ERROR] Keras import failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 6: Test EfficientNetB3 (used in stage1_simple.py)
print("\n[6] Testing EfficientNetB3 import...")
try:
    from tensorflow.keras.applications import EfficientNetB3
    print(f"[OK] EfficientNetB3 imported successfully")
except Exception as e:
    print(f"[ERROR] EfficientNetB3 import failed: {e}")
    print(f"     This is required for stage1_simple.py")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 7: Test model creation
print("\n[7] Testing model creation...")
try:
    from tensorflow.keras import layers, models
    base_model = EfficientNetB3(
        include_top=False,
        weights='imagenet',
        input_shape=(64, 64, 3),
        pooling='avg'
    )
    print(f"[OK] Model creation successful")
    print(f"     Model parameters: {base_model.count_params():,}")
except Exception as e:
    print(f"[ERROR] Model creation failed: {e}")
    print(f"     This may be due to:")
    print(f"     - Network issues (downloading ImageNet weights)")
    print(f"     - SSL certificate issues")
    print(f"     - Python 3.13 compatibility issues")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Summary
print("\n" + "="*60)
print("DIAGNOSTIC SUMMARY")
print("="*60)
print("[OK] All TensorFlow tests passed!")
print("\nIf you're still having issues with stage1_simple.py:")
print("1. The oneDNN messages are normal (not errors)")
print("2. If you see SSL errors, the script has SSL fixes built-in")
print("3. If model creation fails, check your internet connection")
print("   (needs to download ImageNet weights on first run)")
print("\n" + "="*60)
