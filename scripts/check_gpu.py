"""
GPU Detection and Setup Diagnostic Script
"""

import sys
import subprocess

print("="*60)
print("GPU DETECTION DIAGNOSTIC")
print("="*60)

# Check 1: NVIDIA Driver
print("\n[1] Checking NVIDIA Driver...")
try:
    result = subprocess.run(['nvidia-smi'], capture_output=True, text=True, timeout=5)
    if result.returncode == 0:
        print("[OK] NVIDIA driver is installed")
        # Extract GPU name
        for line in result.stdout.split('\n'):
            if 'NVIDIA' in line and 'GeForce' in line:
                print(f"     GPU found: {line.strip()}")
                break
    else:
        print("[X] nvidia-smi command failed")
except FileNotFoundError:
    print("[X] nvidia-smi not found - NVIDIA driver may not be installed")
except Exception as e:
    print(f"[!] Error checking NVIDIA driver: {e}")

# Check 2: TensorFlow GPU Detection
print("\n[2] Checking TensorFlow GPU Detection...")
try:
    import tensorflow as tf
    print(f"     TensorFlow version: {tf.__version__}")
    
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"[OK] TensorFlow detected {len(gpus)} GPU(s):")
        for i, gpu in enumerate(gpus):
            print(f"     GPU {i}: {gpu.name}")
            try:
                details = tf.config.experimental.get_device_details(gpu)
                print(f"       Details: {details}")
            except:
                pass
    else:
        print("[X] TensorFlow did not detect any GPUs")
        print("\n     Possible reasons:")
        print("     - TensorFlow CPU-only version installed")
        print("     - CUDA/cuDNN not properly configured")
        print("     - Windows + TensorFlow 2.11+ (no GPU support)")
        
        # Check if it's Windows
        if sys.platform == 'win32':
            print("\n     [!] WINDOWS DETECTED")
            print("     TensorFlow 2.11+ does NOT support NVIDIA GPUs on Windows!")
            print("     Solutions:")
            print("     1. Install tensorflow-directml-plugin (Windows GPU support)")
            print("     2. Use WSL2 with CUDA (best performance)")
            print("     3. Downgrade to TensorFlow 2.10 + Python 3.10/3.11")
            
except ImportError:
    print("[X] TensorFlow not installed")
except Exception as e:
    print(f"[!] Error: {e}")

# Check 3: CUDA Availability
print("\n[3] Checking CUDA Support...")
try:
    import tensorflow as tf
    cuda_available = tf.test.is_built_with_cuda()
    print(f"     TensorFlow built with CUDA: {cuda_available}")
    
    if not cuda_available:
        print("     [!] TensorFlow was built without CUDA support")
        print("     This means it's the CPU-only version")
        
except Exception as e:
    print(f"[!] Error checking CUDA: {e}")

# Check 4: Python Version
print("\n[4] Checking Python Version...")
python_version = sys.version_info
print(f"     Python {python_version.major}.{python_version.minor}.{python_version.micro}")
if python_version.major == 3 and python_version.minor >= 13:
    print("     [!] Python 3.13 is very new")
    print("     TensorFlow may have limited compatibility")

# Summary
print("\n" + "="*60)
print("SUMMARY")
print("="*60)
print("\nTo enable GPU support on Windows:")
print("1. Install tensorflow-directml-plugin:")
print("   pip uninstall tensorflow")
print("   pip install tensorflow-directml-plugin")
print("\n2. Or use WSL2 with CUDA for best performance")
print("\n" + "="*60)
