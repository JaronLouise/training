#!/bin/bash
# Quick setup script for WSL2 + CUDA + TensorFlow
# Run this in WSL2 Ubuntu terminal

set -euo pipefail

echo "============================================================"
echo "WSL2 + CUDA + TensorFlow GPU Setup"
echo "============================================================"

# Helpers
have_cmd() { command -v "$1" >/dev/null 2>&1; }

echo ""
echo "[PRE] Detecting OS..."
if [[ -f /etc/os-release ]]; then
  # shellcheck disable=SC1091
  source /etc/os-release
  echo "     OS: ${PRETTY_NAME:-unknown}"
else
  echo "     [!] Could not read /etc/os-release; continuing anyway."
fi

if ! have_cmd apt; then
  echo "[X] This script expects an Ubuntu/Debian-style distro with apt."
  echo "    If you're on a different distro, install Python + venv + pip manually and re-run from step 3."
  exit 1
fi

# Step 1: Update system
echo ""
echo "[1/6] Updating system packages..."
sudo apt update
sudo apt upgrade -y

# Step 2: Install Python + venv + pip
echo ""
echo "[2/6] Installing Python + venv + pip..."

# Try to use Python 3.11 when available; otherwise fall back to system python3.
PY_BIN=""
if apt-cache show python3.11 >/dev/null 2>&1; then
  echo "     Found python3.11 in apt repos; installing..."
  sudo apt install -y python3.11 python3.11-venv python3-pip
  PY_BIN="python3.11"
else
  echo "     python3.11 not available in current apt repos."
  echo "     Installing system python3 + venv + pip instead..."
  sudo apt install -y python3 python3-venv python3-pip
  PY_BIN="python3"
fi

if ! have_cmd "$PY_BIN"; then
  echo "[X] Python binary '$PY_BIN' not found after install."
  exit 1
fi

# Some images can end up without a 'pip' shim in PATH; ensure pip is usable via python -m pip.
if ! have_cmd pip; then
  echo "     pip command not found in PATH; will use '$PY_BIN -m pip' instead."
fi

# Step 3: Create virtual environment
echo ""
echo "[3/6] Creating virtual environment..."
cd ~
mkdir -p tensorflow-gpu
cd tensorflow-gpu
"$PY_BIN" -m venv venv
source venv/bin/activate

# Step 4: Install TensorFlow with CUDA
echo ""
echo "[4/6] Installing TensorFlow with GPU support..."
python -m pip install --upgrade pip
python -m pip install "tensorflow[and-cuda]"

# Step 5: Install other requirements
echo ""
echo "[5/6] Installing additional packages..."
python -m pip install numpy pandas scikit-learn matplotlib seaborn opencv-python

# Step 6: Verify installation
echo ""
echo "[6/6] Verifying GPU detection..."
python3 -c "import tensorflow as tf; print('TensorFlow version:', tf.__version__); gpus = tf.config.list_physical_devices('GPU'); print('GPUs detected:', len(gpus)); [print(f'  GPU {i}: {gpu.name}') for i, gpu in enumerate(gpus)]"

echo ""
echo "============================================================"
echo "Setup complete!"
echo "============================================================"
echo ""
echo "To activate the environment in the future:"
echo "  source ~/tensorflow-gpu/venv/bin/activate"
echo ""
echo "To verify GPU:"
echo "  python3 -c \"import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))\""
echo ""
