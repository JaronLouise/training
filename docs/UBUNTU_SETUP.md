# Ubuntu Setup and Run Guide

Complete guide for setting up and running the refactored training pipeline on Ubuntu.

## 📋 Prerequisites

- Ubuntu 20.04 or later
- Python 3.8-3.11 (Python 3.12+ may have compatibility issues)
- NVIDIA GPU with CUDA support (recommended)
- At least 16GB RAM
- 50GB+ free disk space

---

## 🚀 Quick Start

### 1. Clone/Download Repository

```bash
# If using git
git clone <your-repo-url>
cd training

# Or if you have the files already
cd /path/to/training
```

### 2. Install System Dependencies

```bash
# Update package list
sudo apt update

# Install Python and pip
sudo apt install -y python3 python3-pip python3-venv

# Install system libraries for image processing
sudo apt install -y libgl1-mesa-glx libglib2.0-0

# Install CUDA toolkit (if using GPU)
# For CUDA 11.8 (recommended for TensorFlow 2.10-2.13)
wget https://developer.download.nvidia.com/compute/cuda/11.8.0/local_installers/cuda_11.8.0_520.61.05_linux.run
sudo sh cuda_11.8.0_520.61.05_linux.run

# Add CUDA to PATH (add to ~/.bashrc)
echo 'export PATH=/usr/local/cuda-11.8/bin:$PATH' >> ~/.bashrc
echo 'export LD_LIBRARY_PATH=/usr/local/cuda-11.8/lib64:$LD_LIBRARY_PATH' >> ~/.bashrc
source ~/.bashrc
```

### 3. Create Virtual Environment

```bash
# Create virtual environment
python3 -m venv venv

# Activate virtual environment
source venv/bin/activate

# Upgrade pip
pip install --upgrade pip
```

### 4. Install Python Dependencies

```bash
# Option 1: Install latest TensorFlow (Recommended for Ubuntu)
# TensorFlow 2.10.0 is no longer available in pip, use 2.16+ instead
pip install tensorflow[and-cuda]>=2.16.0

# Or install CPU-only version
# pip install tensorflow>=2.16.0

# Option 2: If you specifically need TensorFlow 2.10.0 (not recommended)
# You can try installing from a specific index (may not work):
# pip install --index-url https://pypi.org/simple tensorflow==2.10.0

# Option 3: Use conda (if you have conda installed)
# conda install -c conda-forge tensorflow=2.10.0

# Install other dependencies
pip install numpy pandas scikit-learn matplotlib seaborn opencv-python

# Or install from requirements.txt (updated to use >=2.10.0)
pip install -r requirements.txt
```

### 5. Verify Installation

```bash
# Test TensorFlow
python3 -c "import tensorflow as tf; print('TensorFlow version:', tf.__version__); print('GPU available:', tf.config.list_physical_devices('GPU'))"

# Test GPU (if using)
python3 scripts/check_gpu.py
```

---

## 📁 Project Structure

After setup, your project should look like:

```
training/
├── scripts/
│   ├── train.py              # Main training script
│   ├── models.py             # Model definitions
│   ├── data_loader.py        # Data loading utilities
│   ├── evaluation.py         # Evaluation functions
│   ├── config.py             # Configuration
│   ├── imbalance.py          # Class weight computation
│   ├── losses.py             # Custom loss functions
│   ├── metrics.py            # Custom metrics
│   └── _paths.py             # Path utilities
├── local/
│   ├── data/
│   │   ├── master_patch_index.csv
│   │   ├── fold_splits.csv
│   │   └── dataset/
│   └── outputs/              # Training outputs
├── docs/
│   ├── INTEGRATION_GUIDE.md
│   └── UBUNTU_SETUP.md
└── venv/                     # Virtual environment
```

---

## 🏃 Running Training

### Basic Usage

```bash
# Activate virtual environment
source venv/bin/activate

# Navigate to project root
cd /path/to/training

# Run training (all 5 folds)
python3 scripts/train.py
```

### Configuration

Edit `scripts/config.py` to modify:

- **Model**: Change `MODEL_NAME` ('EfficientNetB3', 'DenseNet121', 'ResNet50')
- **Loss**: Change `LOSS_TYPE` ('focal', 'weighted_ce')
- **Epochs**: Change `EPOCHS`
- **Batch size**: Change `BATCH_SIZE`
- **Learning rate**: Change `LEARNING_RATE`

### Training Single Fold (for testing)

To test with a single fold, modify `train.py` temporarily:

```python
# In train_one_fold function, add early return:
if fold_num > 1:
    return {}
```

Or create a test script:

```python
# test_single_fold.py
from scripts.train import train_one_fold
from scripts.config import *
import pandas as pd

master_index = pd.read_csv(MASTER_INDEX_PATH)
fold_splits = pd.read_csv(FOLD_SPLITS_PATH)

results = train_one_fold(1, master_index, fold_splits, OUTPUT_BASE_DIR)
print(results)
```

---

## 📊 Monitoring Training

### During Training

Training progress is displayed in the terminal:

```
Epoch 1/50
103/103 ━━━━━━━━━━━━━━━━━━━━ 45s 
loss: 0.3421 - accuracy: 0.8934 - sensitivity: 0.9541 - specificity: 0.7867
val_loss: 0.2156 - val_accuracy: 0.9176 - val_sensitivity: 0.9541 - val_specificity: 0.7867
```

### Output Files

After training, check:

```
local/outputs/stage1_refactored/
├── all_results.csv                    # Summary of all folds
├── fold1/
│   ├── best_model.h5                 # Best model weights
│   ├── history.csv                   # Training history
│   ├── fold1_confusion_matrix.png    # Confusion matrix plot
│   └── fold1_roc_curve.png           # ROC curve plot
├── fold2/
│   └── ...
└── fold5/
    └── ...
```

### View Results

```bash
# View summary CSV
cat local/outputs/stage1_refactored/all_results.csv

# Or use pandas in Python
python3 -c "import pandas as pd; df = pd.read_csv('local/outputs/stage1_refactored/all_results.csv'); print(df.describe())"
```

---

## 🔧 Troubleshooting

### Problem: ImportError: No module named 'scripts'

**Solution**: Run from project root directory:

```bash
cd /path/to/training
python3 scripts/train.py
```

Or add to Python path:

```bash
export PYTHONPATH=/path/to/training:$PYTHONPATH
python3 scripts/train.py
```

### Problem: CUDA out of memory

**Solution**: Reduce batch size in `config.py`:

```python
BATCH_SIZE = 16  # Reduce from 32
```

Or limit GPU memory:

```python
# In train.py, modify setup_gpu():
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    tf.config.set_logical_device_configuration(
        gpus[0],
        [tf.config.LogicalDeviceConfiguration(memory_limit=4096)]  # 4GB limit
    )
```

### Problem: tf.function retracing warnings

**Solution**: Already fixed in the refactored code! The focal loss uses `tf.constant` for alpha values to prevent retracing.

### Problem: Specificity collapsing to 0

**Solution**: Adjust weights in `config.py`:

```python
SENSITIVITY_WEIGHT = 1.2  # Reduce from 1.5
MAX_WEIGHT = 3.0          # Reduce from 5.0
```

### Problem: Training is slow

**Solution**: 
- Use GPU (check with `nvidia-smi`)
- Increase batch size if memory allows
- Use mixed precision training (add to `train.py`):

```python
# After model creation
tf.keras.mixed_precision.set_global_policy('mixed_float16')
```

### Problem: Permission denied

**Solution**: Fix file permissions:

```bash
chmod +x scripts/train.py
chmod -R 755 local/outputs/
```

---

## 🎯 Expected Results

For your Stage 1 dataset (8.4:1 imbalance):

**Target Metrics**:
- Sensitivity: 93-97% (average ~95%)
- Specificity: 75-85% (average ~80%)
- Balanced Accuracy: 85-90%
- F1-Score: 90-95%
- AUC: 0.93-0.98

**Training Time** (per fold, GPU):
- EfficientNetB3: ~30-45 minutes
- DenseNet121: ~25-40 minutes
- ResNet50: ~20-35 minutes

**Training Time** (per fold, CPU):
- 3-5x slower than GPU

---

## 📝 Running on Remote Server

### Using SSH

```bash
# Connect to server
ssh user@server-ip

# Use screen or tmux for long-running jobs
screen -S training
# or
tmux new -s training

# Run training
source venv/bin/activate
cd /path/to/training
python3 scripts/train.py

# Detach: Ctrl+A, D (screen) or Ctrl+B, D (tmux)
# Reattach: screen -r training or tmux attach -t training
```

### Using nohup

```bash
nohup python3 scripts/train.py > training.log 2>&1 &
tail -f training.log  # Monitor progress
```

---

## 🔄 Resuming Training

The training script automatically saves results incrementally. If interrupted:

1. Check `local/outputs/stage1_refactored/all_results.csv` for completed folds
2. Modify `train.py` to skip completed folds:

```python
# In main(), before train_one_fold():
completed_folds = []
if (OUTPUT_BASE_DIR / "all_results.csv").exists():
    existing = pd.read_csv(OUTPUT_BASE_DIR / "all_results.csv")
    completed_folds = existing['fold'].tolist()

for fold_num in range(1, N_FOLDS + 1):
    if fold_num in completed_folds:
        print(f"Skipping fold {fold_num} (already completed)")
        continue
    # ... rest of training code
```

---

## 📚 Additional Resources

- **Integration Guide**: See `docs/INTEGRATION_GUIDE.md` for detailed module explanations
- **Best Practices**: See `scripts/BEST_PRACTICES.py` for advanced techniques
- **GPU Setup**: See `docs/gpu/` for detailed GPU configuration

---

## ✅ Validation Checklist

After setup, verify:

- [ ] Python 3.8-3.11 installed
- [ ] Virtual environment created and activated
- [ ] TensorFlow installed and working
- [ ] GPU detected (if using GPU)
- [ ] Data files exist (`master_patch_index.csv`, `fold_splits.csv`)
- [ ] Dataset files accessible
- [ ] Can import all modules (`python3 -c "from scripts import train"`)
- [ ] Training starts without errors

---

## 🆘 Getting Help

If you encounter issues:

1. Check error messages carefully
2. Verify all dependencies are installed
3. Check file paths are correct
4. Ensure sufficient disk space
5. Review logs in `local/outputs/`

For specific errors, check:
- TensorFlow issues: `docs/gpu/TENSORFLOW_FIX.md`
- GPU setup: `docs/gpu/WSL2_START_HERE.md`
- Integration: `docs/INTEGRATION_GUIDE.md`

---

**Ready to train? Run:**

```bash
source venv/bin/activate
python3 scripts/train.py
```

Good luck! 🚀
