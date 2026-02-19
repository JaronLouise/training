# Quick Start Guide

Get up and running in 5 minutes!

## 🚀 Ubuntu Setup (5 Steps)

```bash
# 1. Install Python and dependencies
sudo apt update
sudo apt install -y python3 python3-pip python3-venv

# 2. Create virtual environment
python3 -m venv venv
source venv/bin/activate

# 3. Install TensorFlow and dependencies
pip install --upgrade pip
# Note: TensorFlow 2.10.0 is no longer available, use 2.16+ instead
pip install "tensorflow[and-cuda]>=2.16.0" numpy pandas scikit-learn matplotlib seaborn opencv-python

# 4. Verify installation
python3 -c "import tensorflow as tf; print('TF:', tf.__version__); print('GPU:', len(tf.config.list_physical_devices('GPU')))"

# 5. Run training
python3 scripts/train.py
```

## ⚙️ Configuration (Optional)

Edit `scripts/config.py` to customize:

```python
# Change model
MODEL_NAME = 'DenseNet121'  # or 'ResNet50'

# Change loss
LOSS_TYPE = 'focal'  # or 'weighted_ce'

# Adjust epochs
EPOCHS = 50

# Adjust batch size (if memory issues)
BATCH_SIZE = 16  # Reduce from 32
```

## 📊 View Results

```bash
# Summary across all folds
cat local/outputs/stage1_refactored/all_results.csv

# Training history for fold 1
cat local/outputs/stage1_refactored/fold1/history.csv
```

## 🎯 Expected Output

```
FOLD 1/5
======================================================================
Train: 3441 patches | Val: 856 patches

--- Analyzing Class Distribution ---
No Ferning: 367 samples (10.66%)
Ferning: 3074 samples (89.34%)
Imbalance ratio: 8.37:1

--- Computing Class Weights ---
Class weights: {0: 4.18, 1: 0.5}

--- Building EfficientNetB3 ---
Model parameters: 12,233,282

Epoch 1/50
103/103 ━━━━━━━━━━━━━━━━━━━━ 45s 
loss: 0.3421 - accuracy: 0.8934 - sensitivity: 0.9541 - specificity: 0.7867
val_loss: 0.2156 - val_accuracy: 0.9176 - val_sensitivity: 0.9541 - val_specificity: 0.7867

...

CROSS-VALIDATION SUMMARY
======================================================================
Average Metrics Across 5 Folds:
  Sensitivity:  0.9541 ± 0.0123
  Specificity:  0.7867 ± 0.0234
  Balanced Acc: 0.8704 ± 0.0156
  F1-Score:     0.9476 ± 0.0089
  AUC:          0.9687 ± 0.0056
```

## 🐛 Common Issues

**Import Error?**
```bash
# Make sure you're in project root
cd /path/to/training
python3 scripts/train.py
```

**GPU Not Found?**
```bash
# Check GPU
nvidia-smi

# Install CUDA if needed (see docs/UBUNTU_SETUP.md)
```

**Out of Memory?**
```python
# Edit scripts/config.py
BATCH_SIZE = 16  # Reduce from 32
```

**Specificity Collapsing?**
```python
# Edit scripts/config.py
SENSITIVITY_WEIGHT = 1.2  # Reduce from 1.5
MAX_WEIGHT = 3.0          # Reduce from 5.0
```

## 📚 More Information

- **Full Setup**: `docs/UBUNTU_SETUP.md`
- **Integration Guide**: `docs/INTEGRATION_GUIDE.md`
- **Module Details**: `scripts/README.md`

---

**Ready?** Run `python3 scripts/train.py` and let it train! 🚀
