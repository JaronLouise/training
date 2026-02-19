# Refactored Training Pipeline

Clean, modular training pipeline for Stage 1 binary classification with proper class imbalance handling.

## 📁 Project Structure

```
scripts/
├── train.py              # Main training script (START HERE)
├── models.py             # Model architecture definitions
├── data_loader.py        # Data loading and preprocessing
├── evaluation.py         # Evaluation utilities
├── config.py             # Centralized configuration
├── imbalance.py          # Class weight computation
├── losses.py             # Custom loss functions (Focal Loss, etc.)
├── metrics.py            # Medical-specific metrics
└── _paths.py             # Path utilities
```

## 🚀 Quick Start

### 1. Configure Training

Edit `config.py` to set:
- Model name (`MODEL_NAME`)
- Loss type (`LOSS_TYPE`)
- Epochs, batch size, learning rate
- Class weight strategy

### 2. Run Training

```bash
# From project root
python3 scripts/train.py
```

### 3. View Results

Results are saved to `local/outputs/stage1_refactored/`:
- `all_results.csv` - Summary across all folds
- `fold*/best_model.h5` - Best model weights per fold
- `fold*/history.csv` - Training history per fold
- `fold*/*.png` - Evaluation plots

## 🔧 Key Features

### ✅ Fixed Issues

1. **No tf.function retracing** - Loss functions use `tf.constant` for weights
2. **Stable specificity** - Proper weight constraints prevent collapse
3. **Clean session management** - Proper cleanup between folds
4. **Medical metrics** - Sensitivity, specificity, balanced accuracy
5. **Modular design** - Easy to modify and extend

### 📊 Class Imbalance Handling

- **Medical weights**: Boost positive class for sensitivity
- **Focal loss**: Focus on hard examples
- **Label smoothing**: Prevent overconfidence
- **Proper evaluation**: Medical-specific metrics

### 🎯 Configuration Options

**Models**: EfficientNetB3, DenseNet121, ResNet50

**Loss Functions**:
- `focal` - Focal Loss (recommended for 8.4:1 imbalance)
- `weighted_ce` - Weighted Cross-Entropy
- `sensitivity_specificity` - Direct optimization

**Weight Strategies**:
- `medical` - Boost sensitivity (recommended)
- `balanced` - Standard sklearn balanced
- `sklearn` - Inverse frequency

## 📝 Usage Examples

### Train Single Model

```python
# Default: EfficientNetB3 with Focal Loss
python3 scripts/train.py
```

### Change Model

Edit `config.py`:
```python
MODEL_NAME = 'DenseNet121'  # or 'ResNet50'
```

### Change Loss Function

Edit `config.py`:
```python
LOSS_TYPE = 'weighted_ce'  # or 'focal', 'sensitivity_specificity'
```

### Adjust Class Weights

Edit `config.py`:
```python
SENSITIVITY_WEIGHT = 1.2  # Lower = less boost to positive class
MAX_WEIGHT = 3.0          # Lower = prevent extreme weights
```

## 🔍 Module Details

### `train.py`
Main training script. Handles:
- Cross-validation loop
- Model training per fold
- Evaluation and reporting
- Result aggregation

### `models.py`
Model builders:
- `build_efficientnet_b3()`
- `build_densenet121()`
- `build_resnet50()`
- `get_model(name)` - Factory function

### `data_loader.py`
Data utilities:
- `preprocess_npy()` - Load and preprocess .npy files
- `NumpyDataGenerator` - Custom data generator
- `load_fold_data()` - Load train/val splits

### `evaluation.py`
Evaluation functions:
- `evaluate_model()` - Compute all metrics
- `generate_evaluation_report()` - Full report with plots
- `plot_confusion_matrix()` - Visualize confusion matrix
- `plot_roc_curve()` - ROC curve visualization

### `config.py`
Centralized configuration:
- All hyperparameters
- Paths and directories
- Training settings
- Callback configuration

### `imbalance.py`
Class weight computation:
- `compute_medical_weights()` - Medical-optimized weights
- `compute_balanced_weights()` - Standard balanced weights
- `analyze_class_distribution()` - Distribution analysis

### `losses.py`
Custom loss functions:
- `FocalLoss` - Focal loss with alpha and gamma
- `WeightedCategoricalCrossentropy` - Weighted CE
- `SensitivitySpecificityLoss` - Direct optimization

### `metrics.py`
Medical metrics:
- `Sensitivity` - True positive rate
- `Specificity` - True negative rate
- `BalancedAccuracy` - Average of sens/spec
- `F1Score` - F1 score
- `get_medical_metrics()` - Get all metrics

## 🐛 Troubleshooting

### Import Errors

```bash
# Run from project root
cd /path/to/training
python3 scripts/train.py
```

### GPU Issues

```bash
# Check GPU
python3 scripts/check_gpu.py

# Or in Python
import tensorflow as tf
print(tf.config.list_physical_devices('GPU'))
```

### Memory Errors

Reduce batch size in `config.py`:
```python
BATCH_SIZE = 16  # Reduce from 32
```

### Specificity Collapse

Reduce weights in `config.py`:
```python
SENSITIVITY_WEIGHT = 1.2  # Lower value
MAX_WEIGHT = 3.0          # Lower ceiling
```

## 📚 Further Reading

- **Integration Guide**: `docs/INTEGRATION_GUIDE.md`
- **Ubuntu Setup**: `docs/UBUNTU_SETUP.md`
- **Best Practices**: `scripts/BEST_PRACTICES.py`

## ✅ Expected Results

For Stage 1 (8.4:1 imbalance):

- **Sensitivity**: 93-97% (target: >95%)
- **Specificity**: 75-85% (target: >75%)
- **Balanced Accuracy**: 85-90%
- **F1-Score**: 90-95%
- **AUC**: 0.93-0.98

## 🎓 Best Practices

1. **Start with defaults** - Default config is optimized for your dataset
2. **Monitor both metrics** - Watch sensitivity AND specificity
3. **Use focal loss** - Best for severe imbalance (8.4:1)
4. **Save frequently** - Results saved incrementally
5. **Check logs** - Review training history CSV files

## 📞 Quick Reference

**Run training:**
```bash
python3 scripts/train.py
```

**Change model:**
Edit `config.py` → `MODEL_NAME`

**Change loss:**
Edit `config.py` → `LOSS_TYPE`

**View results:**
```bash
cat local/outputs/stage1_refactored/all_results.csv
```

**Check GPU:**
```bash
python3 scripts/check_gpu.py
```

---

**Ready to train?** See `docs/UBUNTU_SETUP.md` for complete setup instructions!
