# Medical Image Classification Training Pipeline

A comprehensive deep learning pipeline for binary medical image classification with advanced class imbalance handling, optimized for medical applications requiring high sensitivity.

## 🎯 Overview

This project provides a production-ready training pipeline for medical image classification tasks, specifically designed to handle severe class imbalance (8.4:1 ratio) while maintaining high sensitivity and specificity. The pipeline includes:

- **Multiple model architectures**: EfficientNetB3, DenseNet121, ResNet50
- **Advanced loss functions**: Focal Loss, Weighted Cross-Entropy, Sensitivity-Specificity Loss
- **Medical-optimized metrics**: Sensitivity, Specificity, Balanced Accuracy
- **Cross-validation support**: 5-fold cross-validation with proper data splitting
- **Comprehensive evaluation**: Detailed reports with visualizations

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- TensorFlow 2.16+ (GPU support recommended)
- CUDA-capable GPU (optional but recommended)

### Installation

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd training
   ```

2. **Set up Python environment**
   ```bash
   # Create virtual environment
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   
   # Install dependencies
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. **Set up data** (see [DATA_SETUP.md](DATA_SETUP.md))
   ```bash
   # Place your dataset in local/data/dataset/
   # Ensure fold_splits.csv and master_patch_index.csv are in local/data/
   ```

4. **Run training**
   ```bash
   python3 scripts/train.py
   ```

For detailed setup instructions, see [docs/QUICK_START.md](docs/QUICK_START.md).

## 📁 Project Structure

```
training/
├── scripts/              # Main training scripts
│   ├── train.py         # Main training script (START HERE)
│   ├── models.py        # Model architectures
│   ├── data_loader.py   # Data loading utilities
│   ├── evaluation.py    # Evaluation functions
│   ├── config.py        # Configuration (edit this!)
│   ├── imbalance.py     # Class weight computation
│   ├── losses.py        # Custom loss functions
│   └── metrics.py       # Medical metrics
├── docs/                # Documentation
│   ├── QUICK_START.md   # Quick start guide
│   ├── UBUNTU_SETUP.md  # Ubuntu setup guide
│   └── ...
├── local/               # Local data and outputs (not in git)
│   ├── data/           # Dataset (see DATA_SETUP.md)
│   └── outputs/        # Training outputs
├── tools/              # Setup and utility scripts
├── requirements.txt    # Python dependencies
└── README.md          # This file
```

## ⚙️ Configuration

All training parameters are configured in `scripts/config.py`:

```python
# Model selection
MODEL_NAME = 'EfficientNetB3'  # Options: 'EfficientNetB3', 'DenseNet121', 'ResNet50'

# Loss function
LOSS_TYPE = 'focal'  # Options: 'focal', 'weighted_ce', 'sensitivity_specificity'

# Training parameters
EPOCHS = 50
BATCH_SIZE = 32
LEARNING_RATE = 1e-4

# Class imbalance handling
WEIGHT_STRATEGY = 'medical'  # Boost sensitivity for medical applications
SENSITIVITY_WEIGHT = 1.5
```

See `scripts/config.py` for all available options.

## 📊 Expected Results

For a dataset with 8.4:1 class imbalance:

- **Sensitivity**: 93-97% (target: >95%)
- **Specificity**: 75-85% (target: >75%)
- **Balanced Accuracy**: 85-90%
- **F1-Score**: 90-95%
- **AUC**: 0.93-0.98

Results are saved to `local/outputs/stage1_refactored/`:
- `all_results.csv` - Summary across all folds
- `fold*/best_model.h5` - Best model weights per fold
- `fold*/history.csv` - Training history
- `fold*/*.png` - Evaluation plots

## 🔧 Key Features

### ✅ Medical-Optimized
- Sensitivity prioritized (minimize false negatives)
- Medical-specific metrics (sensitivity, specificity)
- Proper evaluation for medical applications

### ✅ Handles Severe Imbalance
- Focal Loss for hard example mining
- Medical-optimized class weights
- Label smoothing for regularization

### ✅ Production-Ready
- Modular, clean codebase
- Comprehensive error handling
- Detailed logging and evaluation
- Cross-validation support

### ✅ GPU Support
- CUDA integration
- Automatic GPU detection
- Memory-efficient data loading

## 📚 Documentation

- **[Quick Start Guide](docs/QUICK_START.md)** - Get running in 5 minutes
- **[Data Setup Guide](DATA_SETUP.md)** - How to set up your dataset
- **[Ubuntu Setup](docs/UBUNTU_SETUP.md)** - Complete Ubuntu/Linux setup
- **[Integration Guide](docs/INTEGRATION_GUIDE.md)** - Integration details
- **[Scripts README](scripts/README.md)** - Module documentation

## 🐛 Troubleshooting

### Common Issues

**Import Errors?**
```bash
# Make sure you're in project root
cd /path/to/training
python3 scripts/train.py
```

**GPU Not Found?**
```bash
# Check GPU
python3 scripts/check_gpu.py
# See docs/UBUNTU_SETUP.md for GPU setup
```

**Out of Memory?**
```python
# Edit scripts/config.py
BATCH_SIZE = 16  # Reduce from 32
```

**Data Not Found?**
See [DATA_SETUP.md](DATA_SETUP.md) for data setup instructions.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## 📝 License

[Add your license here]

## 🙏 Acknowledgments

- TensorFlow/Keras for the deep learning framework
- EfficientNet, DenseNet, ResNet architectures
- Medical imaging community

## 📞 Support

For issues and questions:
- Check the [documentation](docs/)
- Review [troubleshooting section](#-troubleshooting)
- Open an issue on GitHub

---

**Ready to train?** Start with [docs/QUICK_START.md](docs/QUICK_START.md) or [DATA_SETUP.md](DATA_SETUP.md)!
