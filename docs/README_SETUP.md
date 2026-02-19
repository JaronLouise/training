# Setup Guide for stage1_simple.py

## Quick Start

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Verify Setup**
   ```bash
   python setup.py
   ```
   This will check that all packages are installed and data files are in place.

3. **Run Training**
   ```bash
   python stage1_simple.py
   ```

## Required Files

The script expects these files to exist:
- `fold_splits.csv` - Contains fold and split information
- `master_patch_index.csv` - Contains patch metadata with paths to .npy files
- Data directory: `C:/Users/Jaron/Downloads/dataset/dataset` - Contains .npy patch files

## Dependencies

All dependencies are listed in `requirements.txt`:
- numpy
- pandas
- tensorflow
- scikit-learn
- matplotlib
- seaborn
- opencv-python

## Output

The script will create:
- `best_model_fold1.h5` - Best model weights
- `training_history_fold1.csv` - Training metrics per epoch
- `results_fold1.csv` - Final evaluation results
- `confusion_matrix_fold1.png` - Confusion matrix visualization
- `training_history_fold1.png` - Training curves

## Notes

- The script uses Fold 1 for initial testing
- Training uses EfficientNetB3 with ImageNet pretrained weights
- Model monitors validation recall (sensitivity) as the primary metric
- Early stopping with patience of 10 epochs
- Class weights are automatically balanced
