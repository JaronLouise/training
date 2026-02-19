# Data Setup Guide

This guide explains how to set up your dataset for the training pipeline.

## 📋 Overview

The training pipeline requires:
1. **Dataset files** (images/numpy arrays) - **NOT included in repository**
2. **Metadata CSV files** - Included in repository
   - `fold_splits.csv` - Cross-validation fold assignments
   - `master_patch_index.csv` - Dataset index with file paths

## 🚫 Why Data is Not in Repository

The dataset (~232 MB, 8,597 files) is **NOT included** in this repository because:

1. **GitHub file size limits**: GitHub recommends repositories stay under 1GB
2. **Performance**: Large binary files slow down git operations
3. **Storage**: Data should be stored separately (cloud storage, external drives)
4. **Privacy**: Medical data may contain sensitive information
5. **Flexibility**: Different users may have different datasets

## 📁 Required Directory Structure

After setting up your data, your directory structure should look like:

```
training/
├── local/
│   └── data/
│       ├── dataset/
│       │   └── dataset/
│       │       ├── Sample1_CF/
│       │       │   ├── npy/
│       │       │   │   └── *.npy files
│       │       │   └── png/
│       │       │       └── *.png files
│       │       ├── Sample1_NF/
│       │       ├── Sample1_PF/
│       │       └── ... (other samples)
│       ├── fold_splits.csv          ← Included in repo
│       └── master_patch_index.csv   ← Included in repo
```

## 🔧 Setting Up Your Data

### Option 1: Using Existing Data Structure

If you already have the data in the expected structure:

1. **Place dataset files**
   ```bash
   # Copy your dataset to:
   local/data/dataset/dataset/
   ```

2. **Verify CSV files**
   ```bash
   # Ensure these files exist:
   local/data/fold_splits.csv
   local/data/master_patch_index.csv
   ```

3. **Update paths in master_patch_index.csv** (if needed)
   
   The CSV file contains absolute paths. If your paths differ, you may need to update them:
   ```python
   import pandas as pd
   
   # Load the index
   df = pd.read_csv('local/data/master_patch_index.csv')
   
   # Update paths if needed
   # Example: Replace old base path with new base path
   df['path'] = df['path'].str.replace(
       'C:/Users/Jaron/Downloads/dataset/dataset',
       '/path/to/your/dataset'
   )
   
   # Save updated index
   df.to_csv('local/data/master_patch_index.csv', index=False)
   ```

### Option 2: Creating New Data Structure

If you're starting fresh:

1. **Organize your data**
   - Group samples by class/condition
   - Place images in `local/data/dataset/dataset/SampleX_Class/`
   - Use consistent naming: `SampleX_Class/image_file.ext`

2. **Create master_patch_index.csv**
   ```python
   import pandas as pd
   from pathlib import Path
   
   # Example structure
   data = {
       'sample_id': ['Sample1_CF', 'Sample1_CF', ...],
       'class': ['CF', 'CF', ...],
       'path': ['/path/to/file1.npy', '/path/to/file2.npy', ...],
       'label_3class': [2, 2, ...],
       'label_stage1': [1, 1, ...],
       'label_stage2': [1, 1, ...]
   }
   
   df = pd.DataFrame(data)
   df.to_csv('local/data/master_patch_index.csv', index=False)
   ```

3. **Create fold_splits.csv**
   ```python
   from sklearn.model_selection import StratifiedKFold
   import pandas as pd
   
   # Load your data index
   df = pd.read_csv('local/data/master_patch_index.csv')
   
   # Create stratified folds (sample-level, not patch-level)
   # This ensures samples are not split across folds
   skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
   
   # Create fold assignments
   folds = []
   for fold, (train_idx, val_idx) in enumerate(skf.split(df['sample_id'], df['label_stage1']), 1):
       for idx in train_idx:
           folds.append({'fold': fold, 'sample_id': df.iloc[idx]['sample_id'], 'split': 'train'})
       for idx in val_idx:
           folds.append({'fold': fold, 'sample_id': df.iloc[idx]['sample_id'], 'split': 'val'})
   
   fold_df = pd.DataFrame(folds)
   fold_df.to_csv('local/data/fold_splits.csv', index=False)
   ```

## ✅ Verification

Verify your setup:

```bash
# Run data verification script
python3 scripts/verify_data.py
```

Or manually check:

```python
import pandas as pd
from pathlib import Path

# Check CSV files exist
assert Path('local/data/fold_splits.csv').exists()
assert Path('local/data/master_patch_index.csv').exists()

# Check CSV structure
fold_splits = pd.read_csv('local/data/fold_splits.csv')
master_index = pd.read_csv('local/data/master_patch_index.csv')

print(f"Fold splits: {len(fold_splits)} rows")
print(f"Master index: {len(master_index)} rows")
print(f"Folds: {fold_splits['fold'].unique()}")

# Check sample files exist (first few)
for path in master_index['path'].head(5):
    if Path(path).exists():
        print(f"✓ {path}")
    else:
        print(f"✗ {path} - NOT FOUND")
```

## 📦 Alternative: Using Git LFS (Not Recommended)

If you **must** include data in the repository (not recommended):

1. **Install Git LFS**
   ```bash
   git lfs install
   ```

2. **Track large files**
   ```bash
   git lfs track "*.npy"
   git lfs track "*.png"
   git lfs track "local/data/dataset/**"
   ```

3. **Add to .gitattributes**
   ```
   *.npy filter=lfs diff=lfs merge=lfs -text
   *.png filter=lfs diff=lfs merge=lfs -text
   ```

**⚠️ Warning**: Git LFS has storage limits on free GitHub accounts (1GB). For 232MB of data, this may work, but consider alternatives.

## 🌐 Recommended: External Storage

For production use, store data separately:

### Option A: Cloud Storage
- **Google Drive**: Share link, download script
- **AWS S3**: Use boto3 to download
- **Azure Blob Storage**: Use azure-storage-blob
- **Dropbox**: Share link, download script

### Option B: Data Repository
- **Zenodo**: Research data repository
- **Kaggle Datasets**: Public datasets
- **Figshare**: Research data sharing

### Option C: Instructions Only
- Provide download instructions in README
- Users download data themselves
- Include checksums for verification

## 📝 Example: Download Script

If data is stored externally, provide a download script:

```python
# download_data.py
import requests
import zipfile
from pathlib import Path

def download_dataset(url, output_dir='local/data'):
    """Download dataset from external source."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print(f"Downloading dataset from {url}...")
    response = requests.get(url, stream=True)
    
    zip_path = output_path / 'dataset.zip'
    with open(zip_path, 'wb') as f:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
    
    print("Extracting dataset...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(output_path)
    
    zip_path.unlink()  # Remove zip file
    print("Dataset ready!")

if __name__ == '__main__':
    # Replace with your data URL
    download_dataset('https://example.com/dataset.zip')
```

## 🔒 Privacy Considerations

If your data contains sensitive medical information:

1. **Do NOT commit data to public repositories**
2. **Use private repositories** for development
3. **Anonymize data** before sharing
4. **Follow HIPAA/GDPR** regulations
5. **Use secure storage** for sensitive data

## ✅ Checklist

Before running training, ensure:

- [ ] Dataset files are in `local/data/dataset/dataset/`
- [ ] `fold_splits.csv` exists and is valid
- [ ] `master_patch_index.csv` exists and paths are correct
- [ ] File paths in CSV match actual file locations
- [ ] Data verification script passes
- [ ] Sufficient disk space (dataset + outputs)

## 🆘 Troubleshooting

**"File not found" errors?**
- Check paths in `master_patch_index.csv`
- Verify files exist at specified paths
- Update paths if dataset moved

**"No data found" errors?**
- Verify directory structure matches expected format
- Check CSV files are in `local/data/`
- Run `python3 scripts/verify_data.py`

**Path issues on different OS?**
- CSV contains absolute paths
- Update paths for your OS (Windows vs Linux)
- Consider using relative paths in future versions

---

**Next Steps**: Once data is set up, proceed to [docs/QUICK_START.md](docs/QUICK_START.md) to start training!
