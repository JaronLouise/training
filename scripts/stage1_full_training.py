"""
Stage 1 Full Training Pipeline
Trains all 4 architectures on all 5 folds
Based on your working stage1_simple.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.applications import EfficientNetB3, DenseNet121, ResNet50
from tensorflow.keras import layers, models
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
import ssl
from datetime import datetime
import json

from _paths import (
    REPO_ROOT,
    DEFAULT_FOLD_SPLITS_PATH,
    DEFAULT_MASTER_INDEX_PATH,
    DEFAULT_OUTPUT_DIR,
)

# Fix Windows console encoding
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except:
        pass

# SSL fix
try:
    ssl._create_default_https_context = ssl._create_unverified_context
except:
    pass

# ============================================
# CONFIGURATION
# ============================================
# Use the same repo-relative defaults as the simplified stage1 script
FOLD_SPLITS_PATH = DEFAULT_FOLD_SPLITS_PATH
MASTER_INDEX_PATH = DEFAULT_MASTER_INDEX_PATH
OUTPUT_BASE = DEFAULT_OUTPUT_DIR / "stage1_full"

# Training config
EPOCHS = 50
BATCH_SIZE = 32
LEARNING_RATE = 1e-4

# Models to train
MODELS_TO_TRAIN = {
    'EfficientNetB3': True,
    'DenseNet121': True,
    'ResNet50': True,
    'SwinTransformer': True  # Simplified version
}

print("="*70)
print("STAGE 1 FULL TRAINING - ALL MODELS × ALL FOLDS")
print("="*70)
print(f"Master index: {MASTER_INDEX_PATH}")
print(f"Fold splits:  {FOLD_SPLITS_PATH}")
print(f"Output base:  {OUTPUT_BASE}")
print(f"Epochs:       {EPOCHS}")
print(f"Models:       {[k for k, v in MODELS_TO_TRAIN.items() if v]}")
print("="*70)

# Set seeds
np.random.seed(42)
tf.random.set_seed(42)

# Configure GPU
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    print(f"✓ GPU: {tf.test.gpu_device_name()}")
else:
    print("⚠ Using CPU (training will be slower)")

# ============================================
# PREPROCESSING FUNCTION
# ============================================
def preprocess_npy(npy_path):
    """Load and preprocess .npy file"""
    img_array = np.load(npy_path)
    
    # Check if already preprocessed
    is_preprocessed = (img_array.min() < 0) or (img_array.max() > 255)
    
    if is_preprocessed:
        img_array = img_array.astype(np.float32)
        if img_array.ndim == 2:
            img_array = np.stack([img_array] * 3, axis=-1)
        elif img_array.shape[-1] == 1:
            img_array = np.repeat(img_array, 3, axis=-1)
        return img_array
    
    # Full preprocessing
    if img_array.ndim == 2:
        img_array = np.stack([img_array] * 3, axis=-1)
    
    if img_array.shape[:2] != (64, 64):
        img_array = cv2.resize(img_array, (64, 64))
    
    if img_array.ndim == 2:
        img_array = np.stack([img_array] * 3, axis=-1)
    elif img_array.shape[-1] == 1:
        img_array = np.repeat(img_array, 3, axis=-1)
    
    if img_array.max() > 1.0:
        img_array = img_array / 255.0
    
    img_array = img_array.astype(np.float32)
    
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img_array = (img_array - mean) / std
    
    return img_array

# ============================================
# DATA GENERATOR
# ============================================
class NumpyDataGenerator(keras.utils.Sequence):
    """Custom data generator for .npy files with augmentation"""
    
    def __init__(self, dataframe, batch_size=32, shuffle=True, augment=False):
        self.df = dataframe.reset_index(drop=True)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.augment = augment
        self.n = len(self.df)
        self.on_epoch_end()
    
    def __len__(self):
        return int(np.ceil(self.n / self.batch_size))
    
    def __getitem__(self, index):
        start_idx = index * self.batch_size
        end_idx = min((index + 1) * self.batch_size, self.n)
        batch_indices = self.indices[start_idx:end_idx]
        
        batch_df = self.df.iloc[batch_indices]
        X = np.array([preprocess_npy(path) for path in batch_df['path']])
        
        if self.augment:
            X = self.augment_batch(X)
        
        y = keras.utils.to_categorical(batch_df['label_stage1'].values, num_classes=2)
        return X, y
    
    def augment_batch(self, images):
        """Apply augmentation"""
        augmented = []
        for img in images:
            if img.shape[-1] != 3:
                if img.ndim == 2:
                    img = np.stack([img] * 3, axis=-1)
                elif img.shape[-1] == 1:
                    img = np.repeat(img, 3, axis=-1)
            
            k = np.random.randint(0, 4)
            img = np.rot90(img, k)
            
            if np.random.random() > 0.5:
                img = np.fliplr(img)
            if np.random.random() > 0.5:
                img = np.flipud(img)
            
            if np.random.random() > 0.5:
                brightness_factor = np.random.uniform(0.85, 1.15)
                img = img * brightness_factor
                img = np.clip(img, -3, 3)
            
            if np.random.random() > 0.5:
                zoom_factor = np.random.uniform(0.9, 1.1)
                h, w = img.shape[:2]
                new_h, new_w = int(h * zoom_factor), int(w * zoom_factor)
                img_temp = cv2.resize(img, (new_w, new_h))
                
                if zoom_factor > 1.0:
                    start_h = (new_h - h) // 2
                    start_w = (new_w - w) // 2
                    img = img_temp[start_h:start_h+h, start_w:start_w+w]
                else:
                    pad_h = (h - new_h) // 2
                    pad_w = (w - new_w) // 2
                    img = np.pad(img_temp, 
                               ((pad_h, h-new_h-pad_h), (pad_w, w-new_w-pad_w), (0, 0)),
                               mode='reflect')
            
            if img.shape != (64, 64, 3):
                if img.ndim == 2:
                    img = np.stack([img] * 3, axis=-1)
                elif img.shape[-1] != 3:
                    img = cv2.resize(img, (64, 64))
                    if img.ndim == 2:
                        img = np.stack([img] * 3, axis=-1)
            
            augmented.append(img)
        
        return np.array(augmented)
    
    def on_epoch_end(self):
        self.indices = np.arange(self.n)
        if self.shuffle:
            np.random.shuffle(self.indices)
    
    def reset(self):
        self.on_epoch_end()

# ============================================
# MODEL BUILDERS
# ============================================
def build_efficientnet_b3():
    """Build EfficientNetB3"""
    try:
        base = EfficientNetB3(include_top=False, weights='imagenet', 
                             input_shape=(64, 64, 3), pooling='avg')
    except:
        base = EfficientNetB3(include_top=False, weights=None, 
                             input_shape=(64, 64, 3), pooling='avg')
    
    base.trainable = False
    inputs = layers.Input(shape=(64, 64, 3))
    x = base(inputs, training=False)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(2, activation='softmax')(x)
    return models.Model(inputs, outputs, name='EfficientNetB3')

def build_densenet121():
    """Build DenseNet121"""
    try:
        base = DenseNet121(include_top=False, weights='imagenet',
                          input_shape=(64, 64, 3), pooling='avg')
    except:
        base = DenseNet121(include_top=False, weights=None,
                          input_shape=(64, 64, 3), pooling='avg')
    
    base.trainable = False
    inputs = layers.Input(shape=(64, 64, 3))
    x = base(inputs, training=False)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(2, activation='softmax')(x)
    return models.Model(inputs, outputs, name='DenseNet121')

def build_resnet50():
    """Build ResNet50"""
    try:
        base = ResNet50(include_top=False, weights='imagenet',
                       input_shape=(64, 64, 3), pooling='avg')
    except:
        base = ResNet50(include_top=False, weights=None,
                       input_shape=(64, 64, 3), pooling='avg')
    
    base.trainable = False
    inputs = layers.Input(shape=(64, 64, 3))
    x = base(inputs, training=False)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(2, activation='softmax')(x)
    return models.Model(inputs, outputs, name='ResNet50')

def build_swin_transformer():
    """Build Simplified Swin Transformer"""
    inputs = layers.Input(shape=(64, 64, 3))
    
    # Patch embedding
    x = layers.Conv2D(96, kernel_size=4, strides=4, padding='same')(inputs)
    x = layers.LayerNormalization()(x)
    
    # Transformer blocks
    for i in range(2):
        residual = x
        x = layers.LayerNormalization()(x)
        x = layers.Conv2D(96, kernel_size=3, padding='same')(x)
        x = layers.Activation('gelu')(x)
        x = layers.Add()([x, residual])
        
        residual = x
        x = layers.LayerNormalization()(x)
        x = layers.Conv2D(384, kernel_size=1)(x)
        x = layers.Activation('gelu')(x)
        x = layers.Conv2D(96, kernel_size=1)(x)
        x = layers.Add()([x, residual])
    
    # Classification head
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(2, activation='softmax')(x)
    
    return models.Model(inputs, outputs, name='SwinTransformer')

# ============================================
# EVALUATION FUNCTION
# ============================================
def evaluate_model(model, val_gen, val_df):
    """Evaluate model and return metrics"""
    val_gen.reset()
    y_pred_proba = model.predict(val_gen, verbose=0)
    y_pred = np.argmax(y_pred_proba, axis=1)
    y_true = val_df['label_stage1'].values
    
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    return {
        'accuracy': accuracy,
        'sensitivity': recall,
        'specificity': specificity,
        'precision': precision,
        'f1_score': f1,
        'tp': int(tp), 'tn': int(tn),
        'fp': int(fp), 'fn': int(fn),
        'confusion_matrix': cm
    }

# ============================================
# MAIN TRAINING LOOP
# ============================================
def main():
    # Load data
    print("\n--- Loading Data ---")
    fold_splits = pd.read_csv(FOLD_SPLITS_PATH)
    master_index = pd.read_csv(MASTER_INDEX_PATH)

    # Remap Windows absolute dataset paths to repo-local dataset under local/data/dataset
    # Original CSV paths looked like:
    #   C:/Users/Jaron/Downloads/dataset/dataset\Sample1_CF\npy\...
    # but the actual data now lives in:
    #   <REPO_ROOT>/local/data/dataset/dataset/...
    if "path" in master_index.columns:
        old_prefix = "C:/Users/Jaron/Downloads/dataset/dataset"
        new_prefix = str((REPO_ROOT / "local" / "data" / "dataset" / "dataset").resolve())
        master_index["path"] = (
            master_index["path"]
            .astype(str)
            .str.replace(old_prefix, new_prefix, regex=False)
            .str.replace("\\", "/", regex=False)
        )
    
    if 'label_stage1' not in master_index.columns:
        master_index['label_stage1'] = master_index['class'].apply(
            lambda x: 1 if x in ['PF', 'CF'] else 0
        )
    
    print(f"✓ Loaded {len(master_index)} patches from {master_index['sample_id'].nunique()} samples")
    
    # Model builders
    model_builders = {
        'EfficientNetB3': build_efficientnet_b3,
        'DenseNet121': build_densenet121,
        'ResNet50': build_resnet50,
        'SwinTransformer': build_swin_transformer
    }
    
    # Load existing results if resuming
    results_path = OUTPUT_BASE / "all_results.csv"
    existing_results = []
    if results_path.exists():
        try:
            existing_df = pd.read_csv(results_path)
            existing_results = existing_df.to_dict('records')
            print(f"✓ Found existing results: {len(existing_results)} completed model/fold combinations")
        except Exception as e:
            print(f"⚠ Could not load existing results: {e}")
    
    # Storage for all results (start with existing)
    all_results = existing_results.copy()
    
    # Train each model
    for model_name, builder_fn in model_builders.items():
        if not MODELS_TO_TRAIN.get(model_name, False):
            print(f"\n⊘ Skipping {model_name}")
            continue
        
        print("\n" + "="*70)
        print(f"MODEL: {model_name}")
        print("="*70)
        
        model_results = []
        
        # Train on each fold
        for fold_num in range(1, 6):
            print(f"\n--- {model_name} - Fold {fold_num}/5 ---")
            
            # Output directory for this model/fold
            output_dir = OUTPUT_BASE / model_name / f"fold{fold_num}"
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # Check if this model/fold is already complete
            model_path = output_dir / "best_model.h5"
            history_path = output_dir / "history.csv"
            
            # Check if already completed
            already_done = False
            existing_result = None
            for result in existing_results:
                if result.get('model') == model_name and result.get('fold') == fold_num:
                    existing_result = result
                    break
            
            if model_path.exists() and history_path.exists():
                if existing_result:
                    print(f"✓ Already completed - skipping training")
                    print(f"  Sensitivity: {existing_result.get('sensitivity', 'N/A'):.4f}")
                    print(f"  Specificity: {existing_result.get('specificity', 'N/A'):.4f}")
                    print(f"  F1-Score:    {existing_result.get('f1_score', 'N/A'):.4f}")
                    # Load metrics from existing result
                    metrics = {
                        'sensitivity': existing_result.get('sensitivity', 0),
                        'specificity': existing_result.get('specificity', 0),
                        'precision': existing_result.get('precision', 0),
                        'f1_score': existing_result.get('f1_score', 0),
                        'accuracy': existing_result.get('accuracy', 0),
                        'tp': existing_result.get('tp', 0),
                        'tn': existing_result.get('tn', 0),
                        'fp': existing_result.get('fp', 0),
                        'fn': existing_result.get('fn', 0),
                        'confusion_matrix': np.array([[existing_result.get('tn', 0), existing_result.get('fp', 0)],
                                                      [existing_result.get('fn', 0), existing_result.get('tp', 0)]])
                    }
                    model_results.append(metrics)
                    already_done = True
                else:
                    print(f"⚠ Model exists but no result found - will re-evaluate")
            
            if already_done:
                continue
            
            # Prepare fold data
            fold_data = fold_splits[fold_splits['fold'] == fold_num]
            train_samples = fold_data[fold_data['split'] == 'train']['sample_id'].tolist()
            val_samples = fold_data[fold_data['split'] == 'val']['sample_id'].tolist()
            
            train_df = master_index[master_index['sample_id'].isin(train_samples)].copy()
            val_df = master_index[master_index['sample_id'].isin(val_samples)].copy()
            
            print(f"Train: {len(train_df)} patches | Val: {len(val_df)} patches")
            
            # Create generators
            train_gen = NumpyDataGenerator(train_df, BATCH_SIZE, shuffle=True, augment=True)
            val_gen = NumpyDataGenerator(val_df, BATCH_SIZE, shuffle=False, augment=False)
            
            # Build model
            model = builder_fn()
            print(f"Parameters: {model.count_params():,}")
            
            # Calculate class weights
            classes = np.unique(train_df['label_stage1'])
            weights = compute_class_weight('balanced', classes=classes, y=train_df['label_stage1'])
            class_weights = dict(zip(classes, weights))
            
            # Compile
            model.compile(
                optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
                loss='categorical_crossentropy',
                metrics=['accuracy', 
                        keras.metrics.Precision(name='precision'),
                        keras.metrics.Recall(name='recall'),
                        keras.metrics.AUC(name='auc')]
            )
            
            # Callbacks (with verbose output similar to train_stage1_npy.py)
            callbacks = [
                keras.callbacks.ModelCheckpoint(
                    str(output_dir / "best_model.h5"),
                    monitor='val_recall',
                    mode='max',
                    save_best_only=True,
                    verbose=1
                ),
                keras.callbacks.EarlyStopping(
                    monitor='val_recall',
                    patience=10,
                    mode='max',
                    restore_best_weights=True,
                    verbose=1
                ),
                keras.callbacks.ReduceLROnPlateau(
                    monitor='val_loss',
                    factor=0.5,
                    patience=5,
                    min_lr=1e-7,
                    verbose=1
                ),
                keras.callbacks.CSVLogger(
                    str(output_dir / "history.csv")
                )
            ]
            
            # Train (show per-epoch progress bars like train_stage1_npy.py)
            print("\n" + "="*50)
            print(f"STARTING TRAINING - {model_name} Fold {fold_num}")
            print("="*50)
            start_time = datetime.now()
            
            history = model.fit(
                train_gen,
                validation_data=val_gen,
                epochs=EPOCHS,
                callbacks=callbacks,
                class_weight=class_weights,
                verbose=1
            )
            
            elapsed = (datetime.now() - start_time).total_seconds()
            print(f"done ({elapsed:.0f}s)")
            
            # Evaluate
            metrics = evaluate_model(model, val_gen, val_df)
            
            print(f"  Sensitivity: {metrics['sensitivity']:.4f} (PRIMARY)")
            print(f"  Specificity: {metrics['specificity']:.4f}")
            print(f"  F1-Score:    {metrics['f1_score']:.4f}")
            
            # Save results (remove any existing entry for this model/fold first)
            all_results = [r for r in all_results if not (r.get('model') == model_name and r.get('fold') == fold_num)]
            
            result_entry = {
                'model': model_name,
                'fold': fold_num,
                'train_patches': len(train_df),
                'val_patches': len(val_df),
                **{k: v for k, v in metrics.items() if k != 'confusion_matrix'}
            }
            all_results.append(result_entry)
            model_results.append(metrics)
            
            # Save results incrementally (after each fold completes)
            results_df = pd.DataFrame(all_results)
            results_df.to_csv(results_path, index=False)
            
            # Save confusion matrix plot
            plt.figure(figsize=(8, 6))
            sns.heatmap(metrics['confusion_matrix'], annot=True, fmt='d', cmap='Blues',
                       xticklabels=['No Ferning', 'Ferning'],
                       yticklabels=['No Ferning', 'Ferning'])
            plt.title(f'{model_name} - Fold {fold_num}')
            plt.ylabel('True')
            plt.xlabel('Predicted')
            plt.savefig(str(output_dir / "confusion_matrix.png"), dpi=150, bbox_inches='tight')
            plt.close()
            
            # Clear memory
            del model
            keras.backend.clear_session()
        
        # Calculate fold averages for this model
        print(f"\n{model_name} - Average across 5 folds:")
        avg_sens = np.mean([m['sensitivity'] for m in model_results])
        std_sens = np.std([m['sensitivity'] for m in model_results])
        avg_spec = np.mean([m['specificity'] for m in model_results])
        std_spec = np.std([m['specificity'] for m in model_results])
        avg_f1 = np.mean([m['f1_score'] for m in model_results])
        std_f1 = np.std([m['f1_score'] for m in model_results])
        
        print(f"  Sensitivity: {avg_sens:.4f} ± {std_sens:.4f}")
        print(f"  Specificity: {avg_spec:.4f} ± {std_spec:.4f}")
        print(f"  F1-Score:    {avg_f1:.4f} ± {std_f1:.4f}")
    
    # Save all results
    results_df = pd.DataFrame(all_results)
    results_path = OUTPUT_BASE / "all_results.csv"
    results_df.to_csv(results_path, index=False)
    print(f"\n✓ All results saved to: {results_path}")
    
    # Summary
    print("\n" + "="*70)
    print("SUMMARY - AVERAGE SENSITIVITY BY MODEL")
    print("="*70)
    summary = results_df.groupby('model')['sensitivity'].agg(['mean', 'std']).sort_values('mean', ascending=False)
    print(summary)
    
    print("\n✓ Training complete!")
    print(f"✓ Best model: {summary.index[0]} (Sensitivity: {summary.iloc[0]['mean']:.4f})")
    print(f"\nOutputs saved to: {OUTPUT_BASE}")

if __name__ == "__main__":
    main()