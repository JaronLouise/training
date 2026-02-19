"""
data_loader.py
Data loading and preprocessing utilities

Handles loading .npy files, preprocessing, and data augmentation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import cv2
import tensorflow as tf
from tensorflow import keras
from pathlib import Path
from typing import Optional


def preprocess_npy(npy_path: str | Path) -> np.ndarray:
    """
    Load and preprocess .npy file for model input.
    
    Handles both preprocessed (ImageNet normalized) and raw images.
    Ensures output is (64, 64, 3) float32 with ImageNet normalization.
    
    Args:
        npy_path: Path to .npy file
    
    Returns:
        Preprocessed image array (64, 64, 3) float32
    """
    img_array = np.load(npy_path)
    
    # Check if already preprocessed (values outside [0,1] or [0,255])
    is_preprocessed = (img_array.min() < 0) or (img_array.max() > 255)
    
    if is_preprocessed:
        # Already preprocessed - just ensure correct format
        img_array = img_array.astype(np.float32)
        
        # Ensure 3 channels
        if img_array.ndim == 2:
            img_array = np.stack([img_array] * 3, axis=-1)
        elif img_array.shape[-1] == 1:
            img_array = np.repeat(img_array, 3, axis=-1)
        
        return img_array
    
    # Full preprocessing pipeline
    # Ensure 3D (H, W, C)
    if img_array.ndim == 2:
        img_array = np.stack([img_array] * 3, axis=-1)
    
    # Resize to (64, 64) if needed
    if img_array.shape[:2] != (64, 64):
        img_array = cv2.resize(img_array, (64, 64))
    
    # Ensure 3 channels
    if img_array.ndim == 2:
        img_array = np.stack([img_array] * 3, axis=-1)
    elif img_array.shape[-1] == 1:
        img_array = np.repeat(img_array, 3, axis=-1)
    
    # Normalize to [0, 1] if not already
    if img_array.max() > 1.0:
        img_array = img_array / 255.0
    
    # Convert to float32
    img_array = img_array.astype(np.float32)
    
    # ImageNet normalization
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img_array = (img_array - mean) / std
    
    return img_array


class NumpyDataGenerator(keras.utils.Sequence):
    """
    Custom data generator for .npy files with augmentation support.
    
    Handles:
    - Loading .npy files on-the-fly
    - Data augmentation (training only)
    - Proper batching and shuffling
    - One-hot encoding of labels
    """
    
    def __init__(
        self,
        dataframe: pd.DataFrame,
        batch_size: int = 32,
        shuffle: bool = True,
        augment: bool = False
    ):
        """
        Initialize data generator.
        
        Args:
            dataframe: DataFrame with 'path' and 'label_stage1' columns
            batch_size: Batch size
            shuffle: Whether to shuffle data each epoch
            augment: Whether to apply augmentation
        """
        self.df = dataframe.reset_index(drop=True)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.augment = augment
        self.n = len(self.df)
        self.on_epoch_end()
    
    def __len__(self) -> int:
        """Number of batches per epoch"""
        return int(np.ceil(self.n / self.batch_size))
    
    def __getitem__(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        """
        Get batch of data.
        
        Args:
            index: Batch index
        
        Returns:
            Tuple of (images, labels) where:
            - images: (batch_size, 64, 64, 3) float32
            - labels: (batch_size, 2) one-hot encoded
        """
        start_idx = index * self.batch_size
        end_idx = min((index + 1) * self.batch_size, self.n)
        batch_indices = self.indices[start_idx:end_idx]
        
        batch_df = self.df.iloc[batch_indices]
        
        # Load and preprocess images
        X = np.array([preprocess_npy(path) for path in batch_df['path']])
        
        # Apply augmentation if enabled
        if self.augment:
            X = self._augment_batch(X)
        
        # One-hot encode labels
        y = keras.utils.to_categorical(
            batch_df['label_stage1'].values,
            num_classes=2
        )
        
        return X, y
    
    def _augment_batch(self, images: np.ndarray) -> np.ndarray:
        """
        Apply augmentation to a batch of images.
        
        Augmentations:
        - Random rotation (0, 90, 180, 270 degrees)
        - Random horizontal/vertical flips
        - Random brightness adjustment (±15%)
        - Random zoom (90-110%)
        
        Args:
            images: Batch of images (N, H, W, C)
        
        Returns:
            Augmented images (N, H, W, C)
        """
        augmented = []
        for img in images:
            # Ensure RGB shape
            if img.shape[-1] != 3:
                if img.ndim == 2:
                    img = np.stack([img] * 3, axis=-1)
                elif img.shape[-1] == 1:
                    img = np.repeat(img, 3, axis=-1)
            
            # Random rotation
            k = np.random.randint(0, 4)
            img = np.rot90(img, k)
            
            # Random horizontal flip
            if np.random.random() > 0.5:
                img = np.fliplr(img)
            
            # Random vertical flip
            if np.random.random() > 0.5:
                img = np.flipud(img)
            
            # Random brightness
            if np.random.random() > 0.5:
                brightness_factor = np.random.uniform(0.85, 1.15)
                img = img * brightness_factor
                img = np.clip(img, -3, 3)  # Clip after normalization
            
            # Random zoom
            if np.random.random() > 0.5:
                zoom_factor = np.random.uniform(0.9, 1.1)
                h, w = img.shape[:2]
                new_h, new_w = int(h * zoom_factor), int(w * zoom_factor)
                
                img_temp = cv2.resize(img, (new_w, new_h))
                
                if zoom_factor > 1.0:
                    # Crop center
                    start_h = (new_h - h) // 2
                    start_w = (new_w - w) // 2
                    img = img_temp[start_h:start_h+h, start_w:start_w+w]
                else:
                    # Pad
                    pad_h = (h - new_h) // 2
                    pad_w = (w - new_w) // 2
                    img = np.pad(
                        img_temp,
                        ((pad_h, h-new_h-pad_h), (pad_w, w-new_w-pad_w), (0, 0)),
                        mode='reflect'
                    )
            
            # Final shape check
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
        """Called at the end of each epoch"""
        self.indices = np.arange(self.n)
        if self.shuffle:
            np.random.shuffle(self.indices)
    
    def reset(self):
        """Reset generator for prediction"""
        self.on_epoch_end()


def load_fold_data(
    master_index: pd.DataFrame,
    fold_splits: pd.DataFrame,
    fold_num: int,
    repo_root: Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load train/val data for a specific fold.
    
    Args:
        master_index: Master patch index DataFrame
        fold_splits: Fold splits DataFrame
        fold_num: Fold number (1-5)
        repo_root: Repository root path for path remapping
    
    Returns:
        Tuple of (train_df, val_df)
    """
    # Remap Windows paths to repo-local paths if needed
    if "path" in master_index.columns:
        old_prefix = "C:/Users/Jaron/Downloads/dataset/dataset"
        new_prefix = str((repo_root / "local" / "data" / "dataset" / "dataset").resolve())
        
        master_index = master_index.copy()
        master_index["path"] = (
            master_index["path"]
            .astype(str)
            .str.replace(old_prefix, new_prefix, regex=False)
            .str.replace("\\", "/", regex=False)
        )
    
    # Ensure label_stage1 exists
    if 'label_stage1' not in master_index.columns:
        master_index = master_index.copy()
        master_index['label_stage1'] = master_index['class'].apply(
            lambda x: 1 if x in ['PF', 'CF'] else 0
        )
    
    # Get fold data
    fold_data = fold_splits[fold_splits['fold'] == fold_num]
    train_samples = fold_data[fold_data['split'] == 'train']['sample_id'].tolist()
    val_samples = fold_data[fold_data['split'] == 'val']['sample_id'].tolist()
    
    train_df = master_index[master_index['sample_id'].isin(train_samples)].copy()
    val_df = master_index[master_index['sample_id'].isin(val_samples)].copy()
    
    return train_df, val_df
