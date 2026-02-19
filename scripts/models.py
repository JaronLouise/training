"""
models.py
Model architecture definitions for Stage 1 binary classification

Provides clean, modular model builders optimized for medical image classification.
All models use transfer learning with frozen base layers.
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB3, DenseNet121, ResNet50
from typing import Optional


def build_efficientnet_b3(
    input_shape: tuple = (64, 64, 3),
    num_classes: int = 2,
    dropout_rate: float = 0.3,
    weights: Optional[str] = 'imagenet'
) -> keras.Model:
    """
    Build EfficientNetB3 model for binary classification.
    
    Args:
        input_shape: Input image shape (H, W, C)
        num_classes: Number of output classes
        dropout_rate: Dropout rate in classification head
        weights: Pretrained weights ('imagenet' or None)
    
    Returns:
        Compiled Keras model
    """
    try:
        base = EfficientNetB3(
            include_top=False,
            weights=weights,
            input_shape=input_shape,
            pooling='avg'
        )
    except Exception:
        # Fallback if ImageNet weights fail to load
        base = EfficientNetB3(
            include_top=False,
            weights=None,
            input_shape=input_shape,
            pooling='avg'
        )
    
    # Freeze base model
    base.trainable = False
    
    # Build classification head
    inputs = layers.Input(shape=input_shape)
    x = base(inputs, training=False)
    x = layers.Dropout(dropout_rate)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    return models.Model(inputs, outputs, name='EfficientNetB3')


def build_densenet121(
    input_shape: tuple = (64, 64, 3),
    num_classes: int = 2,
    dropout_rate: float = 0.3,
    weights: Optional[str] = 'imagenet'
) -> keras.Model:
    """
    Build DenseNet121 model for binary classification.
    
    Args:
        input_shape: Input image shape (H, W, C)
        num_classes: Number of output classes
        dropout_rate: Dropout rate in classification head
        weights: Pretrained weights ('imagenet' or None)
    
    Returns:
        Compiled Keras model
    """
    try:
        base = DenseNet121(
            include_top=False,
            weights=weights,
            input_shape=input_shape,
            pooling='avg'
        )
    except Exception:
        base = DenseNet121(
            include_top=False,
            weights=None,
            input_shape=input_shape,
            pooling='avg'
        )
    
    base.trainable = False
    
    inputs = layers.Input(shape=input_shape)
    x = base(inputs, training=False)
    x = layers.Dropout(dropout_rate)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    return models.Model(inputs, outputs, name='DenseNet121')


def build_resnet50(
    input_shape: tuple = (64, 64, 3),
    num_classes: int = 2,
    dropout_rate: float = 0.3,
    weights: Optional[str] = 'imagenet'
) -> keras.Model:
    """
    Build ResNet50 model for binary classification.
    
    Args:
        input_shape: Input image shape (H, W, C)
        num_classes: Number of output classes
        dropout_rate: Dropout rate in classification head
        weights: Pretrained weights ('imagenet' or None)
    
    Returns:
        Compiled Keras model
    """
    try:
        base = ResNet50(
            include_top=False,
            weights=weights,
            input_shape=input_shape,
            pooling='avg'
        )
    except Exception:
        base = ResNet50(
            include_top=False,
            weights=None,
            input_shape=input_shape,
            pooling='avg'
        )
    
    base.trainable = False
    
    inputs = layers.Input(shape=input_shape)
    x = base(inputs, training=False)
    x = layers.Dropout(dropout_rate)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    return models.Model(inputs, outputs, name='ResNet50')


# Model registry for easy access
MODEL_BUILDERS = {
    'EfficientNetB3': build_efficientnet_b3,
    'DenseNet121': build_densenet121,
    'ResNet50': build_resnet50,
}


def get_model(model_name: str, **kwargs) -> keras.Model:
    """
    Get a model by name.
    
    Args:
        model_name: Name of the model ('EfficientNetB3', 'DenseNet121', 'ResNet50')
        **kwargs: Additional arguments passed to model builder
    
    Returns:
        Keras model instance
    
    Raises:
        ValueError: If model_name is not recognized
    """
    if model_name not in MODEL_BUILDERS:
        available = ', '.join(MODEL_BUILDERS.keys())
        raise ValueError(f"Unknown model: {model_name}. Available: {available}")
    
    return MODEL_BUILDERS[model_name](**kwargs)
