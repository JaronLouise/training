"""
losses.py
Custom loss functions for imbalanced medical image classification

Provides TensorFlow-compatible loss functions that are:
1. Stable (no retracing warnings)
2. Optimized for class imbalance
3. Suitable for medical datasets (prioritize sensitivity)
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow import keras
from typing import Optional
import numpy as np

# Compatibility wrapper for Keras serialization
# TensorFlow 2.16+ uses Keras 3.x with different API
def register_keras_serializable(package=None):
    """Register Keras serializable - compatible with TF 2.10+ and 2.16+"""
    def decorator(cls):
        # Try TensorFlow 2.16+ (Keras 3.x) - uses keras.utils
        try:
            if hasattr(keras.utils, 'register_keras_serializable'):
                return keras.utils.register_keras_serializable(package=package)(cls)
        except:
            pass
        
        # Try TensorFlow 2.10-2.15 (Keras 2.x) - uses keras.saving
        try:
            if hasattr(keras.saving, 'register_keras_serializable'):
                return keras.saving.register_keras_serializable(package=package)(cls)
        except:
            pass
        
        # Fallback: return class as-is (still works, just not Keras-serializable)
        # The classes will still work for training, just can't save/load via Keras format
        return cls
    return decorator


@register_keras_serializable(package="CustomLosses")
class FocalLoss(keras.losses.Loss):
    """
    Focal Loss for addressing class imbalance.
    
    Reference: Lin et al. "Focal Loss for Dense Object Detection" (2017)
    https://arxiv.org/abs/1708.02002
    
    Focal loss applies a modulating term to cross entropy loss to focus
    learning on hard misclassified examples. It down-weights easy examples
    and focuses on hard negatives.
    
    Formula: FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    
    Where:
    - p_t is the model's probability for the correct class
    - gamma focuses on hard examples (typical: 2.0)
    - alpha balances classes (typical: inverse class frequency)
    
    Args:
        alpha: Class balancing factor (shape: [num_classes] or scalar)
               If None, no class weighting is applied
        gamma: Focusing parameter (default: 2.0)
               Higher gamma = more focus on hard examples
               gamma=0 reduces to standard cross-entropy
        from_logits: Whether predictions are logits or probabilities
        label_smoothing: Amount of label smoothing (0.0 to 1.0)
    
    Example:
        >>> # Binary classification with imbalance
        >>> alpha = [0.25, 0.75]  # More weight on minority class
        >>> loss_fn = FocalLoss(alpha=alpha, gamma=2.0)
        >>> 
        >>> # In model.compile():
        >>> model.compile(optimizer='adam', loss=loss_fn, metrics=['accuracy'])
    """
    
    def __init__(
        self,
        alpha: Optional[float | list | np.ndarray] = None,
        gamma: float = 2.0,
        from_logits: bool = False,
        label_smoothing: float = 0.0,
        name: str = "focal_loss"
    ):
        super().__init__(name=name)
        self.gamma = gamma
        self.from_logits = from_logits
        self.label_smoothing = label_smoothing
        
        # Handle alpha (class weights)
        if alpha is None:
            self.alpha = None
        elif isinstance(alpha, (list, tuple, np.ndarray)):
            # Convert to TensorFlow constant to avoid retracing
            self.alpha = tf.constant(alpha, dtype=tf.float32)
        else:
            # Scalar alpha
            self.alpha = tf.constant(alpha, dtype=tf.float32)
    
    def call(self, y_true, y_pred):
        """
        Compute focal loss.
        
        Args:
            y_true: Ground truth labels (shape: [batch_size, num_classes])
            y_pred: Predicted probabilities or logits (shape: [batch_size, num_classes])
        
        Returns:
            Focal loss value (scalar)
        """
        # Convert to float32 for numerical stability
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)
        
        # Apply label smoothing if specified
        if self.label_smoothing > 0:
            num_classes = tf.cast(tf.shape(y_true)[-1], tf.float32)
            y_true = y_true * (1.0 - self.label_smoothing) + (self.label_smoothing / num_classes)
        
        # Convert logits to probabilities if needed
        if self.from_logits:
            y_pred = tf.nn.softmax(y_pred, axis=-1)
        
        # Clip predictions to prevent log(0)
        epsilon = tf.keras.backend.epsilon()
        y_pred = tf.clip_by_value(y_pred, epsilon, 1.0 - epsilon)
        
        # Compute cross entropy
        ce = -y_true * tf.math.log(y_pred)
        
        # Compute focal term: (1 - p_t)^gamma
        # p_t is the probability of the correct class
        p_t = tf.reduce_sum(y_true * y_pred, axis=-1, keepdims=True)
        focal_term = tf.pow(1.0 - p_t, self.gamma)
        
        # Apply focal term to cross entropy
        focal_loss = focal_term * ce
        
        # Apply alpha (class weights) if specified
        if self.alpha is not None:
            # Expand alpha to match batch dimension
            alpha_t = y_true * self.alpha
            focal_loss = alpha_t * focal_loss
        
        # Return mean loss
        return tf.reduce_mean(tf.reduce_sum(focal_loss, axis=-1))
    
    def get_config(self):
        """Required for model saving/loading"""
        config = super().get_config()
        config.update({
            "gamma": self.gamma,
            "from_logits": self.from_logits,
            "label_smoothing": self.label_smoothing,
        })
        # Convert alpha tensor to list for serialization
        if self.alpha is not None:
            config["alpha"] = self.alpha.numpy().tolist() if hasattr(self.alpha, 'numpy') else float(self.alpha)
        else:
            config["alpha"] = None
        return config
    
    @classmethod
    def from_config(cls, config):
        """Required for model loading"""
        return cls(**config)


@register_keras_serializable(package="CustomLosses")
class WeightedCategoricalCrossentropy(keras.losses.Loss):
    """
    Categorical cross-entropy with class weights.
    
    This is a cleaner alternative to using sample_weight in model.fit().
    The class weights are baked into the loss function, eliminating the
    need to pass sample weights separately.
    
    Args:
        class_weights: Dictionary or array of class weights
        from_logits: Whether predictions are logits
        label_smoothing: Amount of label smoothing
    
    Example:
        >>> class_weights = {0: 0.5, 1: 2.0}  # More weight on class 1
        >>> loss_fn = WeightedCategoricalCrossentropy(class_weights)
        >>> model.compile(optimizer='adam', loss=loss_fn)
    """
    
    def __init__(
        self,
        class_weights: dict | list | np.ndarray,
        from_logits: bool = False,
        label_smoothing: float = 0.0,
        name: str = "weighted_categorical_crossentropy"
    ):
        super().__init__(name=name)
        self.from_logits = from_logits
        self.label_smoothing = label_smoothing
        
        # Convert class weights to tensor
        if isinstance(class_weights, dict):
            # Sort by key to ensure correct order
            weights = [class_weights[i] for i in sorted(class_weights.keys())]
            self.class_weights = tf.constant(weights, dtype=tf.float32)
        else:
            self.class_weights = tf.constant(class_weights, dtype=tf.float32)
    
    def call(self, y_true, y_pred):
        """Compute weighted cross-entropy loss"""
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)
        
        # Apply label smoothing
        if self.label_smoothing > 0:
            num_classes = tf.cast(tf.shape(y_true)[-1], tf.float32)
            y_true = y_true * (1.0 - self.label_smoothing) + (self.label_smoothing / num_classes)
        
        # Compute cross entropy
        if self.from_logits:
            ce = tf.nn.softmax_cross_entropy_with_logits(
                labels=y_true, logits=y_pred
            )
        else:
            epsilon = tf.keras.backend.epsilon()
            y_pred = tf.clip_by_value(y_pred, epsilon, 1.0 - epsilon)
            ce = -tf.reduce_sum(y_true * tf.math.log(y_pred), axis=-1)
        
        # Apply class weights
        weights = tf.reduce_sum(y_true * self.class_weights, axis=-1)
        weighted_ce = ce * weights
        
        return tf.reduce_mean(weighted_ce)
    
    def get_config(self):
        config = super().get_config()
        config.update({
            "class_weights": self.class_weights.numpy().tolist(),
            "from_logits": self.from_logits,
            "label_smoothing": self.label_smoothing,
        })
        return config
    
    @classmethod
    def from_config(cls, config):
        return cls(**config)


@register_keras_serializable(package="CustomLosses")
class SensitivitySpecificityLoss(keras.losses.Loss):
    """
    Custom loss that directly optimizes sensitivity and specificity.
    
    For medical binary classification where both sensitivity (recall)
    and specificity (true negative rate) are important, but with
    different priorities.
    
    Loss = beta * (1 - sensitivity) + (1 - beta) * (1 - specificity)
    
    Args:
        beta: Weight for sensitivity (0 to 1)
              beta=0.7 means 70% focus on sensitivity, 30% on specificity
        smooth: Smoothing factor to prevent division by zero
    
    Example:
        >>> # Prioritize sensitivity (minimize false negatives)
        >>> loss_fn = SensitivitySpecificityLoss(beta=0.7)
        >>> model.compile(optimizer='adam', loss=loss_fn)
    """
    
    def __init__(
        self,
        beta: float = 0.5,
        smooth: float = 1.0,
        name: str = "sensitivity_specificity_loss"
    ):
        super().__init__(name=name)
        self.beta = beta
        self.smooth = smooth
    
    def call(self, y_true, y_pred):
        """
        Compute sensitivity-specificity loss.
        
        Only works for binary classification where:
        - Class 0 is negative
        - Class 1 is positive
        """
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)
        
        # Get predictions for positive class (index 1)
        y_true_pos = y_true[:, 1]
        y_pred_pos = y_pred[:, 1]
        
        # True positives and false negatives (for sensitivity)
        tp = tf.reduce_sum(y_true_pos * y_pred_pos)
        fn = tf.reduce_sum(y_true_pos * (1.0 - y_pred_pos))
        
        # True negatives and false positives (for specificity)
        y_true_neg = y_true[:, 0]
        y_pred_neg = y_pred[:, 0]
        tn = tf.reduce_sum(y_true_neg * y_pred_neg)
        fp = tf.reduce_sum(y_true_neg * (1.0 - y_pred_neg))
        
        # Compute sensitivity and specificity with smoothing
        sensitivity = (tp + self.smooth) / (tp + fn + self.smooth)
        specificity = (tn + self.smooth) / (tn + fp + self.smooth)
        
        # Combined loss (minimize: 1 - metric)
        loss = self.beta * (1.0 - sensitivity) + (1.0 - self.beta) * (1.0 - specificity)
        
        return loss
    
    def get_config(self):
        config = super().get_config()
        config.update({
            "beta": self.beta,
            "smooth": self.smooth,
        })
        return config
    
    @classmethod
    def from_config(cls, config):
        return cls(**config)


# ============================================
# HELPER FUNCTIONS
# ============================================

def get_recommended_loss(
    class_weights: dict,
    imbalance_ratio: float,
    use_case: str = "medical_binary"
) -> keras.losses.Loss:
    """
    Get recommended loss function based on your dataset characteristics.
    
    Args:
        class_weights: Computed class weights
        imbalance_ratio: max_class_count / min_class_count
        use_case: Type of classification
    
    Returns:
        Configured loss function
    
    Recommendations:
        - Mild imbalance (<3:1): WeightedCategoricalCrossentropy
        - Moderate (3-10:1): FocalLoss with gamma=2.0
        - Severe (>10:1): FocalLoss with gamma=2.5-3.0
    """
    if use_case == "medical_binary" and imbalance_ratio > 5:
        # Severe imbalance in medical binary classification
        # Use focal loss with moderate gamma
        alpha = [class_weights[0], class_weights[1]]
        return FocalLoss(alpha=alpha, gamma=2.5, label_smoothing=0.05)
    
    elif imbalance_ratio > 3:
        # Moderate to severe imbalance
        # Use focal loss with standard gamma
        if isinstance(class_weights, dict):
            alpha = [class_weights[i] for i in sorted(class_weights.keys())]
        else:
            alpha = class_weights
        return FocalLoss(alpha=alpha, gamma=2.0)
    
    else:
        # Mild imbalance
        # Use weighted cross-entropy
        return WeightedCategoricalCrossentropy(class_weights)


# ============================================
# USAGE EXAMPLES
# ============================================

if __name__ == "__main__":
    print("="*70)
    print("LOSS FUNCTIONS FOR IMBALANCED MEDICAL CLASSIFICATION")
    print("="*70)
    
    # Example 1: Your Stage 1 data (Ferning: 3838, No Ferning: 459)
    print("\nExample 1: Stage 1 PROM (Binary Classification)")
    print("-"*70)
    
    imbalance_ratio = 3838 / 459  # ~8.4:1
    class_weights = {0: 4.18, 1: 0.5}  # Example weights
    
    print(f"Imbalance ratio: {imbalance_ratio:.2f}:1")
    print(f"Class weights: {class_weights}")
    print(f"Recommendation: FocalLoss (imbalance > 5:1)")
    
    # Create focal loss
    alpha = [class_weights[0], class_weights[1]]
    focal_loss = FocalLoss(alpha=alpha, gamma=2.5)
    print(f"\nFocal Loss configured:")
    print(f"  Alpha: {alpha}")
    print(f"  Gamma: 2.5")
    print(f"  Effect: Down-weights easy examples, focuses on hard negatives")
    
    # Example 2: Moderate imbalance
    print("\n" + "="*70)
    print("Example 2: Moderate Imbalance (4:1 ratio)")
    print("-"*70)
    
    class_weights_mod = {0: 0.8, 1: 1.6}
    weighted_ce = WeightedCategoricalCrossentropy(class_weights_mod)
    print(f"Class weights: {class_weights_mod}")
    print(f"Recommendation: WeightedCategoricalCrossentropy")
    print(f"  Simpler than focal loss, works well for moderate imbalance")
    
    # Example 3: Medical-specific loss
    print("\n" + "="*70)
    print("Example 3: Medical Binary (Prioritize Sensitivity)")
    print("-"*70)
    
    sens_spec_loss = SensitivitySpecificityLoss(beta=0.7)
    print("SensitivitySpecificityLoss configured:")
    print("  Beta: 0.7 (70% sensitivity, 30% specificity)")
    print("  Use case: When false negatives are more costly than false positives")
    
    print("\n" + "="*70)
    print("USAGE IN model.compile():")
    print("="*70)
    print("""
    # Option 1: Focal Loss (recommended for your dataset)
    from losses import FocalLoss
    loss_fn = FocalLoss(alpha=[4.18, 0.5], gamma=2.5)
    
    # Option 2: Weighted CE (simpler alternative)
    from losses import WeightedCategoricalCrossentropy
    loss_fn = WeightedCategoricalCrossentropy(class_weights={0: 4.18, 1: 0.5})
    
    # Option 3: Sensitivity-Specificity (medical-specific)
    from losses import SensitivitySpecificityLoss
    loss_fn = SensitivitySpecificityLoss(beta=0.7)
    
    # Compile model
    model.compile(
        optimizer=keras.optimizers.Adam(1e-4),
        loss=loss_fn,
        metrics=['accuracy', Sensitivity(), Specificity()]
    )
    """)
