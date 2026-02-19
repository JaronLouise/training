"""
metrics.py
Custom metrics for medical image classification

Provides TensorFlow metrics for evaluating model performance with
special focus on medical classification requirements:
- Sensitivity (Recall/TPR) - minimize false negatives
- Specificity (TNR) - minimize false positives  
- Balanced Accuracy - handles class imbalance
- AUC-ROC - threshold-independent metric
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow import keras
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


@register_keras_serializable(package="CustomMetrics")
class Sensitivity(keras.metrics.Metric):
    """
    Sensitivity (Recall / True Positive Rate)
    
    Measures the proportion of actual positives correctly identified.
    
    Formula: TP / (TP + FN)
    
    In medical context:
    - High sensitivity = few false negatives = few missed diagnoses
    - Critical for screening tests
    
    For binary classification with one-hot encoded labels:
    - positive_class_index: Index of the positive class (default: 1)
    """
    
    def __init__(self, positive_class_index: int = 1, name: str = "sensitivity", **kwargs):
        super().__init__(name=name, **kwargs)
        self.positive_class_index = positive_class_index
        self.true_positives = self.add_weight(name="tp", initializer="zeros")
        self.false_negatives = self.add_weight(name="fn", initializer="zeros")
    
    def update_state(self, y_true, y_pred, sample_weight=None):
        # Get predictions for positive class
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)
        
        # Extract positive class
        y_true_pos = y_true[:, self.positive_class_index]
        y_pred_pos = y_pred[:, self.positive_class_index]
        
        # Threshold predictions at 0.5
        y_pred_binary = tf.cast(y_pred_pos >= 0.5, tf.float32)
        
        # Calculate TP and FN
        tp = tf.reduce_sum(y_true_pos * y_pred_binary)
        fn = tf.reduce_sum(y_true_pos * (1.0 - y_pred_binary))
        
        self.true_positives.assign_add(tp)
        self.false_negatives.assign_add(fn)
    
    def result(self):
        # Add small epsilon to prevent division by zero
        epsilon = tf.keras.backend.epsilon()
        return self.true_positives / (self.true_positives + self.false_negatives + epsilon)
    
    def reset_state(self):
        self.true_positives.assign(0.0)
        self.false_negatives.assign(0.0)
    
    def get_config(self):
        config = super().get_config()
        config.update({"positive_class_index": self.positive_class_index})
        return config


@register_keras_serializable(package="CustomMetrics")
class Specificity(keras.metrics.Metric):
    """
    Specificity (True Negative Rate)
    
    Measures the proportion of actual negatives correctly identified.
    
    Formula: TN / (TN + FP)
    
    In medical context:
    - High specificity = few false positives = few unnecessary treatments
    - Critical for confirmatory tests
    """
    
    def __init__(self, negative_class_index: int = 0, name: str = "specificity", **kwargs):
        super().__init__(name=name, **kwargs)
        self.negative_class_index = negative_class_index
        self.true_negatives = self.add_weight(name="tn", initializer="zeros")
        self.false_positives = self.add_weight(name="fp", initializer="zeros")
    
    def update_state(self, y_true, y_pred, sample_weight=None):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)
        
        # Extract negative class
        y_true_neg = y_true[:, self.negative_class_index]
        y_pred_neg = y_pred[:, self.negative_class_index]
        
        # Threshold predictions at 0.5
        y_pred_binary = tf.cast(y_pred_neg >= 0.5, tf.float32)
        
        # Calculate TN and FP
        tn = tf.reduce_sum(y_true_neg * y_pred_binary)
        fp = tf.reduce_sum(y_true_neg * (1.0 - y_pred_binary))
        
        self.true_negatives.assign_add(tn)
        self.false_positives.assign_add(fp)
    
    def result(self):
        epsilon = tf.keras.backend.epsilon()
        return self.true_negatives / (self.true_negatives + self.false_positives + epsilon)
    
    def reset_state(self):
        self.true_negatives.assign(0.0)
        self.false_positives.assign(0.0)
    
    def get_config(self):
        config = super().get_config()
        config.update({"negative_class_index": self.negative_class_index})
        return config


@register_keras_serializable(package="CustomMetrics")
class BalancedAccuracy(keras.metrics.Metric):
    """
    Balanced Accuracy
    
    Average of sensitivity and specificity, handles class imbalance better
    than standard accuracy.
    
    Formula: (Sensitivity + Specificity) / 2
    
    Ranges from 0 to 1, where 0.5 = random guessing
    """
    
    def __init__(self, name: str = "balanced_accuracy", **kwargs):
        super().__init__(name=name, **kwargs)
        # Reuse sensitivity and specificity metrics
        self.sensitivity_metric = Sensitivity(positive_class_index=1)
        self.specificity_metric = Specificity(negative_class_index=0)
    
    def update_state(self, y_true, y_pred, sample_weight=None):
        self.sensitivity_metric.update_state(y_true, y_pred, sample_weight)
        self.specificity_metric.update_state(y_true, y_pred, sample_weight)
    
    def result(self):
        sens = self.sensitivity_metric.result()
        spec = self.specificity_metric.result()
        return (sens + spec) / 2.0
    
    def reset_state(self):
        self.sensitivity_metric.reset_state()
        self.specificity_metric.reset_state()


@register_keras_serializable(package="CustomMetrics")
class F1Score(keras.metrics.Metric):
    """
    F1 Score (Harmonic mean of Precision and Recall)
    
    Formula: 2 * (Precision * Recall) / (Precision + Recall)
    
    Balances precision and recall, useful for imbalanced datasets.
    """
    
    def __init__(self, positive_class_index: int = 1, name: str = "f1_score", **kwargs):
        super().__init__(name=name, **kwargs)
        self.positive_class_index = positive_class_index
        self.true_positives = self.add_weight(name="tp", initializer="zeros")
        self.false_positives = self.add_weight(name="fp", initializer="zeros")
        self.false_negatives = self.add_weight(name="fn", initializer="zeros")
    
    def update_state(self, y_true, y_pred, sample_weight=None):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)
        
        y_true_pos = y_true[:, self.positive_class_index]
        y_pred_pos = y_pred[:, self.positive_class_index]
        y_pred_binary = tf.cast(y_pred_pos >= 0.5, tf.float32)
        
        tp = tf.reduce_sum(y_true_pos * y_pred_binary)
        fp = tf.reduce_sum((1.0 - y_true_pos) * y_pred_binary)
        fn = tf.reduce_sum(y_true_pos * (1.0 - y_pred_binary))
        
        self.true_positives.assign_add(tp)
        self.false_positives.assign_add(fp)
        self.false_negatives.assign_add(fn)
    
    def result(self):
        epsilon = tf.keras.backend.epsilon()
        precision = self.true_positives / (self.true_positives + self.false_positives + epsilon)
        recall = self.true_positives / (self.true_positives + self.false_negatives + epsilon)
        return 2 * (precision * recall) / (precision + recall + epsilon)
    
    def reset_state(self):
        self.true_positives.assign(0.0)
        self.false_positives.assign(0.0)
        self.false_negatives.assign(0.0)
    
    def get_config(self):
        config = super().get_config()
        config.update({"positive_class_index": self.positive_class_index})
        return config


# ============================================
# HELPER FUNCTIONS
# ============================================

def get_medical_metrics(positive_class_index: int = 1) -> list:
    """
    Get standard set of metrics for medical binary classification.
    
    Returns:
        List of metric instances ready for model.compile()
    
    Example:
        >>> metrics = get_medical_metrics(positive_class_index=1)
        >>> model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=metrics)
    """
    return [
        'accuracy',  # Standard accuracy
        Sensitivity(positive_class_index=positive_class_index),
        Specificity(negative_class_index=0 if positive_class_index == 1 else 1),
        BalancedAccuracy(),
        F1Score(positive_class_index=positive_class_index),
        keras.metrics.AUC(name='auc', curve='ROC'),
        keras.metrics.Precision(name='precision'),
        keras.metrics.Recall(name='recall')
    ]


def print_evaluation_report(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    threshold: float = 0.5,
    class_names: list = None
) -> dict:
    """
    Generate comprehensive evaluation report.
    
    Args:
        y_true: True labels (one-hot encoded or class indices)
        y_pred_proba: Predicted probabilities
        threshold: Classification threshold (default: 0.5)
        class_names: List of class names for display
    
    Returns:
        Dictionary of all metrics
    """
    # Convert to class indices if one-hot encoded
    if y_true.ndim > 1:
        y_true_idx = np.argmax(y_true, axis=1)
    else:
        y_true_idx = y_true
    
    # Get predicted classes
    if y_pred_proba.ndim > 1:
        y_pred_idx = np.argmax(y_pred_proba, axis=1)
        y_pred_pos_proba = y_pred_proba[:, 1] if y_pred_proba.shape[1] == 2 else None
    else:
        y_pred_idx = (y_pred_proba >= threshold).astype(int)
        y_pred_pos_proba = y_pred_proba
    
    # Calculate confusion matrix
    from sklearn.metrics import confusion_matrix as sklearn_cm
    cm = sklearn_cm(y_true_idx, y_pred_idx)
    
    # Binary classification metrics
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        
        # Calculate metrics
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        accuracy = (tp + tn) / (tp + tn + fp + fn)
        balanced_acc = (sensitivity + specificity) / 2
        f1 = 2 * (precision * sensitivity) / (precision + sensitivity) if (precision + sensitivity) > 0 else 0
        
        # AUC if probabilities available
        if y_pred_pos_proba is not None:
            from sklearn.metrics import roc_auc_score
            try:
                auc = roc_auc_score(y_true_idx, y_pred_pos_proba)
            except:
                auc = None
        else:
            auc = None
        
        # Print report
        print("\n" + "="*70)
        print("EVALUATION REPORT")
        print("="*70)
        
        if class_names:
            print(f"Negative class: {class_names[0]}")
            print(f"Positive class: {class_names[1]}")
        
        print(f"\nConfusion Matrix:")
        print(f"                Predicted Negative  Predicted Positive")
        print(f"Actual Negative         {tn:6d}              {fp:6d}")
        print(f"Actual Positive         {fn:6d}              {tp:6d}")
        
        print(f"\n--- PRIMARY METRICS (Medical) ---")
        print(f"Sensitivity (Recall/TPR): {sensitivity:.4f}  ← Minimize false negatives")
        print(f"Specificity (TNR):        {specificity:.4f}  ← Minimize false positives")
        print(f"Balanced Accuracy:        {balanced_acc:.4f}")
        
        print(f"\n--- ADDITIONAL METRICS ---")
        print(f"Accuracy:                 {accuracy:.4f}")
        print(f"Precision (PPV):          {precision:.4f}")
        print(f"F1-Score:                 {f1:.4f}")
        if auc is not None:
            print(f"AUC-ROC:                  {auc:.4f}")
        
        print(f"\n--- ERROR ANALYSIS ---")
        print(f"False Negatives (FN):     {fn:6d}  ← Missed diagnoses (CRITICAL)")
        print(f"False Positives (FP):     {fp:6d}  ← Unnecessary treatments")
        print(f"False Negative Rate:      {fn/(tp+fn):.4f}" if (tp+fn) > 0 else "False Negative Rate: N/A")
        print(f"False Positive Rate:      {fp/(tn+fp):.4f}" if (tn+fp) > 0 else "False Positive Rate: N/A")
        
        print("="*70)
        
        return {
            'sensitivity': sensitivity,
            'specificity': specificity,
            'balanced_accuracy': balanced_acc,
            'accuracy': accuracy,
            'precision': precision,
            'f1_score': f1,
            'auc': auc,
            'tp': int(tp), 'tn': int(tn),
            'fp': int(fp), 'fn': int(fn)
        }
    
    else:
        # Multi-class metrics
        print("Multi-class evaluation not yet implemented")
        return {}


# ============================================
# USAGE EXAMPLE
# ============================================

if __name__ == "__main__":
    print("="*70)
    print("MEDICAL CLASSIFICATION METRICS")
    print("="*70)
    
    print("\nExample: Setting up metrics for model training")
    print("-"*70)
    
    print("""
    from metrics import get_medical_metrics
    
    # Get all recommended metrics
    metrics = get_medical_metrics(positive_class_index=1)
    
    # Compile model
    model.compile(
        optimizer=keras.optimizers.Adam(1e-4),
        loss='categorical_crossentropy',
        metrics=metrics
    )
    
    # Metrics tracked during training:
    # - accuracy: Standard accuracy
    # - sensitivity: True positive rate (PRIORITY for medical)
    # - specificity: True negative rate
    # - balanced_accuracy: Average of sensitivity and specificity
    # - f1_score: Harmonic mean of precision and recall
    # - auc: Area under ROC curve
    # - precision: Positive predictive value
    # - recall: Same as sensitivity
    """)
    
    print("\nExample: Generating evaluation report")
    print("-"*70)
    
    # Simulate predictions
    np.random.seed(42)
    n_samples = 100
    y_true = np.random.randint(0, 2, n_samples)
    y_pred_proba = np.random.rand(n_samples)
    
    from metrics import print_evaluation_report
    
    metrics_dict = print_evaluation_report(
        y_true=y_true,
        y_pred_proba=y_pred_proba,
        class_names=['No Ferning', 'Ferning']
    )
    
    print("\nReturned metrics dictionary:")
    print(metrics_dict)
