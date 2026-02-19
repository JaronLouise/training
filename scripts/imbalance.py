"""
imbalance.py
Advanced class imbalance handling for medical image classification

Provides multiple strategies for computing class weights, with special
attention to minority class protection in medical datasets where false
negatives (missed diagnoses) are clinically critical.
"""

from __future__ import annotations

import numpy as np
from typing import Dict, Optional, Literal
from sklearn.utils.class_weight import compute_class_weight


def compute_balanced_weights(
    y: np.ndarray,
    strategy: Literal["sklearn", "inverse_freq", "effective_samples"] = "sklearn"
) -> Dict[int, float]:
    """
    Compute class weights using various strategies.
    
    Args:
        y: Array of labels (shape: [n_samples])
        strategy: Weight computation strategy
            - "sklearn": Standard sklearn balanced weights
            - "inverse_freq": 1 / frequency
            - "effective_samples": Uses effective number of samples
    
    Returns:
        Dictionary mapping class indices to weights
    
    Example:
        >>> y = np.array([0, 0, 0, 0, 1, 1])  # Imbalanced: 4:2
        >>> weights = compute_balanced_weights(y, strategy="sklearn")
        >>> print(weights)  # {0: 0.75, 1: 1.5}
    """
    classes = np.unique(y)
    
    if strategy == "sklearn":
        # Standard sklearn balanced weights: n_samples / (n_classes * n_samples_class)
        weights = compute_class_weight(
            class_weight='balanced',
            classes=classes,
            y=y
        )
        return dict(zip(classes, weights))
    
    elif strategy == "inverse_freq":
        # Simple inverse frequency: total / count_per_class
        total = len(y)
        weights = {}
        for cls in classes:
            count = np.sum(y == cls)
            weights[cls] = total / count
        # Normalize so sum = n_classes
        weight_sum = sum(weights.values())
        n_classes = len(classes)
        return {cls: (w / weight_sum) * n_classes for cls, w in weights.items()}
    
    elif strategy == "effective_samples":
        # Effective number of samples (Cui et al., 2019)
        # Reduces influence of easy samples, focuses on hard ones
        beta = 0.9999  # Commonly used value
        weights = {}
        for cls in classes:
            n = np.sum(y == cls)
            effective_num = (1 - beta ** n) / (1 - beta)
            weights[cls] = 1.0 / effective_num
        # Normalize
        weight_sum = sum(weights.values())
        n_classes = len(classes)
        return {cls: (w / weight_sum) * n_classes for cls, w in weights.items()}
    
    else:
        raise ValueError(f"Unknown strategy: {strategy}")


def compute_medical_weights(
    y: np.ndarray,
    positive_class: int = 1,
    sensitivity_weight: float = 1.5,
    min_weight: float = 0.5,
    max_weight: float = 5.0
) -> Dict[int, float]:
    """
    Compute class weights optimized for medical classification.
    
    In medical settings, we often prioritize sensitivity (recall) over
    specificity to minimize false negatives (missed diagnoses). This
    function applies extra weight to the positive (disease) class.
    
    Args:
        y: Array of labels
        positive_class: Class representing positive diagnosis (default: 1)
        sensitivity_weight: Multiplier for positive class weight (default: 1.5)
        min_weight: Minimum allowed weight (prevents extreme values)
        max_weight: Maximum allowed weight (prevents extreme values)
    
    Returns:
        Dictionary of class weights with boosted positive class
    
    Example:
        >>> y = np.array([0]*100 + [1]*10)  # 10:1 imbalance
        >>> weights = compute_medical_weights(y, sensitivity_weight=2.0)
        # Positive class gets 2× boost beyond balanced weight
    """
    # Start with balanced weights
    base_weights = compute_balanced_weights(y, strategy="sklearn")
    
    # Apply sensitivity boost to positive class
    medical_weights = {}
    for cls, weight in base_weights.items():
        if cls == positive_class:
            boosted = weight * sensitivity_weight
            # Clip to reasonable range
            medical_weights[cls] = np.clip(boosted, min_weight, max_weight)
        else:
            medical_weights[cls] = np.clip(weight, min_weight, max_weight)
    
    return medical_weights


def compute_focal_alpha(
    y: np.ndarray,
    smoothing: float = 0.1
) -> np.ndarray:
    """
    Compute alpha values for focal loss.
    
    Focal loss uses alpha to balance classes and gamma to focus on hard examples.
    This computes alpha as the inverse class frequency with smoothing.
    
    Args:
        y: Array of labels
        smoothing: Smoothing factor to prevent extreme alphas (default: 0.1)
    
    Returns:
        Array of alpha values per class (shape: [n_classes])
    
    Example:
        >>> y = np.array([0]*80 + [1]*20)  # 80:20 split
        >>> alpha = compute_focal_alpha(y)
        >>> print(alpha)  # [0.2, 0.8] (inverse of frequencies)
    """
    classes = np.unique(y)
    n_classes = len(classes)
    
    # Compute frequencies
    freqs = np.array([np.sum(y == cls) / len(y) for cls in classes])
    
    # Inverse frequency with smoothing
    alpha = (1 - freqs + smoothing) / (freqs + smoothing)
    
    # Normalize to sum to n_classes
    alpha = alpha / alpha.sum() * n_classes
    
    return alpha


def get_sample_weights(
    y: np.ndarray,
    class_weights: Dict[int, float]
) -> np.ndarray:
    """
    Convert class weights to per-sample weights.
    
    Args:
        y: Array of labels (shape: [n_samples])
        class_weights: Dictionary mapping class indices to weights
    
    Returns:
        Array of sample weights (shape: [n_samples])
    
    Example:
        >>> y = np.array([0, 1, 0, 1])
        >>> class_weights = {0: 1.0, 1: 2.0}
        >>> sample_weights = get_sample_weights(y, class_weights)
        >>> print(sample_weights)  # [1.0, 2.0, 1.0, 2.0]
    """
    return np.array([class_weights[cls] for cls in y])


def analyze_class_distribution(y: np.ndarray, class_names: Optional[list] = None) -> None:
    """
    Print detailed analysis of class distribution.
    
    Args:
        y: Array of labels
        class_names: Optional list of human-readable class names
    
    Example:
        >>> y = np.array([0]*100 + [1]*20 + [2]*5)
        >>> analyze_class_distribution(y, ['Negative', 'Positive', 'Ambiguous'])
    """
    classes, counts = np.unique(y, return_counts=True)
    total = len(y)
    
    print("\n" + "="*60)
    print("CLASS DISTRIBUTION ANALYSIS")
    print("="*60)
    print(f"Total samples: {total}")
    print(f"Number of classes: {len(classes)}")
    print()
    
    for i, (cls, count) in enumerate(zip(classes, counts)):
        label = class_names[i] if class_names else f"Class {cls}"
        pct = (count / total) * 100
        print(f"{label:20s}: {count:6d} samples ({pct:5.2f}%)")
    
    # Imbalance ratio
    max_count = counts.max()
    min_count = counts.min()
    imbalance_ratio = max_count / min_count
    
    print()
    print(f"Imbalance ratio (max/min): {imbalance_ratio:.2f}:1")
    
    if imbalance_ratio > 10:
        print("⚠ WARNING: Severe class imbalance detected (>10:1)")
        print("  Recommendation: Use focal loss + medical weights")
    elif imbalance_ratio > 3:
        print("⚠ Moderate class imbalance detected (>3:1)")
        print("  Recommendation: Use class weights or focal loss")
    else:
        print("✓ Classes relatively balanced")
    
    print("="*60)


# ============================================
# RECOMMENDED STRATEGIES FOR YOUR DATASET
# ============================================

def get_recommended_weights(
    y_train: np.ndarray,
    use_case: Literal["medical_binary", "medical_multiclass", "general"] = "medical_binary"
) -> Dict[int, float]:
    """
    Get recommended class weights based on your use case.
    
    For your PROM classification (Stage 1: Ferning vs No Ferning):
    - Use medical_binary with sensitivity boost
    - Minimizes false negatives (missed PROM diagnoses)
    
    Args:
        y_train: Training labels
        use_case: Type of classification task
    
    Returns:
        Dictionary of optimized class weights
    """
    if use_case == "medical_binary":
        # Binary medical classification (e.g., disease vs healthy)
        # Boost sensitivity to catch all positive cases
        return compute_medical_weights(
            y_train,
            positive_class=1,
            sensitivity_weight=1.5,  # 50% boost to positive class
            min_weight=0.5,
            max_weight=5.0
        )
    
    elif use_case == "medical_multiclass":
        # Multi-class medical (e.g., Stage 2: Pure vs Contaminated)
        # Use effective samples for better minority class learning
        return compute_balanced_weights(y_train, strategy="effective_samples")
    
    else:
        # General balanced weights
        return compute_balanced_weights(y_train, strategy="sklearn")


# ============================================
# USAGE EXAMPLE
# ============================================

if __name__ == "__main__":
    # Example: Your Stage 1 data (Ferning vs No Ferning)
    print("\nExample: Stage 1 PROM Classification")
    print("="*60)
    
    # Simulated data (your actual split: 3838 ferning, 459 no ferning)
    y_train = np.array([1]*3838 + [0]*459)
    
    # Analyze distribution
    analyze_class_distribution(y_train, class_names=['No Ferning', 'Ferning'])
    
    # Get recommended weights
    weights = get_recommended_weights(y_train, use_case="medical_binary")
    
    print("\n--- RECOMMENDED CLASS WEIGHTS ---")
    print(f"No Ferning (0): {weights[0]:.4f}")
    print(f"Ferning (1):    {weights[1]:.4f}")
    print(f"Sensitivity boost: {weights[1] / weights[0]:.2f}×")
    
    # Compare strategies
    print("\n--- WEIGHT COMPARISON ---")
    for strategy in ["sklearn", "inverse_freq", "effective_samples"]:
        w = compute_balanced_weights(y_train, strategy=strategy)
        print(f"{strategy:20s}: NF={w[0]:.3f}, F={w[1]:.3f}")
