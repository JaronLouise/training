"""
evaluation.py
Comprehensive evaluation utilities for medical classification

Provides functions for:
- Model evaluation with medical metrics
- Confusion matrix visualization
- Detailed evaluation reports
- Threshold optimization
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Optional, Dict, Tuple
from sklearn.metrics import (
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score
)

from metrics import print_evaluation_report


def evaluate_model(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    threshold: float = 0.5,
    class_names: Optional[list] = None
) -> Dict[str, float]:
    """
    Evaluate model predictions with comprehensive medical metrics.
    
    Args:
        y_true: True labels (class indices, shape: [n_samples])
        y_pred_proba: Predicted probabilities (shape: [n_samples, n_classes] or [n_samples])
        threshold: Classification threshold (default: 0.5)
        class_names: Optional class names for display
    
    Returns:
        Dictionary of metrics:
        - sensitivity, specificity, balanced_accuracy
        - accuracy, precision, f1_score, auc
        - tp, tn, fp, fn
    """
    # Handle one-hot encoded y_true
    if y_true.ndim > 1:
        y_true_idx = np.argmax(y_true, axis=1)
    else:
        y_true_idx = y_true
    
    # Handle binary vs multi-class predictions
    if y_pred_proba.ndim > 1:
        if y_pred_proba.shape[1] == 2:
            y_pred_pos_proba = y_pred_proba[:, 1]
            y_pred_idx = (y_pred_pos_proba >= threshold).astype(int)
        else:
            y_pred_idx = np.argmax(y_pred_proba, axis=1)
            y_pred_pos_proba = None
    else:
        y_pred_idx = (y_pred_proba >= threshold).astype(int)
        y_pred_pos_proba = y_pred_proba
    
    # Confusion matrix
    cm = confusion_matrix(y_true_idx, y_pred_idx)
    
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        
        # Calculate metrics
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        accuracy = (tp + tn) / (tp + tn + fp + fn)
        balanced_acc = (sensitivity + specificity) / 2.0
        f1 = 2 * (precision * sensitivity) / (precision + sensitivity) if (precision + sensitivity) > 0 else 0.0
        
        # AUC if probabilities available
        auc = None
        if y_pred_pos_proba is not None:
            try:
                auc = roc_auc_score(y_true_idx, y_pred_pos_proba)
            except:
                auc = None
        
        return {
            'sensitivity': sensitivity,
            'specificity': specificity,
            'balanced_accuracy': balanced_acc,
            'accuracy': accuracy,
            'precision': precision,
            'f1_score': f1,
            'auc': auc if auc is not None else 0.0,
            'tp': int(tp),
            'tn': int(tn),
            'fp': int(fp),
            'fn': int(fn),
            'confusion_matrix': cm
        }
    else:
        raise ValueError(f"Expected binary classification, got {cm.shape} confusion matrix")


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list,
    save_path: Optional[Path] = None,
    title: str = "Confusion Matrix"
) -> None:
    """
    Plot confusion matrix with annotations.
    
    Args:
        cm: Confusion matrix (2x2 for binary)
        class_names: List of class names
        save_path: Optional path to save figure
        title: Plot title
    """
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names
    )
    plt.title(title)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_roc_curve(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    save_path: Optional[Path] = None,
    title: str = "ROC Curve"
) -> float:
    """
    Plot ROC curve and return AUC.
    
    Args:
        y_true: True labels (class indices)
        y_pred_proba: Predicted probabilities for positive class
        save_path: Optional path to save figure
        title: Plot title
    
    Returns:
        AUC score
    """
    if y_true.ndim > 1:
        y_true = np.argmax(y_true, axis=1)
    
    if y_pred_proba.ndim > 1:
        y_pred_proba = y_pred_proba[:, 1]
    
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
    auc = roc_auc_score(y_true, y_pred_proba)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f'ROC (AUC = {auc:.4f})', linewidth=2)
    plt.plot([0, 1], [0, 1], 'k--', label='Random')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (1 - Specificity)')
    plt.ylabel('True Positive Rate (Sensitivity)')
    plt.title(title)
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()
    
    return auc


def find_optimal_threshold(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    metric: str = 'balanced_accuracy',
    min_sensitivity: Optional[float] = None
) -> Tuple[float, Dict[str, float]]:
    """
    Find optimal classification threshold.
    
    Args:
        y_true: True labels (class indices)
        y_pred_proba: Predicted probabilities for positive class
        metric: Metric to optimize ('balanced_accuracy', 'f1_score', 'youden')
        min_sensitivity: Minimum required sensitivity (constraint)
    
    Returns:
        Tuple of (optimal_threshold, metrics_dict)
    """
    if y_true.ndim > 1:
        y_true = np.argmax(y_true, axis=1)
    
    if y_pred_proba.ndim > 1:
        y_pred_proba = y_pred_proba[:, 1]
    
    # Get precision-recall curve
    precision, recall, thresholds = precision_recall_curve(y_true, y_pred_proba)
    
    best_threshold = 0.5
    best_score = 0.0
    best_metrics = {}
    
    # Evaluate each threshold
    for threshold in np.arange(0.1, 0.9, 0.01):
        y_pred = (y_pred_proba >= threshold).astype(int)
        metrics = evaluate_model(y_true, y_pred, threshold=threshold)
        
        # Check sensitivity constraint
        if min_sensitivity and metrics['sensitivity'] < min_sensitivity:
            continue
        
        # Select metric to optimize
        if metric == 'balanced_accuracy':
            score = metrics['balanced_accuracy']
        elif metric == 'f1_score':
            score = metrics['f1_score']
        elif metric == 'youden':
            score = metrics['sensitivity'] + metrics['specificity'] - 1.0
        else:
            score = metrics['balanced_accuracy']
        
        if score > best_score:
            best_score = score
            best_threshold = threshold
            best_metrics = metrics
    
    return best_threshold, best_metrics


def generate_evaluation_report(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    threshold: float = 0.5,
    class_names: Optional[list] = None,
    save_dir: Optional[Path] = None,
    prefix: str = ""
) -> Dict[str, float]:
    """
    Generate comprehensive evaluation report with plots.
    
    Args:
        y_true: True labels
        y_pred_proba: Predicted probabilities
        threshold: Classification threshold
        class_names: Class names for display
        save_dir: Directory to save plots
        prefix: Prefix for saved files
    
    Returns:
        Dictionary of metrics
    """
    # Evaluate model
    metrics = evaluate_model(y_true, y_pred_proba, threshold, class_names)
    
    # Print report
    if y_pred_proba.ndim > 1:
        y_pred_proba_flat = y_pred_proba[:, 1]
    else:
        y_pred_proba_flat = y_pred_proba
    
    if y_true.ndim > 1:
        y_true_flat = np.argmax(y_true, axis=1)
    else:
        y_true_flat = y_true
    
    print_evaluation_report(
        y_true_flat,
        y_pred_proba_flat,
        threshold=threshold,
        class_names=class_names
    )
    
    # Plot confusion matrix
    if save_dir:
        cm_path = save_dir / f"{prefix}confusion_matrix.png"
        plot_confusion_matrix(
            metrics['confusion_matrix'],
            class_names or ['No Ferning', 'Ferning'],
            save_path=cm_path,
            title=f"{prefix}Confusion Matrix"
        )
        
        # Plot ROC curve
        roc_path = save_dir / f"{prefix}roc_curve.png"
        plot_roc_curve(
            y_true_flat,
            y_pred_proba_flat,
            save_path=roc_path,
            title=f"{prefix}ROC Curve"
        )
    
    return metrics
