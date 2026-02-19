"""
BEST PRACTICES FOR MEDICAL IMBALANCED DATASETS
Complete guide for handling class imbalance in patch-based medical image classification
"""

# ==============================================================================
# 1. UNDERSTANDING YOUR IMBALANCE
# ==============================================================================

"""
CLASS IMBALANCE SEVERITY LEVELS:

Mild (< 3:1)
- Use: Standard class weights
- Loss: WeightedCategoricalCrossentropy
- Monitoring: Accuracy + F1

Moderate (3:1 to 10:1)
- Use: Balanced weights + focal loss
- Loss: FocalLoss (gamma=2.0)
- Monitoring: Sensitivity + Specificity

Severe (> 10:1)  ← YOUR CASE (3838:459 = 8.4:1)
- Use: Medical weights + focal loss + augmentation
- Loss: FocalLoss (gamma=2.5-3.0)
- Monitoring: Sensitivity (PRIMARY) + Balanced Accuracy
"""

# ==============================================================================
# 2. CLASS WEIGHT STRATEGIES
# ==============================================================================

"""
WHEN TO USE EACH STRATEGY:

1. SKLEARN BALANCED WEIGHTS (compute_balanced_weights)
   Formula: n_samples / (n_classes * n_samples_per_class)
   Use when: Standard approach, works for most cases
   
   from imbalance import compute_balanced_weights
   weights = compute_balanced_weights(y_train, strategy="sklearn")

2. MEDICAL WEIGHTS (compute_medical_weights)
   Formula: Balanced weights × sensitivity_boost
   Use when: False negatives are clinically costly (YOUR CASE)
   
   from imbalance import compute_medical_weights
   weights = compute_medical_weights(
       y_train,
       positive_class=1,
       sensitivity_weight=1.5  # 50% boost to positive class
   )

3. EFFECTIVE SAMPLES (compute_balanced_weights)
   Formula: 1 / ((1 - β^n) / (1 - β))
   Use when: Extreme imbalance, many easy examples
   
   weights = compute_balanced_weights(y_train, strategy="effective_samples")

RECOMMENDATION FOR YOUR DATASET:
Use medical_weights with sensitivity_weight=1.5 for Stage 1
This ensures you catch 95%+ of ferning cases (minimize false negatives)
"""

# ==============================================================================
# 3. LOSS FUNCTION SELECTION
# ==============================================================================

"""
LOSS FUNCTION DECISION TREE:

Is your dataset severely imbalanced (>5:1)?
├─ YES → Use FocalLoss
│   ├─ Imbalance 5-10:1 → gamma=2.0
│   └─ Imbalance >10:1  → gamma=2.5-3.0
│
└─ NO → Is this medical classification?
    ├─ YES → WeightedCategoricalCrossentropy OR
    │        SensitivitySpecificityLoss (beta=0.7)
    │
    └─ NO → Standard categorical_crossentropy with class_weights

YOUR DATASET (8.4:1 imbalance, medical):
✓ FocalLoss(alpha=[4.18, 0.5], gamma=2.5, label_smoothing=0.05)

WHY FOCAL LOSS?
1. Down-weights easy examples (well-classified patches)
2. Focuses on hard negatives (misclassified minority class)
3. Alpha handles class imbalance
4. Gamma controls hard example focus

FORMULA:
FL(p_t) = -α_t × (1 - p_t)^γ × log(p_t)

where p_t = probability of correct class
"""

# ==============================================================================
# 4. METRICS FOR MEDICAL CLASSIFICATION
# ==============================================================================

"""
ESSENTIAL METRICS FOR MEDICAL IMBALANCED DATA:

1. SENSITIVITY (Recall/TPR) ← PRIMARY METRIC
   Formula: TP / (TP + FN)
   Goal: Maximize (catch all positive cases)
   Target: >95% for screening tests
   
   Why important: False negatives = missed diagnoses = patient harm

2. SPECIFICITY (TNR)
   Formula: TN / (TN + FP)
   Goal: Reasonable level (>70-80%)
   Target: Balance with sensitivity
   
   Why important: False positives = unnecessary treatments/anxiety

3. BALANCED ACCURACY
   Formula: (Sensitivity + Specificity) / 2
   Goal: Overall balanced performance
   Target: >85%
   
   Why important: Single metric that handles imbalance

4. AUC-ROC
   Formula: Area under ROC curve
   Goal: Threshold-independent performance
   Target: >0.90 excellent, >0.95 outstanding
   
   Why important: Evaluates model across all thresholds

5. F1-SCORE
   Formula: 2 × (Precision × Recall) / (Precision + Recall)
   Goal: Balance precision and recall
   Target: >0.90
   
   Why important: Harmonic mean, good for imbalanced data

AVOID RELYING ON:
× Accuracy alone (misleading with imbalance)
  - 90% accuracy with 10% minority = always predict majority!
× Precision alone (doesn't show false negatives)

USE THIS SETUP:
from metrics import get_medical_metrics

metrics = get_medical_metrics(positive_class_index=1)
model.compile(
    optimizer='adam',
    loss=focal_loss,
    metrics=metrics
)
"""

# ==============================================================================
# 5. HANDLING SPECIFICITY COLLAPSE
# ==============================================================================

"""
SPECIFICITY COLLAPSE: When specificity → 0 (all predictions = positive class)

CAUSES:
1. Extreme class weights (positive class weight too high)
2. Loss function too focused on sensitivity
3. Insufficient negative class samples in validation fold
4. Model memorization due to small dataset

SOLUTIONS:

1. CAP CLASS WEIGHTS
   from imbalance import compute_medical_weights
   weights = compute_medical_weights(
       y_train,
       sensitivity_weight=1.5,  # Not too high
       min_weight=0.5,          # Floor
       max_weight=5.0           # Ceiling ← IMPORTANT
   )

2. USE FOCAL LOSS INSTEAD OF EXTREME WEIGHTS
   # Instead of weight_pos = 10.0
   loss = FocalLoss(alpha=[1.0, 2.0], gamma=2.5)  # More balanced

3. MONITOR BOTH METRICS
   callbacks = [
       ModelCheckpoint(
           monitor='val_sensitivity',  # Primary
           ...
       ),
       EarlyStopping(
           monitor='val_balanced_accuracy',  # Catches collapse
           patience=10
       )
   ]

4. ENSURE STRATIFIED SPLITS
   # Make sure each fold has both classes
   from sklearn.model_selection import StratifiedKFold
   
5. USE LABEL SMOOTHING
   loss = FocalLoss(
       alpha=alpha,
       gamma=2.5,
       label_smoothing=0.05  # Prevents overconfidence
   )

YOUR CASE:
Your Fold 1 results show NO collapse:
✓ Sensitivity: 95.41%
✓ Specificity: 78.67%
Both metrics are healthy! Continue with current approach.
"""

# ==============================================================================
# 6. CROSS-VALIDATION BEST PRACTICES
# ==============================================================================

"""
STABLE CROSS-VALIDATION FOR SMALL MEDICAL DATASETS:

1. USE IMAGE-LEVEL SPLITS (not patch-level)
   ✓ Prevents data leakage
   ✓ Tests generalization to new patients
   ✓ You're already doing this correctly!

2. STRATIFIED SPLITTING
   from sklearn.model_selection import StratifiedKFold
   skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
   
   Ensures each fold has similar class distribution

3. CONSISTENT PREPROCESSING
   - Use same preprocessing for all folds
   - Set random seeds for reproducibility
   - Document preprocessing pipeline

4. SAVE EVERYTHING
   - Model weights per fold
   - Training history
   - Predictions
   - Metrics
   
   output/
   ├── fold1/
   │   ├── best_model.h5
   │   ├── history.csv
   │   ├── predictions.csv
   │   └── metrics.json
   ├── fold2/
   ...

5. AGGREGATE CAREFULLY
   # Mean ± Std across folds
   results = pd.DataFrame(all_fold_results)
   print(f"Sensitivity: {results['sensitivity'].mean():.3f} ± {results['sensitivity'].std():.3f}")

6. STATISTICAL TESTING
   from scipy.stats import ttest_rel
   
   # Compare two models across folds
   t_stat, p_value = ttest_rel(model1_sens, model2_sens)
   if p_value < 0.05:
       print("Significant difference!")
"""

# ==============================================================================
# 7. AUGMENTATION STRATEGIES
# ==============================================================================

"""
AUGMENTATION FOR MEDICAL MICROSCOPY:

SAFE AUGMENTATIONS (preserve diagnostic features):
✓ Rotation (any angle) - microscope slide can be oriented any way
✓ Horizontal/Vertical flip - no preferred orientation
✓ Brightness (±15-20%) - illumination varies
✓ Contrast (±10-15%) - staining varies
✓ Zoom (90-110%) - focal depth varies
✓ Gaussian noise (low σ) - sensor noise

UNSAFE AUGMENTATIONS (may alter diagnosis):
× Color jittering (large) - changes crystal appearance
× Elastic deformation - changes crystal structure
× Cutout/Erasing - removes diagnostic features
× Strong blur - obscures crystal edges

YOUR CURRENT AUGMENTATION:
✓ Rotation ±90°
✓ Horizontal/vertical flip
✓ Brightness ±15%
✓ Zoom 90-110%

This is appropriate! Keep it.

ADDITIONAL CONSIDERATIONS:
1. Apply augmentation only to TRAINING set
2. Use class-aware augmentation (more for minority class)
3. Validate that augmented samples look realistic
4. Don't over-augment (diminishing returns after 5-10×)
"""

# ==============================================================================
# 8. MONITORING TRAINING
# ==============================================================================

"""
WHAT TO WATCH DURING TRAINING:

1. LOSS CURVES
   ✓ Training loss should decrease smoothly
   ✓ Validation loss should decrease (may plateau)
   ✗ Large gap = overfitting
   ✗ Both increasing = learning rate too high

2. SENSITIVITY CURVE
   ✓ Should increase and stabilize >90%
   ✗ Oscillating = unstable training
   ✗ Stuck at 100% = model memorizing training set

3. SPECIFICITY CURVE
   ✓ Should be reasonable (>70%)
   ✗ Dropping to 0 = COLLAPSE (see section 5)
   ✗ At 100% = model predicting all negative

4. BALANCED ACCURACY
   ✓ Good overall indicator
   ✓ Should be mean of sensitivity and specificity

EARLY STOPPING STRATEGY:
callbacks = [
    EarlyStopping(
        monitor='val_sensitivity',  # Primary metric
        patience=10,                # Wait 10 epochs
        mode='max',
        restore_best_weights=True
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,                 # Halve LR
        patience=5,
        min_lr=1e-7
    )
]
"""

# ==============================================================================
# 9. INTEGRATION WITH YOUR EXISTING CODE
# ==============================================================================

"""
QUICK INTEGRATION GUIDE:

STEP 1: Add the new modules to your project
project/
├── train.py              ← Your existing training script
├── imbalance.py          ← NEW
├── losses.py             ← NEW
├── metrics.py            ← NEW
└── train_improved.py     ← NEW (example usage)

STEP 2: Minimal changes to existing train.py

# At top of file:
from imbalance import compute_medical_weights, analyze_class_distribution
from losses import FocalLoss
from metrics import get_medical_metrics

# Before training:
# 1. Analyze distribution
analyze_class_distribution(y_train, ['No Ferning', 'Ferning'])

# 2. Compute weights
class_weights = compute_medical_weights(y_train, sensitivity_weight=1.5)

# 3. Create loss
alpha = [class_weights[0], class_weights[1]]
loss_fn = FocalLoss(alpha=alpha, gamma=2.5)

# 4. Get metrics
metrics = get_medical_metrics(positive_class_index=1)

# 5. Compile
model.compile(
    optimizer=keras.optimizers.Adam(1e-4),
    loss=loss_fn,  # ← Changed from 'categorical_crossentropy'
    metrics=metrics  # ← Changed from ['accuracy']
)

# 6. Remove class_weight from fit() if using focal loss
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=50,
    callbacks=callbacks
    # NO class_weight parameter needed!
)

THAT'S IT! Minimal changes, maximum impact.
"""

# ==============================================================================
# 10. DEBUGGING CHECKLIST
# ==============================================================================

"""
IF YOUR MODEL ISN'T IMPROVING:

□ Check class distribution
  → analyze_class_distribution(y_train)
  → Ensure both classes present in train & val

□ Verify class weights make sense
  → Minority class should have higher weight
  → But not extreme (max_weight=5.0)

□ Check loss function
  → Is it decreasing?
  → Are there NaN values?

□ Monitor sensitivity AND specificity
  → Both should be >50% (better than random)
  → If one is 0%, you have collapse

□ Verify data pipeline
  → Load one batch and visualize
  → Check labels are correct
  → Ensure preprocessing is consistent

□ Check learning rate
  → Too high → unstable (loss oscillates)
  → Too low → slow (no progress)
  → Start with 1e-4, use ReduceLROnPlateau

□ Verify no data leakage
  → Same patient patches only in train OR val, not both
  → You're using image-level splits ✓

□ Check for overfitting
  → Train metrics >> Val metrics
  → Solution: More dropout, more augmentation

□ Try simpler first
  → Before focal loss, try weighted CE
  → Before custom metrics, use standard recall/precision
  → Add complexity only if needed
"""

# ==============================================================================
# 11. YOUR SPECIFIC RECOMMENDATIONS
# ==============================================================================

"""
FOR YOUR STAGE 1 (FERNING DETECTION):

CURRENT STATUS:
✓ Fold 1 results are excellent (95.41% sensitivity, 78.67% specificity)
✓ No specificity collapse
✓ Balanced accuracy: ~87%
✓ Using image-level splits (no leakage)

RECOMMENDED APPROACH:

1. USE THESE SETTINGS:
   from imbalance import compute_medical_weights
   from losses import FocalLoss
   from metrics import get_medical_metrics
   
   # Compute weights
   weights = compute_medical_weights(
       y_train,
       positive_class=1,
       sensitivity_weight=1.5,
       max_weight=5.0
   )
   
   # Focal loss
   alpha = [weights[0], weights[1]]
   loss_fn = FocalLoss(alpha=alpha, gamma=2.5, label_smoothing=0.05)
   
   # Medical metrics
   metrics = get_medical_metrics(positive_class_index=1)
   
   # Compile
   model.compile(
       optimizer=keras.optimizers.Adam(1e-4),
       loss=loss_fn,
       metrics=metrics
   )

2. TRAIN ON ALL 5 FOLDS
   - Your single-fold results are strong
   - Now validate across all folds
   - Use train_improved.py as template

3. EXPECTED RESULTS:
   - Sensitivity: 93-97% (target: >95%)
   - Specificity: 75-85% (target: >75%)
   - Balanced Accuracy: 85-90%
   - F1-Score: >90%
   - AUC: >0.95

4. IF RESULTS VARY ACROSS FOLDS:
   - Check fold composition (some folds may have less minority class)
   - Ensure stratification
   - May need to adjust weights per fold

5. MOVE TO STAGE 2:
   Once Stage 1 is stable (95%+ sensitivity across all folds):
   - Stage 2: Contaminated vs Pure Ferning
   - Smaller dataset, more balanced
   - Can use simpler approach (weighted CE)

6. FINAL PHASE 4:
   Physics-informed fine-tuning on best model
   - Add crystallization constraints
   - Use directional coherence loss
   - Use self-similarity loss
"""

# ==============================================================================
# 12. QUICK REFERENCE
# ==============================================================================

"""
COPY-PASTE READY CODE SNIPPETS:

# ===== SNIPPET 1: Analyze your data =====
from imbalance import analyze_class_distribution
analyze_class_distribution(y_train, ['No Ferning', 'Ferning'])

# ===== SNIPPET 2: Get optimal weights =====
from imbalance import compute_medical_weights
weights = compute_medical_weights(y_train, positive_class=1, sensitivity_weight=1.5)
print(f"Weights: {weights}")

# ===== SNIPPET 3: Setup focal loss =====
from losses import FocalLoss
alpha = [weights[0], weights[1]]
loss_fn = FocalLoss(alpha=alpha, gamma=2.5, label_smoothing=0.05)

# ===== SNIPPET 4: Get medical metrics =====
from metrics import get_medical_metrics
metrics = get_medical_metrics(positive_class_index=1)

# ===== SNIPPET 5: Compile model =====
model.compile(
    optimizer=keras.optimizers.Adam(1e-4),
    loss=loss_fn,
    metrics=metrics
)

# ===== SNIPPET 6: Monitor training =====
callbacks = [
    keras.callbacks.ModelCheckpoint(
        'best_model.h5',
        monitor='val_sensitivity',  # PRIMARY
        mode='max',
        save_best_only=True
    ),
    keras.callbacks.EarlyStopping(
        monitor='val_sensitivity',
        patience=10,
        mode='max',
        restore_best_weights=True
    )
]

# ===== SNIPPET 7: Evaluate =====
from metrics import print_evaluation_report
metrics_dict = print_evaluation_report(
    y_true=y_val,
    y_pred_proba=predictions,
    class_names=['No Ferning', 'Ferning']
)
"""

print(__doc__)
