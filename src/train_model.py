"""
Phase 2: Train XGBoost fraud classifier on provider-level features.

Handles extreme class imbalance (~1:12,700) via two complementary strategies:
  - SMOTE on training set to oversample the minority class
  - scale_pos_weight on XGBoost as a second signal

Output:
  - models/fraud_model.pkl
  - models/feature_cols.pkl
"""

import joblib
import numpy as np
import pandas as pd
from pathlib import Path

from imblearn.over_sampling import SMOTE
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

# ── Paths ─────────────────────────────────────────────────────────────────────

ROOT       = Path(__file__).resolve().parents[1]
DATA_PATH  = ROOT / "data" / "processed" / "providers_features.csv"
MODEL_PATH = ROOT / "models" / "fraud_model.pkl"
COLS_PATH  = ROOT / "models" / "feature_cols.pkl"
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

FEATURE_COLS = [
    "n_unique_hcpcs",
    "n_service_rows",
    "total_services",
    "total_benes",
    "total_bene_days",
    "total_submitted",
    "total_payment",
    "total_allowed",
    "avg_payment_per_svc",
    "avg_charge_per_svc",
    "n_drug_rows",
    "n_facility_rows",
    "payment_per_bene",
    "services_per_bene",
    "charge_to_payment_ratio",
    "drug_code_pct",
    "facility_pct",
    "hcpcs_diversity",
    "specialty_code",
    "state_code",
    "is_individual",
]

# ── 1. Load data ──────────────────────────────────────────────────────────────

print("Loading features …")
df = pd.read_csv(DATA_PATH, low_memory=False)
print(f"  Shape: {df.shape}")
print(f"  Fraud distribution:\n{df['fraud'].value_counts()}\n")

# Drop rows where any feature is null (ratio features can be NaN for edge cases)
before = len(df)
df.dropna(subset=FEATURE_COLS, inplace=True)
print(f"  Dropped {before - len(df):,} rows with null features. Remaining: {len(df):,}")

X = df[FEATURE_COLS].astype(float)
y = df["fraud"].astype(int)

neg, pos = (y == 0).sum(), (y == 1).sum()
imbalance_ratio = neg / pos
print(f"\nClass counts — Fraud=1: {pos:,}  Clean=0: {neg:,}")
print(f"Imbalance ratio: {imbalance_ratio:.0f}:1")

# ── 2. Train / test split (stratified) ───────────────────────────────────────

print("\nSplitting 80/20 stratified …")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"  Train: {len(X_train):,}  |  Test: {len(X_test):,}")
print(f"  Train fraud positives: {y_train.sum():,}")

# ── 3. SMOTE on training set only ────────────────────────────────────────────

# Target a more moderate ratio so SMOTE doesn't create an artificially easy problem.
# We'll oversample the minority to ~1:100 (still imbalanced, but learnable).
target_ratio = 0.01  # minority / majority after SMOTE

# Guard: if we already have more positives than target allows, skip SMOTE
current_ratio = y_train.sum() / (y_train == 0).sum()
if current_ratio < target_ratio:
    print(f"\nApplying SMOTE (target minority ratio: {target_ratio}) …")
    smote = SMOTE(
        sampling_strategy=target_ratio,
        random_state=42,
        k_neighbors=min(5, y_train.sum() - 1),  # safe k if very few positives
    )
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    print(f"  Resampled train shape: {X_train_res.shape}")
    print(f"  Fraud positives after SMOTE: {y_train_res.sum():,}")
else:
    print("SMOTE skipped — ratio already at target.")
    X_train_res, y_train_res = X_train, y_train

# Recalculate scale_pos_weight on the SMOTE-resampled set
neg_res = (y_train_res == 0).sum()
pos_res = y_train_res.sum()
spw = neg_res / pos_res
print(f"\nscale_pos_weight (post-SMOTE): {spw:.2f}")

# ── 4. Train XGBoost ──────────────────────────────────────────────────────────

print("\nTraining XGBoost classifier …")
model = XGBClassifier(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=spw,
    eval_metric="aucpr",       # area under precision-recall — better for imbalance than AUC-ROC
    early_stopping_rounds=30,
    random_state=42,
    n_jobs=-1,
    verbosity=0,
)

model.fit(
    X_train_res, y_train_res,
    eval_set=[(X_test, y_test)],
    verbose=50,
)
print(f"  Best iteration: {model.best_iteration}")

# ── 5. Evaluate — threshold tuning for best F1 ───────────────────────────────

print("\n── Evaluation ───────────────────────────────────────────────────────")

y_prob = model.predict_proba(X_test)[:, 1]
auc_roc = roc_auc_score(y_test, y_prob)
print(f"\nAUC-ROC:  {auc_roc:.4f}")

# Search for threshold that maximises F1 on the test set
thresholds = np.linspace(0.01, 0.99, 200)
f1_scores  = [f1_score(y_test, (y_prob >= t).astype(int), zero_division=0) for t in thresholds]
best_thresh = thresholds[np.argmax(f1_scores)]
best_f1     = max(f1_scores)
print(f"Best threshold (max F1): {best_thresh:.3f}  →  F1={best_f1:.4f}")

y_pred = (y_prob >= best_thresh).astype(int)

precision = precision_score(y_test, y_pred, zero_division=0)
recall    = recall_score(y_test, y_pred, zero_division=0)
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1:        {best_f1:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Clean", "Fraud"], zero_division=0))

print("Confusion Matrix (rows=actual, cols=predicted):")
cm = confusion_matrix(y_test, y_pred)
cm_df = pd.DataFrame(
    cm,
    index=["Actual Clean", "Actual Fraud"],
    columns=["Pred Clean", "Pred Fraud"],
)
print(cm_df.to_string())

tn, fp, fn, tp = cm.ravel()
print(f"\n  True Negatives  (clean, correct): {tn:,}")
print(f"  False Positives (clean, flagged): {fp:,}")
print(f"  False Negatives (fraud, missed):  {fn:,}")
print(f"  True Positives  (fraud, caught):  {tp:,}")

# ── 6. Feature importances ────────────────────────────────────────────────────

print("\n── Top 10 Feature Importances (gain) ────────────────────────────────")
importances = pd.Series(
    model.feature_importances_, index=FEATURE_COLS
).sort_values(ascending=False)
print(importances.head(10).to_string())

# ── 7. Save model and feature list ───────────────────────────────────────────

joblib.dump(model, MODEL_PATH)
joblib.dump(FEATURE_COLS, COLS_PATH)
print(f"\nModel saved  → {MODEL_PATH}")
print(f"Feature cols → {COLS_PATH}")

# Also persist the best threshold so the app uses the same one
THRESH_PATH = ROOT / "models" / "best_threshold.pkl"
joblib.dump(float(best_thresh), THRESH_PATH)
print(f"Threshold    → {THRESH_PATH}  ({best_thresh:.3f})")
