"""
Phase 2 (revised): Unsupervised anomaly detection with Isolation Forest.

Isolation Forest scores every provider on how anomalous their billing patterns
are relative to the full population — no fraud labels required for training.
The 95 known OIG exclusions are used only for post-hoc evaluation.

Output:
  - models/anomaly_model.pkl
  - models/scaler.pkl
  - data/processed/providers_scored.csv  (full dataset + anomaly_score + risk_tier)
"""

import joblib
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

# ── Paths ─────────────────────────────────────────────────────────────────────

ROOT        = Path(__file__).resolve().parents[1]
DATA_PATH   = ROOT / "data" / "processed" / "providers_features.csv"
SCORED_PATH = ROOT / "data" / "processed" / "providers_scored.csv"
MODEL_PATH  = ROOT / "models" / "anomaly_model.pkl"
SCALER_PATH = ROOT / "models" / "scaler.pkl"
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

print("Loading providers_features.csv …")
df = pd.read_csv(DATA_PATH, low_memory=False)
print(f"  Total providers: {len(df):,}")
print(f"  Known OIG fraud labels: {df['fraud'].sum():,}")

before = len(df)
df.dropna(subset=FEATURE_COLS, inplace=True)
print(f"  Dropped {before - len(df):,} rows with nulls. Remaining: {len(df):,}")

X = df[FEATURE_COLS].astype(float).values

# ── 2. Scale features ─────────────────────────────────────────────────────────

print("\nFitting StandardScaler …")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ── 3. Train Isolation Forest ─────────────────────────────────────────────────

print("Training Isolation Forest (contamination=0.01) …")
iso = IsolationForest(
    n_estimators=300,
    contamination=0.01,    # expect ~1% of providers to be anomalous
    max_samples="auto",    # 256 samples per tree — fast and effective
    random_state=42,
    n_jobs=-1,
)
iso.fit(X_scaled)
print("  Done.")

# ── 4. Score every provider ───────────────────────────────────────────────────

print("\nScoring all providers …")

# decision_function returns the anomaly score: more negative = more anomalous.
# We flip and normalise to [0, 1] so that higher = more suspicious.
raw_scores = iso.decision_function(X_scaled)          # range roughly -0.5 … +0.5
anomaly_score = 1 - (raw_scores - raw_scores.min()) / (raw_scores.max() - raw_scores.min())

df["anomaly_score"] = anomaly_score

# ── 5. Assign risk tiers ──────────────────────────────────────────────────────

p99 = np.percentile(anomaly_score, 99)   # top 1%
p90 = np.percentile(anomaly_score, 90)   # top 10%

def assign_tier(score):
    if score >= p99:
        return "High"
    elif score >= p90:
        return "Medium"
    return "Low"

df["risk_tier"] = df["anomaly_score"].apply(assign_tier)

tier_counts = df["risk_tier"].value_counts()
print(f"\n  Risk tier distribution:")
print(f"    High   (top  1%): {tier_counts.get('High', 0):,}")
print(f"    Medium (top 10%): {tier_counts.get('Medium', 0):,}")
print(f"    Low   (rest):     {tier_counts.get('Low', 0):,}")
print(f"\n  Score thresholds — High ≥ {p99:.4f}  |  Medium ≥ {p90:.4f}")

# ── 6. Evaluate against OIG ground truth ─────────────────────────────────────

print("\n── Evaluation against 95 known OIG fraud providers ──────────────────")

known_fraud = df[df["fraud"] == 1].copy()
n_fraud = len(known_fraud)
print(f"  Known fraud providers present after null-drop: {n_fraud:,}")

if n_fraud > 0:
    fraud_scores = known_fraud["anomaly_score"].values
    all_scores   = df["anomaly_score"].values

    for pct in [1, 5, 10]:
        threshold  = np.percentile(all_scores, 100 - pct)
        caught     = (fraud_scores >= threshold).sum()
        recall_pct = caught / n_fraud * 100
        print(f"  Top {pct:2d}% threshold ({threshold:.4f}) → catches {caught}/{n_fraud} fraud = {recall_pct:.1f}% recall")
else:
    print("  No OIG fraud providers found after null-drop — skipping recall eval.")

# ── 7. Top 20 most anomalous providers ───────────────────────────────────────

print("\n── Top 20 Most Anomalous Providers ──────────────────────────────────")

display_cols = ["npi", "specialty", "state", "anomaly_score", "risk_tier", "fraud",
                "total_payment", "total_services", "charge_to_payment_ratio",
                "n_unique_hcpcs", "payment_per_bene"]
available = [c for c in display_cols if c in df.columns]

top20 = df.nlargest(20, "anomaly_score")[available].copy()
top20["anomaly_score"]          = top20["anomaly_score"].round(4)
top20["charge_to_payment_ratio"] = top20["charge_to_payment_ratio"].round(2) if "charge_to_payment_ratio" in top20.columns else None
top20["payment_per_bene"]       = top20["payment_per_bene"].round(2) if "payment_per_bene" in top20.columns else None
top20["oig_excluded"]           = top20["fraud"].map({1: "YES ✓", 0: "no"})
top20.drop(columns=["fraud"], inplace=True)

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 160)
pd.set_option("display.float_format", "{:,.2f}".format)
print(top20.to_string(index=False))

# ── 8. Save artifacts ────────────────────────────────────────────────────────

print(f"\nSaving scored dataset → {SCORED_PATH}")
df.to_csv(SCORED_PATH, index=False)

joblib.dump(iso, MODEL_PATH)
joblib.dump(scaler, SCALER_PATH)

print(f"Isolation Forest → {MODEL_PATH}")
print(f"Scaler           → {SCALER_PATH}")
print("\nPhase 2 complete.")
