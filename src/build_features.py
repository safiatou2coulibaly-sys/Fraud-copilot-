"""
Phase 1: Load, merge, engineer features, and save provider-level modeling dataset.

Sources:
  - CMS Medicare Physician & Other Practitioners by Provider & Service (2024 release)
  - OIG LEIE exclusions list (UPDATED.csv)

Output:
  - data/processed/providers_features.csv
"""

import pandas as pd
import numpy as np
from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────────

ROOT = Path(__file__).resolve().parents[1]
CMS_PATH = Path(
    "/Users/safiatoucoulibaly/Downloads/"
    "Medicare Physician & Other Practitioners - by Provider and Service/2024/"
    "PHY_R26_P05_V10_D24_Prov_Svc.csv"
)
OIG_PATH = Path("/Users/safiatoucoulibaly/Downloads/UPDATED.csv")
OUT_PATH = ROOT / "data" / "processed" / "providers_features.csv"
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# ── 1. Load OIG LEIE exclusions ───────────────────────────────────────────────

print("Loading OIG LEIE exclusions …")
oig = pd.read_csv(OIG_PATH, dtype=str, low_memory=False)
print(f"  OIG rows: {len(oig):,}")

# Keep only rows with a real NPI (10-digit numeric, not all zeros)
oig["NPI"] = oig["NPI"].str.strip()
excluded_npis = (
    oig[oig["NPI"].str.match(r"^\d{10}$", na=False) & (oig["NPI"] != "0000000000")]
    ["NPI"]
    .unique()
)
print(f"  Excluded NPIs with valid NPI: {len(excluded_npis):,}")

# ── 2. Load CMS provider-service rows in chunks ───────────────────────────────

print("\nLoading CMS provider-service file (this may take a minute) …")

COLS_KEEP = [
    "Rndrng_NPI",
    "Rndrng_Prvdr_Type",          # specialty
    "Rndrng_Prvdr_State_Abrvtn",  # state
    "Rndrng_Prvdr_Ent_Cd",        # entity code I=individual, O=org
    "HCPCS_Cd",
    "HCPCS_Drug_Ind",
    "Place_Of_Srvc",
    "Tot_Benes",
    "Tot_Srvcs",
    "Tot_Bene_Day_Srvcs",
    "Avg_Sbmtd_Chrg",
    "Avg_Mdcr_Alowd_Amt",
    "Avg_Mdcr_Pymt_Amt",
    "Avg_Mdcr_Stdzd_Amt",
]

chunks = []
chunk_size = 500_000
for i, chunk in enumerate(
    pd.read_csv(CMS_PATH, usecols=COLS_KEEP, dtype=str, chunksize=chunk_size, low_memory=False)
):
    chunks.append(chunk)
    if (i + 1) % 5 == 0:
        print(f"  … loaded {(i+1)*chunk_size:,} rows")

cms = pd.concat(chunks, ignore_index=True)
print(f"  Total CMS rows loaded: {len(cms):,}")
del chunks

# ── 3. Cast numeric columns ───────────────────────────────────────────────────

print("\nCasting numeric columns …")
num_cols = [
    "Tot_Benes", "Tot_Srvcs", "Tot_Bene_Day_Srvcs",
    "Avg_Sbmtd_Chrg", "Avg_Mdcr_Alowd_Amt", "Avg_Mdcr_Pymt_Amt", "Avg_Mdcr_Stdzd_Amt",
]
for col in num_cols:
    cms[col] = pd.to_numeric(cms[col], errors="coerce")

cms["Rndrng_NPI"] = cms["Rndrng_NPI"].str.strip()

# ── 4. Derive per-row estimated totals ────────────────────────────────────────

# Avg * count gives us estimated total dollars per service row
cms["total_submitted_charge"] = cms["Avg_Sbmtd_Chrg"] * cms["Tot_Srvcs"]
cms["total_medicare_payment"]  = cms["Avg_Mdcr_Pymt_Amt"] * cms["Tot_Srvcs"]
cms["total_allowed_amt"]       = cms["Avg_Mdcr_Alowd_Amt"] * cms["Tot_Srvcs"]

# Flag rows that are drug codes
cms["is_drug_code"] = (cms["HCPCS_Drug_Ind"].str.strip().str.upper() == "Y").astype(int)

# ── 5. Aggregate to provider level ────────────────────────────────────────────

print("\nAggregating to provider level …")

agg = cms.groupby("Rndrng_NPI").agg(
    specialty        = ("Rndrng_Prvdr_Type",          "first"),
    state            = ("Rndrng_Prvdr_State_Abrvtn",  "first"),
    entity_code      = ("Rndrng_Prvdr_Ent_Cd",        "first"),
    n_unique_hcpcs   = ("HCPCS_Cd",                   "nunique"),
    n_service_rows   = ("HCPCS_Cd",                   "count"),
    total_services   = ("Tot_Srvcs",                   "sum"),
    total_benes      = ("Tot_Benes",                   "sum"),
    total_bene_days  = ("Tot_Bene_Day_Srvcs",          "sum"),
    total_submitted  = ("total_submitted_charge",      "sum"),
    total_payment    = ("total_medicare_payment",      "sum"),
    total_allowed    = ("total_allowed_amt",           "sum"),
    avg_payment_per_svc = ("Avg_Mdcr_Pymt_Amt",       "mean"),
    avg_charge_per_svc  = ("Avg_Sbmtd_Chrg",          "mean"),
    n_drug_rows      = ("is_drug_code",                "sum"),
    n_facility_rows  = ("Place_Of_Srvc",               lambda x: (x.str.strip().str.upper() == "F").sum()),
).reset_index()

agg.rename(columns={"Rndrng_NPI": "npi"}, inplace=True)
print(f"  Unique providers: {len(agg):,}")

# ── 6. Derived ratio features ─────────────────────────────────────────────────

agg["payment_per_bene"]        = agg["total_payment"]    / agg["total_benes"].replace(0, np.nan)
agg["services_per_bene"]       = agg["total_services"]   / agg["total_benes"].replace(0, np.nan)
agg["charge_to_payment_ratio"] = agg["total_submitted"]  / agg["total_payment"].replace(0, np.nan)
agg["drug_code_pct"]           = agg["n_drug_rows"]      / agg["n_service_rows"].replace(0, np.nan)
agg["facility_pct"]            = agg["n_facility_rows"]  / agg["n_service_rows"].replace(0, np.nan)
agg["hcpcs_diversity"]         = agg["n_unique_hcpcs"]   / agg["n_service_rows"].replace(0, np.nan)

# ── 7. Label: excluded by OIG = fraud proxy ───────────────────────────────────

print("\nLabeling providers …")
agg["fraud"] = agg["npi"].isin(excluded_npis).astype(int)
print(f"  Fraud=1 (OIG excluded): {agg['fraud'].sum():,}")
print(f"  Fraud=0 (not excluded): {(agg['fraud'] == 0).sum():,}")

# ── 8. Encode categorical columns ────────────────────────────────────────────

print("\nEncoding categoricals …")

# Label-encode specialty (keep top N, bucket rest as 'Other')
TOP_N_SPECIALTY = 50
top_specialties = agg["specialty"].value_counts().nlargest(TOP_N_SPECIALTY).index
agg["specialty_clean"] = agg["specialty"].where(agg["specialty"].isin(top_specialties), other="Other")
agg["specialty_code"]  = agg["specialty_clean"].astype("category").cat.codes

# Label-encode state
agg["state_code"] = agg["state"].astype("category").cat.codes

# Entity code: I=individual → 1, else 0
agg["is_individual"] = (agg["entity_code"].str.strip().str.upper() == "I").astype(int)

# ── 9. Drop rows missing critical fields ──────────────────────────────────────

before = len(agg)
agg.dropna(subset=["total_payment", "total_benes", "total_services"], inplace=True)
print(f"\nDropped {before - len(agg):,} rows with null totals. Remaining: {len(agg):,}")

# ── 10. Save ──────────────────────────────────────────────────────────────────

print(f"\nSaving to {OUT_PATH} …")
agg.to_csv(OUT_PATH, index=False)
print(f"Done. Shape: {agg.shape}")
print("\nSample fraud distribution:")
print(agg["fraud"].value_counts())
print("\nFeature columns saved:")
print([c for c in agg.columns if c not in ("npi", "specialty", "state", "entity_code", "specialty_clean")])
