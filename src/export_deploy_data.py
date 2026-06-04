"""
Export a deployment-sized subset of the scored provider dataset.
Keeps only High and Medium risk providers to keep the repo/cloud footprint small.

Output: data/processed/providers_deploy.csv
"""

import pandas as pd
from pathlib import Path

ROOT      = Path(__file__).resolve().parents[1]
SRC_PATH  = ROOT / "data" / "processed" / "providers_scored.csv"
DEST_PATH = ROOT / "data" / "processed" / "providers_deploy.csv"

print(f"Loading {SRC_PATH} …")
df = pd.read_csv(SRC_PATH, low_memory=False)
print(f"  Full dataset shape: {df.shape}")
print(f"  Risk tier counts:\n{df['risk_tier'].value_counts().to_string()}\n")

deploy = df[df["risk_tier"].isin(["High", "Medium"])].copy()
deploy.to_csv(DEST_PATH, index=False)

size_mb = DEST_PATH.stat().st_size / 1_048_576
print(f"Saved → {DEST_PATH}")
print(f"  Shape:     {deploy.shape}")
print(f"  File size: {size_mb:.2f} MB")
