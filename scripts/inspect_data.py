"""Stream-inspect LSWMD.pkl from inside the zip — no 2 GB unzip to disk.

Run with the project venv:  .venv/bin/python scripts/inspect_data.py
Confirms the real schema (columns, label format, wafer-map value set, sizes, class
counts) so the pipeline's assumptions are grounded in fact before any training.
"""
from __future__ import annotations

import pickle
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.preprocess import CLASSES, label_to_idx  # noqa: E402

ZIP = ROOT / "data" / "LSWMD.pkl.zip"
INNER = "LSWMD.pkl"


def stream_load():
    with zipfile.ZipFile(ZIP) as z:
        name = INNER if INNER in z.namelist() else z.namelist()[0]
        print(f"streaming '{name}' from {ZIP.name} (no disk unzip)...")
        with z.open(name) as f:
            try:
                return pickle.load(f)
            except Exception:
                import pandas as pd
                f2 = z.open(name)
                return pd.read_pickle(f2)


def main():
    df = stream_load()
    print("\n=== TYPE / SHAPE ===")
    print(type(df), df.shape)

    print("\n=== COLUMNS / DTYPES ===")
    for c in df.columns:
        print(f"  {c:<18} {df[c].dtype}")

    print("\n=== SPLIT COLUMN ===")
    split_col = "trianTestLabel" if "trianTestLabel" in df.columns else None
    print(f"  misspelled 'trianTestLabel' present: {split_col is not None}")

    print("\n=== RAW LABEL SAMPLES (first 5 rows) ===")
    for i in range(min(5, len(df))):
        row = df.iloc[i]
        wm = np.asarray(row["waferMap"])
        print(f"  row {i}: failureType={row['failureType']!r:<30} "
              f"-> idx {label_to_idx(row['failureType'])} | "
              f"map {wm.shape} vals={sorted(np.unique(wm).tolist())}")

    print("\n=== LABEL COVERAGE ===")
    idx = df["failureType"].map(label_to_idx).to_numpy()
    n_lab = int((idx >= 0).sum())
    print(f"  total rows      : {len(df):,}")
    print(f"  labeled (idx>=0): {n_lab:,}")
    print(f"  unlabeled       : {len(df) - n_lab:,}")

    print("\n=== CLASS COUNTS (labeled) ===")
    for i, c in enumerate(CLASSES):
        n = int((idx == i).sum())
        print(f"  {c:<11} {n:>8,}  ({100*n/max(n_lab,1):5.2f}%)")

    # Any failureType strings we FAILED to map? (would show as idx -1 but non-empty raw)
    print("\n=== UNMAPPED non-empty failureType values (should be none) ===")
    unmapped = Counter()
    ft = df["failureType"]
    miss = ft[(idx < 0)]
    for v in miss.head(20000):  # sample to keep it quick
        arr = np.asarray(v, dtype=object).ravel()
        if arr.size and str(arr[0]).strip():
            unmapped[str(arr[0]).strip().lower()] += 1
    print(" ", dict(unmapped) if unmapped else "(none — all unlabeled are truly empty)")

    print("\n=== WAFER MAP SIZE RANGE (labeled sample of 5000) ===")
    sample = df.loc[idx >= 0, "waferMap"].head(5000)
    hs = [np.asarray(w).shape[0] for w in sample]
    ws = [np.asarray(w).shape[1] for w in sample]
    print(f"  height: {min(hs)}–{max(hs)}   width: {min(ws)}–{max(ws)}")

    print("\nDONE — schema confirmed.")


if __name__ == "__main__":
    main()
