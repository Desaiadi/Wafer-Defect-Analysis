"""Turn the raw LSWMD (WM-811K) pickle into a compact, labeled, model-ready cache.

The LSWMD.pkl is a ~2 GB pandas DataFrame. Loading it repeatedly is painful, so we
do it once: filter to the 172,950 labeled wafers, normalize the messy label fields,
and store the *small* raw wafer maps (variable size, uint8) + integer labels. The
expensive 224x224 rendering happens lazily in the Dataset, not here — caching 172k
rendered RGB images would be ~26 GB, the small maps are only a few hundred MB.

Known LSWMD quirks this handles defensively:
  * The split column is misspelled `trianTestLabel` (not `train...`).
  * `failureType` and `trianTestLabel` are stored as nested numpy arrays, e.g.
    `[['Center']]`, and are *empty arrays* (`[]`) for the 639k unlabeled wafers.
  * Label strings vary in case/spacing ('Edge-Loc', 'edge-loc', 'none', 'Near-full').
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

# Canonical 9 classes in the paper's Table 2 order. Index in this list == class id.
CLASSES = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Random", "Scratch", "none"]

# Map a normalized (lowercased, stripped) label string -> canonical class name.
# Covers the spelling variants seen across LSWMD dumps.
_ALIAS = {
    "center": "Center",
    "donut": "Donut",
    "edge-loc": "Edge-Loc",
    "edgeloc": "Edge-Loc",
    "edge-ring": "Edge-Ring",
    "edgering": "Edge-Ring",
    "loc": "Loc",
    "near-full": "Near-full",
    "nearfull": "Near-full",
    "random": "Random",
    "scratch": "Scratch",
    "none": "none",
}
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}


def _unwrap(value) -> str:
    """Flatten the nested-array label fields to a plain lowercased string.

    Returns "" for empty / missing (i.e. unlabeled). Handles `[['Center']]`,
    `np.array([['none']])`, plain strings, and stray empties.
    """
    if value is None:
        return ""
    # numpy arrays / lists: dig down to the scalar, treat empty as unlabeled.
    arr = np.asarray(value, dtype=object).ravel()
    if arr.size == 0:
        return ""
    s = arr[0]
    if s is None:
        return ""
    return str(s).strip().lower()


def label_to_idx(value) -> int:
    """Normalized failureType -> class index, or -1 if unlabeled/unknown."""
    key = _unwrap(value)
    canon = _ALIAS.get(key)
    return CLASS_TO_IDX[canon] if canon is not None else -1


def load_raw(pkl_path: str | Path):
    """Load the raw LSWMD pickle (or its .zip) into a DataFrame.

    IMPORTANT: LSWMD.pkl was written by an ancient pandas and contains `Int64Index`,
    a class removed in pandas 2.0 — so this REQUIRES pandas < 2.0 (e.g. 1.5.3). On a
    modern environment (Colab), do the conversion in an isolated env via
    `notebooks/colab_run.ipynb` / `convert_lswmd.py`, then use the .npy cache instead.
    """
    import pickle
    import zipfile

    import pandas as pd

    p = Path(pkl_path)
    try:
        if p.suffix == ".zip":
            with zipfile.ZipFile(p) as z:
                name = next(n for n in z.namelist() if n.endswith(".pkl"))
                with z.open(name) as f:
                    return pickle.load(f)
        return pd.read_pickle(p)
    except (ModuleNotFoundError, AttributeError) as e:
        raise RuntimeError(
            f"Failed to unpickle {p.name} with pandas {pd.__version__}. LSWMD.pkl needs "
            "pandas<2.0 (it stores the removed Int64Index). Use the isolated-env conversion "
            "(convert_lswmd.py) to build the .npy cache, then load that."
        ) from e


def inspect(pkl_path: str | Path, n: int = 3) -> dict:
    """Cheap schema probe to run FIRST on Colab — confirms the pipeline's assumptions.

    Returns columns, dtypes, a couple of sample label values, and the labeled count,
    so you can eyeball that reality matches `CLASSES`/`_ALIAS` before committing to a
    full preprocess run.
    """
    df = load_raw(pkl_path)
    out = {
        "shape": tuple(df.shape),
        "columns": list(df.columns),
        "has_split_col": "trianTestLabel" in df.columns,
        "samples": [],
    }
    label_col = "failureType" if "failureType" in df.columns else None
    if label_col:
        idx = df[label_col].map(label_to_idx)
        out["labeled_count"] = int((idx >= 0).sum())
        out["class_counts"] = {
            CLASSES[i]: int((idx == i).sum()) for i in range(len(CLASSES))
        }
        for _, row in df.head(n).iterrows():
            wm = np.asarray(row["waferMap"])
            out["samples"].append(
                {
                    "waferMap_shape": tuple(wm.shape),
                    "waferMap_unique": sorted(np.unique(wm).tolist()),
                    "failureType_raw": repr(row[label_col]),
                    "failureType_idx": label_to_idx(row[label_col]),
                }
            )
    return out


def build_cache(
    pkl_path: str | Path,
    out_dir: str | Path,
    include_unlabeled: bool = False,
) -> dict:
    """Filter to labeled wafers and persist a compact cache.

    Writes to `out_dir`:
      * maps.npy   — object array of small uint8 wafer maps (values in {0,1,2})
      * labels.npy — int8 array of class ids (aligned with maps.npy)
      * meta.json  — class list + per-class counts

    Set `include_unlabeled=True` (phase 2 / self-supervised) to also dump the 639k
    unlabeled maps to `maps_unlabeled.npy`.
    """
    import json

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_raw(pkl_path)

    idx = df["failureType"].map(label_to_idx).to_numpy()
    labeled_mask = idx >= 0

    maps = np.empty(int(labeled_mask.sum()), dtype=object)
    for j, wm in enumerate(df.loc[labeled_mask, "waferMap"].to_numpy()):
        maps[j] = np.asarray(wm, dtype=np.uint8)
    labels = idx[labeled_mask].astype(np.int8)

    np.save(out_dir / "maps.npy", maps, allow_pickle=True)
    np.save(out_dir / "labels.npy", labels)

    counts = {CLASSES[i]: int((labels == i).sum()) for i in range(len(CLASSES))}
    meta = {"classes": CLASSES, "counts": counts, "n_labeled": int(labeled_mask.sum())}

    if include_unlabeled:
        unl = df.loc[~labeled_mask, "waferMap"].to_numpy()
        umaps = np.empty(len(unl), dtype=object)
        for j, wm in enumerate(unl):
            umaps[j] = np.asarray(wm, dtype=np.uint8)
        np.save(out_dir / "maps_unlabeled.npy", umaps, allow_pickle=True)
        meta["n_unlabeled"] = int(len(unl))

    with open(out_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    return meta


def load_cache(out_dir: str | Path):
    """Load (maps, labels) produced by build_cache."""
    out_dir = Path(out_dir)
    maps = np.load(out_dir / "maps.npy", allow_pickle=True)
    labels = np.load(out_dir / "labels.npy")
    return maps, labels


def render(
    wafer_map: np.ndarray,
    size: int = 224,
    encoding: str = "gray",
    interp: str = "nearest",
) -> np.ndarray:
    """Render a small {0,1,2} wafer map to an (size, size, 3) uint8 image.

    encoding:
      gray   -> {0,1,2} mapped to {0,128,255}, replicated across 3 channels.
      onehot -> 3 channels = one-hot of {0,1,2}, each in {0,255}.
    interp: 'nearest' (default, keeps die boundaries crisp) or 'bilinear'.
    """
    from PIL import Image

    wm = np.asarray(wafer_map, dtype=np.uint8)
    resample = Image.NEAREST if interp == "nearest" else Image.BILINEAR

    if encoding == "onehot":
        chans = [(wm == v).astype(np.uint8) * 255 for v in (0, 1, 2)]
        img = np.stack(chans, axis=-1)
        pil = Image.fromarray(img, mode="RGB").resize((size, size), resample)
        return np.asarray(pil, dtype=np.uint8)

    # gray (default)
    lut = np.array([0, 128, 255], dtype=np.uint8)
    gray = lut[np.clip(wm, 0, 2)]
    pil = Image.fromarray(gray, mode="L").resize((size, size), resample).convert("RGB")
    return np.asarray(pil, dtype=np.uint8)
