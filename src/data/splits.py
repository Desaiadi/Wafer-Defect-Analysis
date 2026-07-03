"""Stratified data splitting matching the paper's protocol.

Paper §4.1: 80% train / 20% test (stratified). Within the 80%, 4-fold CV gives an
effective 6:2:2 train:val:test. The 20% test set keeps the natural, imbalanced
distribution and is never augmented.
"""
from __future__ import annotations

import numpy as np


def train_test_split_idx(labels: np.ndarray, test_frac: float = 0.20, seed: int = 42):
    """Return (train_idx, test_idx), stratified by class."""
    from sklearn.model_selection import train_test_split

    idx = np.arange(len(labels))
    train_idx, test_idx = train_test_split(
        idx, test_size=test_frac, random_state=seed, stratify=labels
    )
    return np.sort(train_idx), np.sort(test_idx)


def kfold_idx(labels: np.ndarray, train_idx: np.ndarray, k: int = 4, seed: int = 42):
    """Yield (fold, fold_train_idx, fold_val_idx) over the train portion, stratified.

    Indices returned are absolute (into the full arrays), not relative to train_idx.
    """
    from sklearn.model_selection import StratifiedKFold

    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    sub_labels = labels[train_idx]
    for fold, (tr, va) in enumerate(skf.split(train_idx, sub_labels)):
        yield fold, train_idx[tr], train_idx[va]


def oversample_to_target(
    labels: np.ndarray,
    fold_train_idx: np.ndarray,
    target_per_defect: int = 10000,
    none_class_id: int = 8,
    seed: int = 42,
):
    """Build an oversampled index list so each defect class reaches `target_per_defect`.

    Mirrors the paper's "increase to 10,000 per class via augmentation": defect-class
    indices are sampled with replacement up to the target (augmentation supplies the
    variety at load time); the 'none' class is left at its natural count. Classes that
    already exceed the target are left untouched (not downsampled).
    """
    rng = np.random.default_rng(seed)
    out = []
    fold_labels = labels[fold_train_idx]
    for c in np.unique(fold_labels):
        members = fold_train_idx[fold_labels == c]
        if c == none_class_id or len(members) >= target_per_defect:
            out.append(members)
            continue
        extra = rng.choice(members, size=target_per_defect - len(members), replace=True)
        out.append(np.concatenate([members, extra]))
    idx = np.concatenate(out)
    rng.shuffle(idx)
    return idx
