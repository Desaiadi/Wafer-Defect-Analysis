"""Training loop + 4-fold CV orchestration.

Reproduces the paper's protocol: Adam, lr 1e-4, batch 128, cross-entropy, 4-fold CV
over the 80% train split. Per fold we train a fresh model, early-stop on validation
macro-F1, then score both the validation fold (-> Table 9, mean±std) and the fixed 20%
test set (-> Table 10, averaged across folds).
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..data.dataset import WaferDataset
from ..data.splits import kfold_idx, oversample_to_target, train_test_split_idx
from ..models.registry import build_model
from ..utils import ensure_dir, save_json
from .evaluate import collect_predictions, compute_metrics


def make_loader(maps, labels, indices, cfg, train: bool) -> DataLoader:
    ds = WaferDataset(maps, labels, indices, cfg, train=train)
    return DataLoader(
        ds,
        batch_size=cfg["train"]["batch_size"],
        shuffle=train,
        num_workers=cfg["train"]["num_workers"],
        pin_memory=True,
        drop_last=train,
        persistent_workers=cfg["train"]["num_workers"] > 0,
    )


def _build_optimizer(model, cfg):
    t = cfg["train"]
    if t["optimizer"].lower() != "adam":
        raise ValueError(f"Only 'adam' wired up (paper). Got {t['optimizer']}")
    return torch.optim.Adam(model.parameters(), lr=t["lr"], weight_decay=t.get("weight_decay", 0.0))


def fit_one(model, train_loader, val_loader, cfg, device, classes, log=print):
    """Train one model with early stopping on val macro-F1. Returns (best_state, history)."""
    model.to(device)
    optim = _build_optimizer(model, cfg)
    criterion = nn.CrossEntropyLoss()
    use_amp = cfg["train"]["amp"] and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    best_f1, best_state, patience = -1.0, None, 0
    history = []
    for epoch in range(cfg["train"]["epochs"]):
        model.train()
        running = 0.0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optim.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
            running += loss.item() * x.size(0)

        y_true, y_pred = collect_predictions(model, val_loader, device)
        val = compute_metrics(y_true, y_pred, classes)
        train_loss = running / len(train_loader.dataset)
        history.append({"epoch": epoch, "train_loss": train_loss,
                        "val_acc": val["accuracy"], "val_macro_f1": val["macro_f1"]})
        log(f"    epoch {epoch:02d} | loss {train_loss:.4f} | "
            f"val acc {val['accuracy']:.4f} | val macroF1 {val['macro_f1']:.4f}")

        if val["macro_f1"] > best_f1:
            best_f1 = val["macro_f1"]
            best_state = copy.deepcopy(model.state_dict())
            patience = 0
        else:
            patience += 1
            if patience >= cfg["train"]["early_stop_patience"]:
                log(f"    early stop @ epoch {epoch} (best macroF1 {best_f1:.4f})")
                break
    return best_state, history


def run_kfold(name, maps, labels, cfg, device, out_dir, train_idx=None, test_idx=None, log=print):
    """Full reproduction run for one architecture. Saves metrics + best checkpoint."""
    out_dir = ensure_dir(Path(out_dir) / name)
    classes = cfg["data"]["classes"]
    seed = cfg["seed"]
    none_id = classes.index("none")

    if train_idx is None or test_idx is None:
        train_idx, test_idx = train_test_split_idx(labels, cfg["split"]["test_frac"], seed)

    test_loader = make_loader(maps, labels, test_idx, cfg, train=False)

    fold_val, fold_test, best_overall = [], [], (-1.0, None)
    for fold, tr_idx, va_idx in kfold_idx(labels, train_idx, cfg["split"]["k_folds"], seed):
        log(f"  [{name}] fold {fold}")
        tr_over = oversample_to_target(
            labels, tr_idx, cfg["augment"]["target_per_defect_class"], none_id, seed + fold
        )
        train_loader = make_loader(maps, labels, tr_over, cfg, train=True)
        val_loader = make_loader(maps, labels, va_idx, cfg, train=False)

        model = build_model(name, len(classes), cfg["models"]["pretrained"])
        best_state, history = fit_one(model, train_loader, val_loader, cfg, device, classes, log)
        model.load_state_dict(best_state)

        yv, pv = collect_predictions(model, val_loader, device)
        vmet = compute_metrics(yv, pv, classes)
        yt, pt = collect_predictions(model, test_loader, device)
        tmet = compute_metrics(yt, pt, classes)
        fold_val.append(vmet)
        fold_test.append(tmet)
        save_json({"history": history, "val": vmet, "test": tmet}, out_dir / f"fold{fold}.json")

        if vmet["macro_f1"] > best_overall[0]:
            best_overall = (vmet["macro_f1"], best_state)

    summary = {
        "model": name,
        "val": _agg(fold_val),                       # Table 9 (mean±std)
        "test": _agg(fold_test),                      # Table 10 (mean±std across folds)
        "test_confusion_matrix": fold_test[best_overall_idx(fold_val)]["confusion_matrix"],
        "test_confusion_matrix_normalized":
            fold_test[best_overall_idx(fold_val)]["confusion_matrix_normalized"],
    }
    save_json(summary, out_dir / "summary.json")
    if best_overall[1] is not None:
        torch.save(best_overall[1], out_dir / "best.pth")
    log(f"  [{name}] DONE  test acc {summary['test']['accuracy']['mean']:.4f} | "
        f"test macroF1 {summary['test']['macro_f1']['mean']:.4f}")
    return summary


def best_overall_idx(fold_val):
    """Index of the fold with the highest val macro-F1 (used to pick a representative CM)."""
    return int(np.argmax([m["macro_f1"] for m in fold_val]))


def _agg(metric_dicts):
    """Aggregate a list of per-fold metric dicts into mean/std for the scalar metrics."""
    keys = ["accuracy", "macro_f1", "macro_precision", "macro_recall"]
    out = {}
    for k in keys:
        vals = np.array([m[k] for m in metric_dicts], dtype=float)
        out[k] = {"mean": float(vals.mean()), "std": float(vals.std())}
    # per-class F1 mean across folds
    classes = list(metric_dicts[0]["per_class"].keys())
    out["per_class_f1"] = {
        c: {
            "mean": float(np.mean([m["per_class"][c]["f1"] for m in metric_dicts])),
            "std": float(np.std([m["per_class"][c]["f1"] for m in metric_dicts])),
        }
        for c in classes
    }
    return out
