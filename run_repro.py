"""End-to-end faithful reproduction driver.

Usage (Colab or CLI):
    python run_repro.py --config configs/repro.yaml --out runs/repro
    python run_repro.py --config configs/repro.yaml --models mobilenet_v3_small  # subset
    python run_repro.py --config configs/repro.yaml --profile-only               # just Tables 11-12

Steps: build cache (once) -> single stratified 80/20 split -> per model: 4-fold CV
(Tables 9-10) + resource/throughput profiling (Tables 11-12) -> combined results.json.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from src.data.preprocess import build_cache, load_cache
from src.data.splits import train_test_split_idx
from src.engine.profile import profile_model
from src.engine.train import run_kfold
from src.utils import ensure_dir, get_device, load_config, save_json, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/repro.yaml")
    ap.add_argument("--out", default="runs/repro")
    ap.add_argument("--models", nargs="*", default=None, help="subset of config model list")
    ap.add_argument("--profile-only", action="store_true")
    ap.add_argument("--device", default=None, help="force cuda/mps/cpu")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    device = get_device(args.device)
    out_dir = ensure_dir(args.out)
    models = args.models or cfg["models"]["list"]
    print(f"device={device} | models={models}")

    # --- profiling (no data needed) ---
    profile_rows = [profile_model(m, cfg, device) for m in models]
    save_json(profile_rows, out_dir / "profile.json")
    print_profile_table(profile_rows)
    if args.profile_only:
        return

    # --- data cache (build once) ---
    proc = Path(cfg["data"]["processed_dir"])
    if not (proc / "maps.npy").exists():
        print("Building processed cache from raw pickle (one-time)...")
        meta = build_cache(cfg["data"]["raw_pkl"], proc)
        print("cache meta:", meta)
    maps, labels = load_cache(proc)
    print(f"loaded {len(labels)} labeled wafers")

    # single fixed split shared by every model
    train_idx, test_idx = train_test_split_idx(labels, cfg["split"]["test_frac"], cfg["seed"])

    summaries = []
    for m in models:
        print(f"\n=== {m} ===")
        s = run_kfold(m, maps, labels, cfg, device, out_dir, train_idx, test_idx)
        summaries.append(s)
    save_json(summaries, out_dir / "results.json")
    print_results_table(summaries)


def print_results_table(summaries):
    """Console version of Tables 9-10."""
    print("\n  Model                | test acc        | test macroF1")
    print("  " + "-" * 56)
    for s in summaries:
        t = s["test"]
        print(f"  {s['model']:<20} | {t['accuracy']['mean']:.3f}±{t['accuracy']['std']:.3f}   "
              f"| {t['macro_f1']['mean']:.3f}±{t['macro_f1']['std']:.3f}")


def print_profile_table(rows):
    """Console version of Tables 11-12."""
    print("\n  Model                | Params(M) | MFLOPs | train/s(gpu) | infer/s(gpu) | infer/s(cpu)")
    print("  " + "-" * 90)
    for r in rows:
        mf = r.get("MFLOPs")
        mf = f"{mf:7.0f}" if mf else "   n/a "
        cpu = r.get("infer_imgs_per_s_cpu")
        cpu = f"{cpu:8.1f}" if cpu else "    n/a "
        print(f"  {r['model']:<20} | {r['params_M']:8.2f}  | {mf}| "
              f"{r.get('train_imgs_per_s_gpu', 0):10.1f}   | "
              f"{r.get('infer_imgs_per_s_gpu', 0):10.1f}   | {cpu}")


if __name__ == "__main__":
    main()
