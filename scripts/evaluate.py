"""Standalone evaluation script for IA-GatedCDS on internal or external cohorts.

Supports:
  - Direct evaluation of a trained DualInputIA checkpoint on GDSC2 / gCSI / CCLE `.npz`
  - Optional cohort-wise Z-score re-standardization (--cohort-zscore)
  - Optional strictly non-overlapping pair masking (non_overlap_mask key in .npz)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ia_gatedcds import compute_all_metrics, load_dual_input_ia


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained IA-GatedCDS checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to DualInputIA .pt checkpoint.")
    parser.add_argument("--data", type=Path, required=True, help="Path to evaluation .npz file.")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional output JSON path.")
    parser.add_argument("--cohort-zscore", action="store_true", help="Apply cohort-wise Z-score to expression.")
    parser.add_argument("--non-overlap-only", action="store_true", help="Require a non-empty non_overlap_mask for this source fold.")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)

    npz = np.load(args.data, allow_pickle=False)
    is_internal = "X_drug" not in npz and "X_drug_test" in npz
    suffix = "_test" if is_internal else ""
    xd, xe, y, drug_ids = [npz[key + suffix] for key in ("X_drug", "X_expr", "y", "drug_ids")]
    xd, xe, y = xd.astype(np.float32), xe.astype(np.float32), y.astype(np.float64)
    if y.ndim != 1 or drug_ids.shape != y.shape or len(y) != len(xd) or len(y) != len(xe):
        raise ValueError("Expected aligned samples with one response and one drug ID per row")
    if not all(np.isfinite(a).all() for a in (xd, xe, y)):
        raise ValueError("Apply source-fold imputation before evaluation")
    if args.non_overlap_only:
        if "non_overlap_mask" not in npz:
            raise ValueError("--non-overlap-only requires non_overlap_mask for the source fold")
        mask = npz["non_overlap_mask"]
        if mask.shape != y.shape or not np.isin(mask, [0, 1]).all() or not mask.any():
            raise ValueError("Expected a nonempty binary mask aligned with all records")
        mask = mask.astype(bool)

    model, bundle = load_dual_input_ia(str(args.checkpoint), device=str(device))
    if "fold" in npz and "fold" in bundle and int(npz["fold"]) != bundle["fold"]:
        raise ValueError("Data and checkpoint belong to different folds")
    if "regime" in npz and bundle.get("regime") and str(npz["regime"]) != bundle["regime"]:
        raise ValueError("Source settings differ between data and checkpoint")

    if args.cohort_zscore:
        if "X_expr_cohort" not in npz:
            raise ValueError("Use prepare_external.py to standardize over unique target cells")
        alternative = npz["X_expr_cohort"].astype(np.float32)
        if alternative.shape != xe.shape or not np.isfinite(alternative).all():
            raise ValueError("Invalid cohort-standardized features")
        xe = alternative

    if args.non_overlap_only:
        xd, xe, y, drug_ids = xd[mask], xe[mask], y[mask], drug_ids[mask]

    loader = DataLoader(TensorDataset(torch.from_numpy(xd), torch.from_numpy(xe)), batch_size=args.batch_size)
    preds = []
    with torch.no_grad():
        for bd, be in loader:
            preds.append(model(bd.to(device), be.to(device)).cpu().numpy())
    y_pred = np.concatenate(preds, axis=0)

    metrics = compute_all_metrics(y, y_pred, drug_ids)
    metrics["cohort_zscore"] = args.cohort_zscore
    metrics["n_records"] = int(len(y))
    metrics["non_overlap_only"] = args.non_overlap_only
    print(json.dumps(metrics, indent=2))
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
