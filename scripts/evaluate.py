"""Standalone evaluation script for IA-GatedCDS on internal or external cohorts.

Supports:
  - Direct evaluation of a trained DualInputIA checkpoint on GDSC2 / gCSI / CCLE `.npz`
  - Optional cohort-wise Z-score re-standardization (--cohort-zscore)
  - Optional strictly non-overlapping pair masking (--non-overlap-mask key in .npz)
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
    parser.add_argument("--non-overlap-only", action="store_true", help="Filter using `non_overlap_mask` if present.")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    model, _ = load_dual_input_ia(str(args.checkpoint), device=str(device))

    npz = np.load(args.data, allow_pickle=True)
    xd = npz["X_drug"].astype(np.float32)
    xe = npz["X_expr"].astype(np.float32)
    y = npz["y"].astype(np.float64)
    drug_ids = npz["drug_ids"]

    if args.cohort_zscore:
        mu = xe.mean(axis=0, keepdims=True)
        sd = xe.std(axis=0, ddof=1, keepdims=True)
        sd[sd == 0] = 1.0
        xe = (xe - mu) / sd

    if args.non_overlap_only and "non_overlap_mask" in npz:
        mask = npz["non_overlap_mask"].astype(bool)
        xd, xe, y, drug_ids = xd[mask], xe[mask], y[mask], drug_ids[mask]

    loader = DataLoader(TensorDataset(torch.from_numpy(xd), torch.from_numpy(xe)), batch_size=args.batch_size)
    preds = []
    with torch.no_grad():
        for bd, be in loader:
            preds.append(model(bd.to(device), be.to(device)).cpu().numpy())
    y_pred = np.concatenate(preds, axis=0)

    metrics = compute_all_metrics(y, y_pred, drug_ids)
    metrics["n_records"] = int(len(y))
    print(json.dumps(metrics, indent=2))
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
