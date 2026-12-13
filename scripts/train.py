"""Standalone training script for IA-GatedCDS and same-input controls.

Matches Section 2.4 of the Briefings in Bioinformatics manuscript:
  - Loss: batch MSE (Eq. 5)
  - Optimizer: Adam (lr=3e-4, weight_decay=1e-4)
  - Schedule: 500-step linear warmup followed by cosine decay
  - Batch size: 512, max epochs: 300, early stopping patience: 30 (validation MSE)
  - Primary base seed: 2026

Expected input `.npz` bundle keys:
  - `X_drug_train`, `X_expr_train`, `y_train`
  - `X_drug_val`, `X_expr_val`, `y_val`
  - Optional: `X_drug_test`, `X_expr_test`, `y_test`, `drug_ids_test`
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn.functional import mse_loss
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ia_gatedcds import (
    CHECKPOINT_FORMAT,
    AdditiveResidualIA,
    DualInputIA,
    ExpressionConditionedIA,
    MatchedBilinearMLP,
    MatchedResMLP,
    NoFiLMIA,
    NoResidualIA,
    PlainConcatMLP,
    SameInputDeepDRDNN,
    StaticGateIA,
    compute_all_metrics,
)
from ia_gatedcds.model import count_parameters


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(name: str, drug_dim: int, expr_dim: int, embed_dim: int, dropout: float, film_bound: float | None):
    if name == "ia_gatedcds":
        return DualInputIA(drug_dim, expr_dim, "drug", dropout=dropout, embed_dim=embed_dim, film_bound=film_bound)
    if name == "matched_resmlp":
        return MatchedResMLP(drug_dim, expr_dim, embed_dim=embed_dim, dropout=dropout)
    if name == "matched_bilinear":
        return MatchedBilinearMLP(drug_dim, expr_dim, embed_dim=embed_dim, dropout=dropout)
    if name == "same_input_deepdr":
        return SameInputDeepDRDNN(drug_dim, expr_dim, dropout=0.2)
    if name == "plain_concat":
        return PlainConcatMLP(drug_dim, expr_dim, embed_dim=embed_dim, dropout=dropout)
    if name == "static_gate":
        return StaticGateIA(drug_dim, expr_dim, dropout=dropout, embed_dim=embed_dim)
    if name == "no_film":
        return NoFiLMIA(drug_dim, expr_dim, dropout=dropout, embed_dim=embed_dim)
    if name == "no_residual":
        return NoResidualIA(drug_dim, expr_dim, dropout=dropout, embed_dim=embed_dim)
    if name == "additive_residual":
        return AdditiveResidualIA(drug_dim, expr_dim, dropout=dropout, embed_dim=embed_dim)
    if name == "expr_conditioned":
        return ExpressionConditionedIA(drug_dim, expr_dim, dropout=dropout, embed_dim=embed_dim)
    raise ValueError(f"Unknown model variant: {name}")


@torch.no_grad()
def predict_loader(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    preds = []
    for batch in loader:
        xd, xe = batch[0].to(device), batch[1].to(device)
        preds.append(model(xd, xe).cpu().numpy())
    return np.concatenate(preds, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train IA-GatedCDS or same-input controls.")
    parser.add_argument("--data", type=Path, required=True, help="Path to preprocessed .npz split file.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory to save checkpoint and metrics.")
    parser.add_argument("--model", type=str, default="ia_gatedcds",
                        choices=["ia_gatedcds", "matched_resmlp", "matched_bilinear", "same_input_deepdr",
                                 "plain_concat", "static_gate", "no_film", "no_residual",
                                 "additive_residual", "expr_conditioned"])
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--film-bound", type=float, default=0.25)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    npz = np.load(args.data, allow_pickle=True)
    fold = int(npz["fold"]) if "fold" in npz else 0
    actual_seed = args.seed + fold
    set_seed(actual_seed)
    order = torch.Generator(device=device).manual_seed(actual_seed)
    xd_tr = torch.tensor(npz["X_drug_train"], dtype=torch.float32)
    xe_tr = torch.tensor(npz["X_expr_train"], dtype=torch.float32)
    y_tr = torch.tensor(npz["y_train"], dtype=torch.float32)
    xd_va = torch.tensor(npz["X_drug_val"], dtype=torch.float32)
    xe_va = torch.tensor(npz["X_expr_val"], dtype=torch.float32)
    y_va = torch.tensor(npz["y_val"], dtype=torch.float32)

    if len(y_tr) < 2 or args.batch_size < 2:
        raise ValueError("Training requires at least two rows and batch size >= 2")
    train_data = tuple(t.to(device) for t in (xd_tr, xe_tr, y_tr))
    val_loader = DataLoader(TensorDataset(xd_va, xe_va, y_va), batch_size=args.batch_size,
                            shuffle=False, generator=torch.Generator())

    def batches(indices):
        chunks = list(indices.split(args.batch_size))
        if len(chunks) > 1 and len(chunks[-1]) == 1:
            tail = chunks.pop()
            chunks[-1] = torch.cat([chunks[-1], tail])
        return chunks

    model = build_model(args.model, xd_tr.shape[1], xe_tr.shape[1], args.embed_dim, args.dropout, args.film_bound).to(device)
    n_params = count_parameters(model)
    print(f"[Train] model={args.model} | params={n_params:,} | device={device}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = max(1, args.epochs * len(batches(torch.arange(len(y_tr)))))

    def lr_lambda(step: int) -> float:
        if step < args.warmup_steps:
            return float(step + 1) / float(max(1, args.warmup_steps))
        progress = float(step - args.warmup_steps) / float(max(1, total_steps - args.warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_val_mse = float("inf")
    best_state = None
    bad_epochs = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        permutation = torch.randperm(len(y_tr), generator=order, device=device)
        for ids in batches(permutation):
            xd, xe, y = (t[ids] for t in train_data)
            optimizer.zero_grad(set_to_none=True)
            pred = model(xd, xe)
            loss = mse_loss(pred, y)
            loss.backward()
            optimizer.step()
            scheduler.step()

        val_pred = predict_loader(model, val_loader, device)
        val_mse = float(np.mean((val_pred - y_va.numpy()) ** 2))
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"[Train] Early stopping at epoch {epoch} (best val MSE = {best_val_mse:.5f})")
                break

    assert best_state is not None
    model.load_state_dict(best_state)

    ckpt_path = args.out_dir / f"{args.model}_seed{args.seed}.pt"
    bundle = {
        "format": CHECKPOINT_FORMAT,
        "model_name": args.model,
        "fold": fold,
        "regime": str(npz["regime"]) if "regime" in npz else None,
        "input_widths": [int(xd_tr.shape[1]), int(xe_tr.shape[1])],
        "condition_source": "cell" if args.model == "expr_conditioned" else "drug",
        "train_config": {
            "embed_dim": args.embed_dim,
            "dropout": args.dropout,
            "film_bound": args.film_bound,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "warmup_steps": args.warmup_steps,
            "seed": args.seed,
            "effective_seed": actual_seed,
        },
        "best_val_mse": best_val_mse,
        "model_state_dict": best_state,
    }
    torch.save(bundle, ckpt_path)

    summary = {"model": args.model, "params": n_params, "best_val_mse": best_val_mse, "checkpoint": str(ckpt_path)}
    if "X_drug_test" in npz:
        xd_te = torch.tensor(npz["X_drug_test"], dtype=torch.float32)
        xe_te = torch.tensor(npz["X_expr_test"], dtype=torch.float32)
        test_loader = DataLoader(TensorDataset(xd_te, xe_te), batch_size=args.batch_size * 2, shuffle=False)
        test_pred = predict_loader(model, test_loader, device)
        y_te = npz["y_test"]
        drug_ids = npz["drug_ids_test"] if "drug_ids_test" in npz else np.zeros(len(y_te), dtype=int)
        summary["test_metrics"] = compute_all_metrics(y_te, test_pred, drug_ids)
        np.save(args.out_dir / f"{args.model}_test_pred.npy", test_pred)

    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
