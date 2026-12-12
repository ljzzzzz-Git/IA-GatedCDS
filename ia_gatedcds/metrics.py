"""Evaluation metrics and clustered bootstrap confidence intervals (Section 2.5).

Implements:
  - Overall PCC, Spearman rho, RMSE, MAE, R^2
  - Drug-macro PCC (Eq. 6): equal-weighted across drugs with >= 3 records and
    non-constant observed/predicted values
  - Within-drug MSE (Eq. 7): record-weighted variance of within-drug residuals
  - Drug-macro AUROC and Drug-macro AUPR (average precision) using within-drug
    quartiles (n >= 8, Q1 < Q3; <= Q1 sensitive positive class, >= Q3 insensitive,
    continuous sensitivity score = -y_hat)
  - Clustered bootstrap 95% CIs (2,000 draws)
"""
from __future__ import annotations

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score


def drug_macro_pcc(y_true: np.ndarray, y_pred: np.ndarray, drug_ids: np.ndarray, min_records: int = 3) -> float:
    """Eq. (6): Mean per-drug Pearson correlation across valid drugs."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    drug_ids = np.asarray(drug_ids)
    vals = []
    for d in np.unique(drug_ids):
        m = drug_ids == d
        if m.sum() < min_records:
            continue
        yt, yp = y_true[m], y_pred[m]
        if np.std(yt) == 0.0 or np.std(yp) == 0.0:
            continue
        r, _ = pearsonr(yt, yp)
        if np.isfinite(r):
            vals.append(float(r))
    return float(np.mean(vals)) if vals else float("nan")


def within_drug_mse(y_true: np.ndarray, y_pred: np.ndarray, drug_ids: np.ndarray) -> float:
    """Eq. (7): Record-weighted within-drug residual MSE."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    drug_ids = np.asarray(drug_ids)
    err = y_pred - y_true
    centered = np.empty_like(err)
    for d in np.unique(drug_ids):
        m = drug_ids == d
        centered[m] = err[m] - err[m].mean()
    return float(np.mean(centered ** 2))


def drug_macro_classification(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    drug_ids: np.ndarray,
    min_records: int = 8,
) -> dict[str, float]:
    """Within-drug quartile evaluation labels (<= Q1 sensitive positive, >= Q3 insensitive).

    Uses -y_pred as the continuous sensitivity score and averages equally across
    all drugs containing both classes.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    drug_ids = np.asarray(drug_ids)
    aurocs, auprs = [], []
    for d in np.unique(drug_ids):
        m = drug_ids == d
        if m.sum() < min_records:
            continue
        yt, yp = y_true[m], y_pred[m]
        q1, q3 = np.quantile(yt, [0.25, 0.75])
        if not (q1 < q3):
            continue
        keep = (yt <= q1) | (yt >= q3)
        labels = (yt[keep] <= q1).astype(np.int32)
        if labels.min() == labels.max():
            continue
        scores = -yp[keep]
        aurocs.append(float(roc_auc_score(labels, scores)))
        auprs.append(float(average_precision_score(labels, scores)))
    return {
        "drug_macro_auroc": float(np.mean(aurocs)) if aurocs else float("nan"),
        "drug_macro_aupr": float(np.mean(auprs)) if auprs else float("nan"),
        "n_valid_cls_drugs": len(aurocs),
    }


def compute_all_metrics(y_true: np.ndarray, y_pred: np.ndarray, drug_ids: np.ndarray) -> dict[str, float]:
    """Compute the full BIB regression and classification metric suite."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    diff = y_pred - y_true
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    mae = float(np.mean(np.abs(diff)))
    ss_res = float(np.sum(diff ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    pcc = float(pearsonr(y_true, y_pred)[0]) if (np.std(y_true) > 0 and np.std(y_pred) > 0) else float("nan")
    rho = float(spearmanr(y_true, y_pred)[0]) if (np.std(y_true) > 0 and np.std(y_pred) > 0) else float("nan")

    out = {
        "pcc": pcc,
        "spearman": rho,
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "within_drug_mse": within_drug_mse(y_true, y_pred, drug_ids),
        "drug_macro_pcc": drug_macro_pcc(y_true, y_pred, drug_ids),
    }
    out.update(drug_macro_classification(y_true, y_pred, drug_ids))
    return out


def clustered_bootstrap_ci(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    cluster_ids: np.ndarray,
    n_boot: int = 2000,
    seed: int = 2026,
) -> dict[str, float]:
    """Paired clustered bootstrap 95% CI for Delta RMSE = RMSE(pred_a) - RMSE(pred_b)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    sq_a = (np.asarray(pred_a, dtype=np.float64) - y_true) ** 2
    sq_b = (np.asarray(pred_b, dtype=np.float64) - y_true) ** 2
    clusters = np.asarray(cluster_ids)
    uniq, inv = np.unique(clusters, return_inverse=True)
    n_c = len(uniq)
    sum_a = np.bincount(inv, weights=sq_a, minlength=n_c)
    sum_b = np.bincount(inv, weights=sq_b, minlength=n_c)
    counts = np.bincount(inv, minlength=n_c).astype(np.float64)

    point = float(np.sqrt(sq_a.mean()) - np.sqrt(sq_b.mean()))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_c, size=(n_boot, n_c))
    tot_n = counts[idx].sum(axis=1)
    boot_delta = np.sqrt(sum_a[idx].sum(axis=1) / tot_n) - np.sqrt(sum_b[idx].sum(axis=1) / tot_n)
    lo, hi = np.quantile(boot_delta, [0.025, 0.975])
    return {"delta_rmse": point, "ci_low": float(lo), "ci_high": float(hi)}
