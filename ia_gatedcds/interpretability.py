"""Interpretability utilities for IA-GatedCDS (Section 2.4 & 3.5).

Implements:
  - 32-step Integrated Gradients (Sundararajan et al., ICML 2017) with a
    zero-vector expression baseline (Z-score mean) and completeness check
  - Exact target-count-matched hypergeometric null Wilcoxon signed-rank test
    for multi-target drug enrichment (k_d targets in N_genes = 2,000)
  - Per-sample branch output magnitude decomposition: |R_i| / (|F_i| + |R_i|)
"""
from __future__ import annotations

import math
import numpy as np
import torch
from scipy.stats import wilcoxon


def integrated_gradients_expression(
    model: torch.nn.Module,
    drug: torch.Tensor,
    expression: torch.Tensor,
    n_steps: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute 32-step Integrated Gradients with respect to gene expression
    using a zero-vector baseline (Z-score mean).

    Returns:
      attributions: Tensor of shape (B, G) with signed IG values
        (negative IG = higher gene expression lowers predicted ln(IC50), i.e. sensitizing)
      completeness_error: Tensor of shape (B,) with |sum_g IG_g - (f(x) - f(0))|
    """
    model.eval()
    device = next(model.parameters()).device
    drug = drug.to(device)
    expression = expression.to(device)
    baseline = torch.zeros_like(expression)

    alphas = torch.linspace(0.5 / n_steps, 1.0 - 0.5 / n_steps, n_steps, device=device)
    total_grad = torch.zeros_like(expression)

    for alpha in alphas:
        x_interp = (baseline + alpha * (expression - baseline)).detach().requires_grad_(True)
        out = model(drug, x_interp)
        grad = torch.autograd.grad(out.sum(), x_interp, create_graph=False)[0]
        total_grad += grad

    attributions = (expression - baseline) * (total_grad / n_steps)
    with torch.no_grad():
        delta_pred = model(drug, expression) - model(drug, baseline)
        completeness_error = (attributions.sum(dim=-1) - delta_pred).abs()
    return attributions.detach(), completeness_error.detach()


def exact_hypergeometric_target_enrichment(
    best_ranks: np.ndarray,
    target_counts: np.ndarray,
    n_genes: int = 2000,
) -> dict[str, float]:
    """Exact target-count-matched hypergeometric null test for best target rank.

    For a drug with k_d canonical targets among n_genes, the exact CDF quantile
    of the minimum rank r_d (1-indexed) under uniform sampling without
    replacement is:
        u_d = 1 - C(n_genes - r_d, k_d) / C(n_genes, k_d)
    Enrichment (ranks smaller than chance) is tested via a one-sided Wilcoxon
    signed-rank test of (u_d - 0.5) < 0.
    """
    best_ranks = np.asarray(best_ranks, dtype=np.int64)
    target_counts = np.asarray(target_counts, dtype=np.int64)
    u_vals = np.empty(len(best_ranks), dtype=np.float64)
    for i, (r, k) in enumerate(zip(best_ranks, target_counts)):
        if r <= 0 or r > n_genes:
            raise ValueError(f"Rank {r} out of range [1, {n_genes}]")
        rem = n_genes - int(r)
        surv = (math.comb(rem, int(k)) / math.comb(n_genes, int(k))) if rem >= int(k) else 0.0
        u_vals[i] = 1.0 - surv

    stat = wilcoxon(u_vals - 0.5, alternative="less")
    return {
        "n_drugs": int(len(best_ranks)),
        "obs_median_best_rank": float(np.median(best_ranks)),
        "obs_mean_best_rank": float(np.mean(best_ranks)),
        "obs_median_u_exact": float(np.median(u_vals)),
        "wilcoxon_u_vs_0.5_p": float(stat.pvalue),
    }


@torch.no_grad()
def branch_magnitude_decomposition(
    model: torch.nn.Module,
    drug: torch.Tensor,
    expression: torch.Tensor,
    eps: float = 1e-12,
) -> dict[str, float]:
    """Compute per-sample residual branch magnitude share |R_i| / (|F_i| + |R_i|)."""
    model.eval()
    device = next(model.parameters()).device
    _, gate, f_out, r_out = model(drug.to(device), expression.to(device), return_branches=True)
    f_abs = f_out.abs()
    r_abs = r_out.abs()
    share_r = (r_abs / (f_abs + r_abs + eps)).cpu().numpy()
    return {
        "mean_residual_magnitude_share": float(np.mean(share_r)),
        "mean_gate_drug": float(gate[:, 0].mean().item()),
        "mean_gate_expression": float(gate[:, 1].mean().item()),
    }
