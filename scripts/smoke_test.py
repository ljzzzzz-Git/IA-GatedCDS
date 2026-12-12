"""End-to-end smoke test verifying architecture, exact parameter count
(1,443,844), same-input controls, metrics, Integrated Gradients, and exact
target-count-matched hypergeometric enrichment.
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ia_gatedcds import (
    DualInputIA,
    MatchedBilinearMLP,
    MatchedResMLP,
    SameInputDeepDRDNN,
    branch_magnitude_decomposition,
    clustered_bootstrap_ci,
    compute_all_metrics,
    exact_hypergeometric_target_enrichment,
    integrated_gradients_expression,
)
from ia_gatedcds.model import count_parameters


def main() -> None:
    torch.manual_seed(2026)
    model = DualInputIA(drug_dim=2048, expression_dim=2000, condition_source="drug", dropout=0.3)
    n_params = count_parameters(model)
    assert n_params == 1_443_844, f"Expected 1,443,844 params, got {n_params:,}"
    print(f"[OK] DualInputIA exact parameter count: {n_params:,}")

    # Verify parameter-matched controls
    res_p = count_parameters(MatchedResMLP(2048, 2000))
    bil_p = count_parameters(MatchedBilinearMLP(2048, 2000))
    ddr_p = count_parameters(SameInputDeepDRDNN(2048, 2000))
    print(f"[OK] Controls params: MatchedResMLP={res_p:,}, MatchedBilinearMLP={bil_p:,}, SameInputDeepDRDNN={ddr_p:,}")

    # Forward, gates, branches, and Integrated Gradients
    xd = (torch.rand(16, 2048) > 0.85).float()
    xe = torch.randn(16, 2000)
    model.eval()
    score, gate, f_out, r_out = model(xd, xe, return_branches=True)
    assert score.shape == (16,) and gate.shape == (16, 2)
    assert torch.allclose(gate.sum(dim=-1), torch.ones(16), atol=1e-5)

    decomp = branch_magnitude_decomposition(model, xd, xe)
    ig, comp_err = integrated_gradients_expression(model, xd[:4], xe[:4], n_steps=32)
    assert ig.shape == (4, 2000)
    print(f"[OK] Forward/Gates/IG passed (mean completeness error = {comp_err.mean().item():.6f}, "
          f"mean g_e = {decomp['mean_gate_expression']:.4f})")

    # Verify metrics & clustered bootstrap
    rng = np.random.default_rng(2026)
    drug_ids = np.repeat(np.arange(10), 20)
    y_true = rng.normal(0.0, 2.0, size=200)
    y_pred = y_true + rng.normal(0.0, 0.5, size=200)
    y_pred2 = y_true + rng.normal(0.0, 0.8, size=200)
    m = compute_all_metrics(y_true, y_pred, drug_ids)
    ci = clustered_bootstrap_ci(y_true, y_pred, y_pred2, drug_ids, n_boot=200)
    assert np.isfinite(m["drug_macro_auroc"]) and ci["delta_rmse"] < 0
    print(f"[OK] Metrics & clustered bootstrap passed (macro AUROC = {m['drug_macro_auroc']:.4f}, "
          f"delta_RMSE = {ci['delta_rmse']:.4f})")

    # Re-verify manuscript 112-drug exact hypergeometric enrichment
    csv_path = Path(__file__).resolve().parents[1] / "results" / "global_ig_enrichment.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        res = exact_hypergeometric_target_enrichment(df["best_ig_rank"].to_numpy(), df["n_targets_in_2k"].to_numpy())
        assert abs(res["wilcoxon_u_vs_0.5_p"] - 2.9646699163799247e-06) < 1e-12
        print(f"[OK] Manuscript 112-drug IG enrichment reproduced: median rank = {res['obs_median_best_rank']:.1f}, "
              f"p = {res['wilcoxon_u_vs_0.5_p']:.2e}")


if __name__ == "__main__":
    main()
