"""Standalone interpretability script: 32-step Integrated Gradients, branch
magnitude decomposition, and target-count-matched hypergeometric enrichment.

Can also directly re-verify the manuscript's 112-drug global target enrichment
from `results/global_ig_enrichment.csv`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ia_gatedcds.interpretability import exact_hypergeometric_target_enrichment


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify exact target-count-matched IG enrichment.")
    parser.add_argument(
        "--enrichment-csv",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results" / "global_ig_enrichment.csv",
        help="Path to per-drug global IG enrichment CSV.",
    )
    parser.add_argument("--n-genes", type=int, default=2000)
    args = parser.parse_args()

    df = pd.read_csv(args.enrichment_csv)
    ig_res = exact_hypergeometric_target_enrichment(
        df["best_ig_rank"].to_numpy(),
        df["n_targets_in_2k"].to_numpy(),
        n_genes=args.n_genes,
    )
    corr_res = exact_hypergeometric_target_enrichment(
        df["best_corr_rank"].to_numpy(),
        df["n_targets_in_2k"].to_numpy(),
        n_genes=args.n_genes,
    )
    out = {"integrated_gradients": ig_res, "single_gene_pearson": corr_res}
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
