"""Feature construction and leakage-free fold preprocessing for IA-GatedCDS.

Implements Section 2.1 and 2.2 of the Briefings in Bioinformatics manuscript:
  1. 2,048-bit binary Morgan fingerprints (radius 2) via RDKit from SMILES
  2. Fold-specific STRING v12.0 (combined score >= 700) top-2,000 high-degree
     gene selection among genes expressed (log2(TPM + 1) > 0) in >= 10% of
     unique training cell lines (ties broken alphabetically, then canonical
     alphabetical ordering)
  3. Training-fold per-gene mean imputation and sample-SD Z-score
     standardization applied without refitting to validation, test, and
     external cohorts
  4. Grouped five-fold partitioning (~72% / 8% / 20% train / val / test)
     for Mixed-set (by pair), Cell-blind (by cell line), and Drug-blind
     (by drug) regimes
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit


def smiles_to_morgan_fp(smiles_list: list[str], radius: int = 2, n_bits: int = 2048) -> np.ndarray:
    """Convert SMILES strings to a binary (N, n_bits) Morgan fingerprint matrix."""
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import AllChem

    RDLogger.DisableLog("rdApp.*")
    fps = np.zeros((len(smiles_list), n_bits), dtype=np.float32)
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            raise ValueError(f"Invalid SMILES at index {i}: {smi!r}")
        bv = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
        arr = np.zeros((n_bits,), dtype=np.int8)
        DataStructs.ConvertToNumpyArray(bv, arr)
        fps[i] = arr.astype(np.float32)
    return fps


def select_string_top_genes(
    train_expr_df: pd.DataFrame,
    string_degrees: dict[str, int],
    n_genes: int = 2000,
    min_expressed_frac: float = 0.10,
) -> list[str]:
    """Select top-N STRING high-degree genes expressed in >= 10% of unique
    training cell lines, ordered canonically alphabetically.

    Parameters
    ----------
    train_expr_df : DataFrame (n_unique_train_cells x n_all_genes)
        Baseline RNA-seq expression in log2(TPM + 1) for unique training cells.
    string_degrees : dict[str, int]
        Mapping from gene symbol to STRING v12.0 (score >= 700) network degree.
    """
    expressed_frac = (train_expr_df > 0).mean(axis=0)
    eligible = [
        g for g in train_expr_df.columns
        if expressed_frac[g] >= min_expressed_frac and string_degrees.get(g, 0) > 0
    ]
    # Descending STRING degree, alphabetical tie-break
    eligible.sort(key=lambda g: (-int(string_degrees[g]), str(g)))
    selected = eligible[:n_genes]
    # Canonical alphabetical ordering
    return sorted(selected)


def fit_zscore_params(train_expr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit per-gene training-fold mean and sample SD (ddof=1) ignoring NaNs."""
    mean = np.nanmean(train_expr, axis=0).astype(np.float32)
    mean = np.where(np.isfinite(mean), mean, 0.0)
    sd = np.nanstd(train_expr, axis=0, ddof=1).astype(np.float32)
    sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
    return mean, sd


def apply_zscore(expr: np.ndarray, mean: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """Impute missing expression with training-fold mean and Z-score standardize."""
    out = np.where(np.isfinite(expr), expr, mean[None, :])
    return ((out - mean[None, :]) / sd[None, :]).astype(np.float32)


def make_grouped_splits(
    records_df: pd.DataFrame,
    regime: str = "mixed_set",
    n_folds: int = 5,
    val_ratio: float = 0.10,
    seed: int = 2026,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Generate grouped 5-fold (~72% / 8% / 20%) train/val/test index tuples.

    Expected columns in `records_df`: `cell_id`, `drug_id`.
    """
    if regime == "mixed_set":
        groups = (records_df["cell_id"].astype(str) + "__" + records_df["drug_id"].astype(str)).to_numpy()
    elif regime == "cell_blind":
        groups = records_df["cell_id"].astype(str).to_numpy()
    elif regime == "drug_blind":
        groups = records_df["drug_id"].astype(str).to_numpy()
    else:
        raise ValueError(f"Unknown regime: {regime!r}")

    gkf = GroupKFold(n_splits=n_folds)
    splits = []
    for fold, (dev_idx, test_idx) in enumerate(gkf.split(records_df, groups=groups)):
        gss = GroupShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed + fold)
        tr_rel, va_rel = next(gss.split(dev_idx, groups=groups[dev_idx]))
        splits.append((dev_idx[tr_rel], dev_idx[va_rel], test_idx))
    return splits


def build_fold_npz(
    records_csv: Path,
    expr_csv: Path,
    string_degree_csv: Path,
    out_dir: Path,
    regime: str = "mixed_set",
    n_genes: int = 2000,
    radius: int = 2,
    n_bits: int = 2048,
    n_folds: int = 5,
    seed: int = 2026,
) -> None:
    """Build leakage-free `.npz` bundles for all folds of a given split regime."""
    out_dir.mkdir(parents=True, exist_ok=True)
    records = pd.read_csv(records_csv)
    expr_df = pd.read_csv(expr_csv, index_col=0)
    deg_df = pd.read_csv(string_degree_csv)
    string_degrees = dict(zip(deg_df["gene"].astype(str), deg_df["degree"].astype(int)))

    uniq_drugs = records[["drug_id", "smiles"]].drop_duplicates("drug_id")
    fp_mat = smiles_to_morgan_fp(uniq_drugs["smiles"].tolist(), radius=radius, n_bits=n_bits)
    drug_to_fp = dict(zip(uniq_drugs["drug_id"], fp_mat))

    splits = make_grouped_splits(records, regime=regime, n_folds=n_folds, seed=seed)
    for fold, (tr_idx, va_idx, te_idx) in enumerate(splits):
        tr_cells = records.iloc[tr_idx]["cell_id"].unique()
        selected_genes = select_string_top_genes(expr_df.loc[tr_cells], string_degrees, n_genes=n_genes)
        mean, sd = fit_zscore_params(expr_df.loc[tr_cells, selected_genes].to_numpy(dtype=np.float32))

        def pack(idx: np.ndarray):
            sub = records.iloc[idx]
            xd = np.stack([drug_to_fp[d] for d in sub["drug_id"]], axis=0)
            xe_raw = expr_df.loc[sub["cell_id"].to_numpy(), selected_genes].to_numpy(dtype=np.float32)
            xe = apply_zscore(xe_raw, mean, sd)
            y = sub["ln_ic50"].to_numpy(dtype=np.float32)
            return xd, xe, y, sub["drug_id"].to_numpy()

        xd_tr, xe_tr, y_tr, _ = pack(tr_idx)
        xd_va, xe_va, y_va, _ = pack(va_idx)
        xd_te, xe_te, y_te, drug_te = pack(te_idx)

        np.savez_compressed(
            out_dir / f"{regime}_fold{fold}.npz",
            X_drug_train=xd_tr, X_expr_train=xe_tr, y_train=y_tr,
            X_drug_val=xd_va, X_expr_val=xe_va, y_val=y_va,
            X_drug_test=xd_te, X_expr_test=xe_te, y_test=y_te,
            drug_ids_test=drug_te,
            selected_genes=np.array(selected_genes),
            zscore_mean=mean,
            zscore_sd=sd,
        )
        print(f"[Saved] {out_dir / f'{regime}_fold{fold}.npz'} "
              f"(train={len(tr_idx)}, val={len(va_idx)}, test={len(te_idx)}, genes={len(selected_genes)})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build leakage-free IA-GatedCDS fold .npz files.")
    parser.add_argument("--records-csv", type=Path, required=True, help="CSV with columns: cell_id, drug_id, smiles, ln_ic50")
    parser.add_argument("--expr-csv", type=Path, required=True, help="CSV indexed by cell_id with log2(TPM+1) gene columns")
    parser.add_argument("--string-degree-csv", type=Path, required=True, help="CSV with columns: gene, degree (STRING v12.0 >= 700)")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--regime", type=str, default="mixed_set", choices=["mixed_set", "cell_blind", "drug_blind"])
    parser.add_argument("--n-genes", type=int, default=2000)
    parser.add_argument("--radius", type=int, default=2)
    parser.add_argument("--n-bits", type=int, default=2048)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    build_fold_npz(**vars(args))


if __name__ == "__main__":
    main()
