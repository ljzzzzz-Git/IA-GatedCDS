"""Align external expression and exclude exact structure–cell pairs in the selected training fold."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

from prepare_features import apply_zscore, pair_digest, smiles_to_morgan_fp


def pair_keys(frame):
    if frame[["smiles", "sanger_model_id"]].isna().any().any():
        raise ValueError("External matching requires curated structures and Sanger IDs")
    canonical = {}
    for smiles in frame.smiles.unique():
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or not mol.GetNumAtoms():
            raise ValueError(f"Invalid SMILES: {smiles}")
        canonical[smiles] = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    return pd.MultiIndex.from_arrays([frame.smiles.map(canonical), frame.sanger_model_id])


def prepare(args):
    with np.load(args.fold_data) as bundle:
        genes = bundle["selected_genes"]
        mean, sd = bundle["zscore_mean"], bundle["zscore_sd"]
        fold, regime = int(bundle["fold"]), str(bundle["regime"])
        training = bundle["train_idx"]
        if int(bundle["radius"]) != 2 or int(bundle["n_bits"]) != 2048:
            raise ValueError("This external protocol expects the paper's 2,048-bit radius-2 fingerprints")
        expected = bundle["source_pair_digest"].item()
    source = pd.read_csv(args.source).sort_values("response_row_id").reset_index(drop=True)
    if pair_digest(source) != expected:
        raise ValueError("Source records differ from the input used to generate the fold")
    target = pd.read_csv(args.target)
    if target.empty or not np.isfinite(target.ln_ic50.to_numpy(float)).all() or target.drug_name.isna().any():
        raise ValueError("Provide quantifiable responses with drug names")
    keep = ~pair_keys(target).isin(pair_keys(source.iloc[training]))
    expr = pd.read_csv(args.expression, index_col=0)
    cells = target["cell_id"] if "cell_id" in target else target["sanger_model_id"]
    if not expr.index.is_unique or not cells.isin(expr.index).all():
        raise ValueError("Expected one expression profile per external expression ID")
    indices = pd.Index(cells.unique())
    cell_rows = indices.get_indexer(cells)
    aligned = expr.reindex(index=indices, columns=genes).to_numpy(dtype=np.float32)
    if np.isnan(aligned).all(axis=1).any():
        raise ValueError("An entire expression profile is missing")
    filled = np.where(np.isfinite(aligned), aligned, mean)
    cohort_sd = filled.std(axis=0, ddof=1)
    cohort_sd = np.where(np.isfinite(cohort_sd) & (cohort_sd > 1e-6), cohort_sd, 1.0)
    alternative = (filled - filled.mean(axis=0)) / cohort_sd
    structures = target.smiles.drop_duplicates()
    fingerprints = dict(zip(structures, smiles_to_morgan_fp(structures.tolist())))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, X_drug=np.stack(target.smiles.map(fingerprints).tolist()),
                        X_expr=apply_zscore(aligned, mean, sd)[cell_rows],
                        X_expr_cohort=alternative[cell_rows], y=target.ln_ic50.to_numpy(float),
                        drug_ids=target.drug_name.to_numpy(dtype=str), non_overlap_mask=keep,
                        fold=fold, regime=regime)
    print(f"{regime} fold {fold}: {keep.sum()}/{len(target)} non-overlapping pairs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("fold-data", "source", "target", "expression", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    prepare(parser.parse_args())
