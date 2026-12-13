# IA-GatedCDS

Official PyTorch implementation of:

> **IA-GatedCDS: a lightweight interaction-aware gated framework for generalizable drug sensitivity prediction**
>
> Jizhou Lei, Yiming Hu, Yangyu Ou, Shuyue Zheng, Yichen Chi, Chunlong Zhang\*, and Ning Zhao\*
>
> School of Computer Science and Artificial Intelligence, Northeast Forestry University, Harbin, China

## Overview

**IA-GatedCDS** is a lightweight (`1,443,844` trainable parameters) dual-input neural framework for cancer drug response prediction ($\ln(\mathrm{IC}_{50}/1\,\mu\mathrm{M})$) that requires only two widely available modalities:

1. **Drug structures**: 2,048-bit binary Morgan fingerprints ($r = 2$, RDKit).
2. **Cell-line transcriptomes**: baseline RNA-seq expression ($\log_2(\mathrm{TPM}+1)$) of the top 2,000 STRING v12.0 (score $\ge 700$) high-degree genes, Z-score standardized strictly within each training fold.

IA-GatedCDS covers all 5,379 eligible gCSI records and 10,824 CCLE records. In gCSI, one of 2,000 genes (SPDYE11) was unavailable and was imputed with its source training-fold mean. CCLE covered all selected genes. Its architecture combines:

- **Bounded drug-conditioned FiLM**: $[\gamma, \beta] = 0.25 \cdot \tanh(C(h_d))$, $\tilde{h}_e = (1 + \gamma) \odot h_e + \beta$ (zero-initialized identity start).
- **Interaction-aware dynamic gating**: $[g_d, g_e] = \mathrm{softmax}(G([z_d, z_e, z_d \odot z_e]))$, $h_{\mathrm{fuse}} = [g_d \cdot h_d, g_e \cdot \tilde{h}_e]$.
- **Parallel multiplicative interaction residual**: $\hat{y}_i = F(h_{\mathrm{fuse}}) + R(U_d(h_d) \odot U_e(\tilde{h}_e))$.

## Key Benchmark Results (Summary)

| Benchmark / Cohort | Primary Metric | IA-GatedCDS | Reference Baseline |
| :--- | :--- | :---: | :---: |
| **GDSC2 Mixed-set** (5-fold CV) | RMSE ↓ / Drug-macro AUROC ↑ | **0.9220** / **0.9670** | BANDRP: 0.9363 / 0.9664 |
| **GDSC2 Cell-blind** (5-fold CV) | RMSE ↓ / Drug-macro AUROC ↑ | **1.3085** / **0.8561** | DeepTTA: 1.3107 / 0.8527 |
| **GDSC2 Drug-blind** (5-fold CV) | Drug-macro PCC ↑ / AUROC ↑ | 0.6272 / 0.9073 | XGBoost: **0.6483** / **0.9158** |
| **gCSI External** (non-overlapping) | Drug-macro AUROC ↑ (3,940–3,977 pairs) | **0.7308** | DeepCDR: 0.6889 |
| **CCLE External** (non-overlapping) | Drug-macro AUROC ↑ (9,118–9,176 pairs) | **0.7557** | DeepDR-DNN: 0.7380 |
| **112-drug IG Target Enrichment** | Median best target rank (2,000 genes) | **427.5** ($p = 2.96 \times 10^{-6}$) | Matched hypergeometric null: 782.0 |

BANDRP comparisons use a separate matched subset with measured 450K methylation (Table S5). Drug-macro AUROC was 0.7798 for IA-GatedCDS and 0.7550 for BANDRP on the same 4,687 gCSI records, and 0.7608 and 0.7383 on the same 8,575 CCLE records. These comparisons use a different denominator from the non-overlap results above.

## Repository Structure

```text
IA-GatedCDS/
├── ia_gatedcds/
│   ├── model.py              # Exact DualInputIA (1,443,844 params) & checkpoint loader
│   ├── controls.py           # Parameter-matched ResMLP / Bilinear MLP, Same-input DeepDR-DNN, & ablations
│   ├── metrics.py            # Drug-macro PCC (Eq. 6), Within-drug MSE (Eq. 7), Drug-macro AUROC/AUPR, clustered bootstrap CI
│   └── interpretability.py   # 32-step Integrated Gradients, completeness error, exact hypergeometric null test, |R| vs |F| decomposition
├── scripts/
│   ├── prepare_features.py   # Leakage-free Morgan FP, STRING top-2,000 gene selection, Z-score, & grouped 5-fold splits
│   ├── verify_splits.py      # Validate all 45 partitions against the archived assignments
│   ├── prepare_external.py   # Align expression and construct a source-fold-specific pair mask
│   ├── train.py              # Standalone training CLI (Adam lr=3e-4, 500-step warmup + cosine decay, batch=512)
│   ├── evaluate.py           # Standalone internal / external (gCSI, CCLE) evaluation CLI
│   ├── run_interpretability.py # Reproduces 112-drug target-count-matched hypergeometric enrichment
│   └── smoke_test.py         # End-to-end verification (exact param count, forward/IG, metrics, enrichment)
├── splits/                   # Fold assignments and SHA-256 manifest
├── results/                  # Frozen summary tables from the manuscript
├── requirements.txt
└── LICENSE
```

## Installation

Tested with Python `3.10.20` and PyTorch `2.5.1+cu121`:

```bash
git clone https://github.com/ljzzzzz-Git/IA-GatedCDS.git
cd IA-GatedCDS
pip install -r requirements.txt
```

## Quick Verification

Run the end-to-end smoke test (verifies the exact `1,443,844` parameter count, all parameter-matched controls, 32-step Integrated Gradients completeness, metrics, and reproduces the manuscript's 112-drug target enrichment $p = 2.96 \times 10^{-6}$):

```bash
python scripts/smoke_test.py
```

Re-run the exact target-count-matched hypergeometric null test directly on the published 112-drug IG enrichment table:

```bash
python scripts/run_interpretability.py
```

## Reproducing the grouped evaluation

The scripts start from harmonized CSVs. Obtain the original files from the providers below and follow the eligibility and identifier mapping rules in Supplementary Note S2. Raw assay files, third-party input matrices, and trained checkpoints are not bundled. Use only trusted checkpoints.

- `data/gdsc2.csv` contains `response_row_id,sanger_model_id,drug_name,smiles,ln_ic50`. The zero-based row ID refers to the filtered, harmonized table, not an Excel row number. Preserve replicate observations. Use the natural log of IC50 in micromolar units. Do not log values already on this scale.
- `data/expression.csv` contains one row per unique Sanger model ID (first column), one column per gene symbol, on the log2(TPM + 1) scale. Avoid an additional log transformation.
- `data/degree.csv` contains `gene,degree` for the STRING network. For each fold, gene filtering, selection and scaling use unique training cells only.

### Verify the assignments

[The split directory](splits/) contains three compressed CSVs without response values. Each has 179,364 rows in response-row-ID order, with one column per fold (0–4). Codes 0, 1 and 2 denote training, validation and test membership. Each record is tested exactly once per setting. [The manifest](splits/manifest.csv) gives counts and SHA-256 hashes of ordered zero-based row IDs encoded as little-endian signed 64-bit integers. Verification checks all 45 partitions. A mismatch should prompt a review of cohort membership, identifiers and row order before training.

```bash
python scripts/verify_splits.py data/gdsc2.csv
```

The grouping keys are (Sanger model ID, drug name) for `mixed_set`, Sanger model ID for `cell_blind` and drug name for `drug_blind`. The partition generator sorts unique groups and uses base seed 73191 with setting offsets 0, 1 and 2. Each outer fold holds out approximately 20% of groups for testing. Validation uses 10% of the remaining groups. The resulting proportions by group are approximately 72/8/20. Record counts vary with group sizes.

### Train and evaluate one source fold

```bash
python scripts/prepare_features.py --records-csv data/gdsc2.csv --expr-csv data/expression.csv --string-degree-csv data/degree.csv --out-dir folds --regime mixed_set
python scripts/train.py --data folds/mixed_set_fold0.npz --out-dir runs/mixed_set_fold0 --model ia_gatedcds --seed 2026
python scripts/evaluate.py --checkpoint runs/mixed_set_fold0/ia_gatedcds_seed2026.pt --data folds/mixed_set_fold0.npz --out-json runs/mixed_set_fold0/test.json
```

Preparation creates five fold bundles. Repeat training and evaluation with a separate output directory for each fold and setting. Keep the training base seed at 2026. The training script adds the fold index. The evaluation script reads the held-out test arrays from the fold bundle.

### Transfer without refitting

Supply `data/gcsi.csv` or its CCLE counterpart with `sanger_model_id,drug_name,smiles,ln_ic50` after harmonization. If expression uses local IDs, also provide `cell_id` as the expression key. Supply an explicit, curated matching ID for every cell. Map known aliases before matching and reserve unique cohort-specific IDs for unresolved cells. Missing IDs are rejected. The expression CSV uses the same layout and scale as the source matrix.

For gCSI, use the cell-line crosswalk to Sanger IDs, not a join of cell-line names to DepMap IDs. For CCLE, map DepMap IDs to Sanger IDs before comparing pairs. In this replay, 385 gCSI records (36 cell lines) and 22 CCLE records (one cell line) lacked a mapped Sanger ID. They were retained under cohort-specific identifiers. Non-overlap therefore means no identified match, and unresolved aliases could conceal additional overlap. The expected record counts for folds 0 through 4 are:

| Mixed-set source | 0 | 1 | 2 | 3 | 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| gCSI | 3944 | 3977 | 3943 | 3944 | 3940 |
| CCLE | 9176 | 9151 | 9142 | 9118 | 9130 |

```bash
python scripts/prepare_external.py --fold-data folds/mixed_set_fold0.npz --source data/gdsc2.csv --target data/gcsi.csv --expression data/gcsi_expression.csv --output folds/gcsi_mixed_set_fold0.npz
python scripts/evaluate.py --checkpoint runs/mixed_set_fold0/ia_gatedcds_seed2026.pt --data folds/gcsi_mixed_set_fold0.npz --non-overlap-only --out-json runs/mixed_set_fold0/gcsi_nonoverlap.json
```

Repeat preparation and evaluation for each source fold. Remove `--non-overlap-only` for the full cohort and give the output a different name. With the flag, a pair is excluded if its canonical isomeric SMILES and harmonized cell ID occur together in that source training fold. This is a pair exclusion, not a requirement that each drug and each cell be unseen. The flag requires a valid, nonempty mask. Use `--cohort-zscore` separately for the sensitivity analysis standardized over unique target cells. Report the mean and sample standard deviation across the five models, not five partitions of the target cohort.

### Interpretation

`scripts/run_interpretability.py` recomputes enrichment statistics from the archived 112-drug ranking table. It does not generate new gene attributions. Global rankings average absolute Integrated Gradients (IG) over up to 64 test cells per drug per fold. The separate venetoclax and erlotinib profiles in Table S13B use the 25 most sensitive test records per drug per fold. Signed IG in the supplementary tables refers to predicted log IC50. Negative values indicate a contribution toward lower predicted log IC50 relative to the expression baseline.

## Data Sources

All datasets used in the study are publicly available from their original repositories:

- **GDSC2** (v8.5, 179,364 records, 874 cell lines, 227 drugs): https://www.cancerrxgene.org/
- **Cell Model Passports** (RSEM TPM RNA-seq, 23 March 2026 release): https://cellmodelpassports.sanger.ac.uk/
- **STRING v12.0** (human PPI network, combined score $\ge 700$): https://string-db.org/
- **gCSI 2019 v1** (5,379 quantifiable records via PharmacoGx / ORCESTRA): https://orcestra.ca/
- **CCLE legacy pharmacology and DepMap 24Q4 Public v1 expression** (10,824 records): https://depmap.org/portal/

## License

This project is released under the [MIT License](LICENSE).
