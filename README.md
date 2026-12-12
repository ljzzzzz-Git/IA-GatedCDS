# IA-GatedCDS

Official PyTorch implementation of:

> **IA-GatedCDS: a lightweight interaction-aware gated framework for generalizable drug sensitivity prediction**  
> Jizhou Lei, Yiming Hu, Yangyu Ou, Shuyue Zheng, Yichen Chi, Chunlong Zhang\*, and Ning Zhao\*  
> College of Computer and Control Engineering, Northeast Forestry University, Harbin, China  
> *(Submitted to Briefings in Bioinformatics)*

## Overview

**IA-GatedCDS** is a lightweight (`1,443,844` trainable parameters) dual-input neural framework for cancer drug response prediction ($\ln(\mathrm{IC}_{50}/1\,\mu\mathrm{M})$) that requires only two widely available modalities:

1. **Drug structures**: 2,048-bit binary Morgan fingerprints ($r = 2$, RDKit).
2. **Cell-line transcriptomes**: baseline RNA-seq expression ($\log_2(\mathrm{TPM}+1)$) of the top 2,000 STRING v12.0 (score $\ge 700$) high-degree genes, Z-score standardized strictly within each training fold.

Because it avoids 450K methylation and mutation inputs, IA-GatedCDS retains **100% sample coverage** across external cohorts (gCSI and CCLE) without imputation or sample exclusion. Its architecture combines:

- **Bounded drug-conditioned FiLM**: $[\gamma, \beta] = 0.25 \cdot \tanh(C(h_d))$, $\tilde{h}_e = (1 + \gamma) \odot h_e + \beta$ (zero-initialized identity start).
- **Interaction-aware dynamic gating**: $[g_d, g_e] = \mathrm{softmax}(G([z_d, z_e, z_d \odot z_e]))$, $h_{\mathrm{fuse}} = [g_d \cdot h_d, g_e \cdot \tilde{h}_e]$.
- **Parallel multiplicative interaction residual**: $\hat{y}_i = F(h_{\mathrm{fuse}}) + R(U_d(h_d) \odot U_e(\tilde{h}_e))$.

## Key Benchmark Results (Summary)

| Benchmark / Cohort | Primary Metric | IA-GatedCDS | Reference Baseline |
| :--- | :--- | :---: | :---: |
| **GDSC2 Mixed-set** (5-fold CV) | RMSE ↓ / Drug-macro AUROC ↑ | **0.9220** / **0.9670** | BANDRP: 0.9363 / 0.9664 |
| **GDSC2 Cell-blind** (5-fold CV) | RMSE ↓ / Drug-macro AUROC ↑ | **1.3085** / **0.8561** | DeepTTA: 1.3107 / 0.8527 |
| **GDSC2 Drug-blind** (5-fold CV) | Drug-macro PCC ↑ / AUROC ↑ | 0.6272 / 0.9073 | XGBoost: **0.6483** / **0.9158** |
| **gCSI External** (non-overlapping) | Drug-macro AUROC ↑ (full 437 cells) | **0.7308** | BANDRP (375 cells, 450K): 0.7204 |
| **CCLE External** (non-overlapping) | Drug-macro AUROC ↑ (full 468 cells) | **0.7557** | BANDRP (372 cells, 450K): 0.7244 |
| **112-drug IG Target Enrichment** | Median best target rank (2,000 genes) | **427.5** ($p = 2.96 \times 10^{-6}$) | Matched hypergeometric null: 782.0 |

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
│   ├── train.py              # Standalone training CLI (Adam lr=3e-4, 500-step warmup + cosine decay, batch=512)
│   ├── evaluate.py           # Standalone internal / external (gCSI, CCLE) evaluation CLI
│   ├── run_interpretability.py # Reproduces 112-drug target-count-matched hypergeometric enrichment
│   └── smoke_test.py         # End-to-end verification (exact param count, forward/IG, metrics, enrichment)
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

## Training & External Evaluation

Prepare a preprocessed `.npz` split containing `X_drug_train`, `X_expr_train`, `y_train`, `X_drug_val`, `X_expr_val`, `y_val` (and optional test arrays), then run:

```bash
# Train IA-GatedCDS (default BIB hyperparameters)
python scripts/train.py \
  --data path/to/gdsc2_fold0.npz \
  --out-dir runs/ia_gatedcds_fold0 \
  --model ia_gatedcds \
  --seed 2026

# Evaluate on an external cohort (gCSI / CCLE)
python scripts/evaluate.py \
  --checkpoint runs/ia_gatedcds_fold0/ia_gatedcds_seed2026.pt \
  --data path/to/gcsi_external.npz \
  --non-overlap-only \
  --out-json runs/ia_gatedcds_fold0/gcsi_metrics.json
```

## Data Sources

All datasets used in the study are publicly available from their original repositories:

- **GDSC2** (v8.5, 179,364 records, 874 cell lines, 227 drugs): https://www.cancerrxgene.org/
- **Cell Model Passports** (RSEM TPM RNA-seq, 23 March 2026 release): https://cellmodelpassports.sanger.ac.uk/
- **STRING v12.0** (human PPI network, combined score $\ge 700$): https://string-db.org/
- **gCSI 2019 v1** (5,379 quantifiable records via PharmacoGx / ORCESTRA): https://orcestra.ca/
- **CCLE / DepMap 24Q4 Public v1** (10,824 records): https://depmap.org/portal/

## License

This project is released under the [MIT License](LICENSE).
