"""IA-GatedCDS: Interaction-Aware Gated Framework for Cancer Drug Sensitivity Prediction."""

from .model import CHECKPOINT_FORMAT, DualInputIA, Encoder, MLPBlock, load_dual_input_ia
from .controls import (
    AdditiveResidualIA,
    ExpressionConditionedIA,
    MatchedBilinearMLP,
    MatchedResMLP,
    NoFiLMIA,
    NoResidualIA,
    PlainConcatMLP,
    SameInputDeepDRDNN,
    StaticGateIA,
)
from .metrics import (
    clustered_bootstrap_ci,
    compute_all_metrics,
    drug_macro_classification,
    drug_macro_pcc,
    within_drug_mse,
)
from .interpretability import (
    branch_magnitude_decomposition,
    exact_hypergeometric_target_enrichment,
    integrated_gradients_expression,
)

__all__ = [
    "CHECKPOINT_FORMAT",
    "MLPBlock",
    "Encoder",
    "DualInputIA",
    "load_dual_input_ia",
    "MatchedResMLP",
    "MatchedBilinearMLP",
    "SameInputDeepDRDNN",
    "PlainConcatMLP",
    "StaticGateIA",
    "NoFiLMIA",
    "NoResidualIA",
    "AdditiveResidualIA",
    "ExpressionConditionedIA",
    "drug_macro_pcc",
    "within_drug_mse",
    "drug_macro_classification",
    "compute_all_metrics",
    "clustered_bootstrap_ci",
    "integrated_gradients_expression",
    "exact_hypergeometric_target_enrichment",
    "branch_magnitude_decomposition",
]
