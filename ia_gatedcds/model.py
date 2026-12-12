"""Core IA-GatedCDS architecture (DualInputIA, 1,443,844 trainable parameters).

Exact implementation corresponding to Section 2.3 and Equations (2)-(4) of:
  "IA-GatedCDS: a lightweight interaction-aware gated framework for
   generalizable drug sensitivity prediction" (Briefings in Bioinformatics).
"""
from __future__ import annotations

import torch
from torch import nn

CHECKPOINT_FORMAT = "ia-dual-input-v1"


class MLPBlock(nn.Module):
    """Linear -> BatchNorm1d -> ReLU -> Dropout block."""

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.0, use_bn: bool = True):
        super().__init__()
        self.fc = nn.Linear(in_dim, out_dim)
        self.bn = nn.BatchNorm1d(out_dim) if use_bn else nn.Identity()
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.act(self.bn(self.fc(x))))


class Encoder(nn.Module):
    """Two-layer MLP encoder mapping raw modality features to latent embeddings."""

    def __init__(self, in_dim: int, hidden_dims: list[int], dropout: float = 0.2):
        super().__init__()
        layers = []
        prev = in_dim
        for h in hidden_dims:
            layers.append(MLPBlock(prev, h, dropout))
            prev = h
        self.net = nn.Sequential(*layers)
        self.out_dim = hidden_dims[-1] if hidden_dims else in_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DualInputIA(nn.Module):
    """IA-GatedCDS: Drug-conditioned bounded FiLM, interaction-aware dynamic
    gating, and a parallel multiplicative interaction residual head.

    Default configuration (drug_dim=2048, expression_dim=2000, embed_dim=128,
    dropout=0.3, film_bound=0.25) has exactly 1,443,844 trainable parameters.
    """

    def __init__(
        self,
        drug_dim: int = 2048,
        expression_dim: int = 2000,
        condition_source: str = "drug",
        dropout: float = 0.3,
        embed_dim: int = 128,
        film_bound: float | None = 0.25,
    ):
        super().__init__()
        if condition_source not in {"drug", "cell"}:
            raise ValueError(f"Unknown condition source: {condition_source}")
        self.condition_source = condition_source
        self.embed_dim = embed_dim
        self.film_bound = film_bound

        self.drug_encoder = Encoder(drug_dim, [2 * embed_dim, embed_dim], dropout)
        self.expression_encoder = Encoder(expression_dim, [2 * embed_dim, embed_dim], dropout)
        width = self.drug_encoder.out_dim

        # Bounded FiLM conditioning network C(h_d) -> [gamma, beta]
        self.condition = nn.Sequential(
            nn.Linear(width, width),
            nn.GELU(),
            nn.Linear(width, 2 * width),
        )

        # Interaction-aware dynamic gate G([z_d, z_e, z_d * z_e]) -> (g_d, g_e)
        self.gate_drug = nn.Linear(width, width)
        self.gate_expression = nn.Linear(width, width)
        self.gate = nn.Sequential(
            MLPBlock(3 * width, 2 * width, 0.2),
            nn.Linear(2 * width, 2),
        )

        # Main gated predictor head F
        self.predictor = nn.Sequential(
            MLPBlock(2 * width, 2 * width, dropout),
            MLPBlock(2 * width, width, dropout),
            MLPBlock(width, max(32, width // 2), dropout),
            nn.Linear(max(32, width // 2), 1),
        )

        # Parallel multiplicative interaction residual head R
        rank = width
        self.residual_drug = nn.Linear(width, rank, bias=False)
        self.residual_expression = nn.Linear(width, rank, bias=False)
        self.residual = nn.Sequential(
            nn.LayerNorm(rank),
            nn.Linear(rank, width),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(width, 1),
        )

        # Zero-initialize FiLM and residual output layers (identity start)
        for layer in (self.condition[-1], self.residual[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(
        self,
        drug: torch.Tensor,
        expression: torch.Tensor,
        return_gates: bool = False,
        return_branches: bool = False,
    ):
        d = self.drug_encoder(drug)
        e = self.expression_encoder(expression)
        source = d if self.condition_source == "drug" else e

        raw_cond = self.condition(source)
        if self.film_bound is not None:
            raw_cond = self.film_bound * raw_cond.tanh()
        gamma, beta = raw_cond.chunk(2, dim=-1)
        e_mod = (1.0 + gamma) * e + beta

        d_gate = self.gate_drug(d)
        e_gate = self.gate_expression(e_mod)
        gate = self.gate(torch.cat([d_gate, e_gate, d_gate * e_gate], dim=-1)).softmax(dim=-1)
        fused = torch.cat([gate[:, :1] * d, gate[:, 1:] * e_mod], dim=-1)

        interaction = self.residual_drug(d) * self.residual_expression(e_mod)
        f_out = self.predictor(fused).squeeze(-1)
        r_out = self.residual(interaction).squeeze(-1)
        score = f_out + r_out

        if return_branches:
            return score, gate, f_out, r_out
        if return_gates:
            return score, gate
        return score


def count_parameters(model: nn.Module) -> int:
    """Return total number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_dual_input_ia(path: str, device: str = "cpu"):
    """Load a serialized DualInputIA checkpoint bundle."""
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    if bundle.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"Expected checkpoint format {CHECKPOINT_FORMAT!r}")
    train_cfg = bundle.get("train_config", {})
    model = DualInputIA(
        drug_dim=bundle["input_widths"][0],
        expression_dim=bundle["input_widths"][1],
        condition_source=bundle.get("condition_source", "drug"),
        dropout=train_cfg.get("dropout", 0.3),
        embed_dim=train_cfg.get("embed_dim", 128),
        film_bound=train_cfg.get("film_bound", 0.25),
    )
    model.load_state_dict(bundle["model_state_dict"], strict=True)
    return model.to(device).eval(), bundle
