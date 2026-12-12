"""Same-input architectural controls and ablation variants (Section 2.4 & 3.3).

Includes:
  - Parameter-matched controls: MatchedResMLP (~1.58M), MatchedBilinearMLP (~1.41M)
  - Same-input DeepDR-DNN control (~2.70M)
  - Component ablations & mechanistic controls:
      PlainConcatMLP, StaticGateIA, NoFiLMIA, NoResidualIA,
      AdditiveResidualIA, ExpressionConditionedIA
"""
from __future__ import annotations

import torch
from torch import nn

from .model import DualInputIA, Encoder, MLPBlock


class MatchedResMLP(nn.Module):
    """Parameter-matched (~1.58M at w=128) residual MLP without FiLM, dynamic
    gating, or multiplicative bilinear interaction."""

    def __init__(self, drug_dim: int = 2048, expr_dim: int = 2000, embed_dim: int = 128, dropout: float = 0.3):
        super().__init__()
        w = embed_dim
        self.drug_encoder = Encoder(drug_dim, [2 * w, w], dropout)
        self.expression_encoder = Encoder(expr_dim, [2 * w, w], dropout)
        h = int(round(3.1 * w))
        self.in_proj = nn.Sequential(nn.Linear(2 * w, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(dropout))
        self.res_block = nn.Sequential(
            nn.Linear(h, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(h, h), nn.LayerNorm(h),
        )
        self.act = nn.GELU()
        self.head = nn.Sequential(
            MLPBlock(h, w, dropout),
            MLPBlock(w, max(32, w // 2), dropout),
            nn.Linear(max(32, w // 2), 1),
        )

    def forward(self, drug: torch.Tensor, expression: torch.Tensor) -> torch.Tensor:
        d = self.drug_encoder(drug)
        e = self.expression_encoder(expression)
        x = self.in_proj(torch.cat([d, e], dim=-1))
        x = self.act(x + self.res_block(x))
        return self.head(x).squeeze(-1)


class MatchedBilinearMLP(nn.Module):
    """Parameter-matched (~1.41M at w=128) bilinear product MLP without FiLM or
    dynamic gating."""

    def __init__(self, drug_dim: int = 2048, expr_dim: int = 2000, embed_dim: int = 128, dropout: float = 0.3):
        super().__init__()
        w = embed_dim
        self.drug_encoder = Encoder(drug_dim, [2 * w, w], dropout)
        self.expression_encoder = Encoder(expr_dim, [2 * w, w], dropout)
        self.u_drug = nn.Linear(w, w, bias=False)
        self.u_expr = nn.Linear(w, w, bias=False)
        h = int(round(2.75 * w))
        self.trunk = nn.Sequential(
            MLPBlock(3 * w, h, dropout),
            MLPBlock(h, 2 * w, dropout),
            MLPBlock(2 * w, w, dropout),
            MLPBlock(w, max(32, w // 2), dropout),
            nn.Linear(max(32, w // 2), 1),
        )

    def forward(self, drug: torch.Tensor, expression: torch.Tensor) -> torch.Tensor:
        d = self.drug_encoder(drug)
        e = self.expression_encoder(expression)
        prod = self.u_drug(d) * self.u_expr(e)
        return self.trunk(torch.cat([d, e, prod], dim=-1)).squeeze(-1)


class SameInputDeepDRDNN(nn.Module):
    """DeepDR-style dual-encoder DNN (~2.70M) trained on identical
    Morgan 2,048 + STRING Top-2,000 inputs."""

    def __init__(self, drug_dim: int = 2048, expr_dim: int = 2000, dropout: float = 0.2):
        super().__init__()
        self.drug_enc = nn.Sequential(
            nn.Linear(drug_dim, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(),
        )
        self.expr_enc = nn.Sequential(
            nn.Linear(expr_dim, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(256, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, drug: torch.Tensor, expression: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([self.drug_enc(drug), self.expr_enc(expression)], dim=-1)).squeeze(-1)


class PlainConcatMLP(nn.Module):
    """Ablation removing FiLM, dynamic gating, and residual interaction head R."""

    def __init__(self, drug_dim: int = 2048, expr_dim: int = 2000, embed_dim: int = 128, dropout: float = 0.3):
        super().__init__()
        w = embed_dim
        self.drug_encoder = Encoder(drug_dim, [2 * w, w], dropout)
        self.expression_encoder = Encoder(expr_dim, [2 * w, w], dropout)
        self.predictor = nn.Sequential(
            MLPBlock(2 * w, 2 * w, dropout),
            MLPBlock(2 * w, w, dropout),
            MLPBlock(w, max(32, w // 2), dropout),
            nn.Linear(max(32, w // 2), 1),
        )

    def forward(self, drug: torch.Tensor, expression: torch.Tensor) -> torch.Tensor:
        return self.predictor(torch.cat([self.drug_encoder(drug), self.expression_encoder(expression)], dim=-1)).squeeze(-1)


class StaticGateIA(DualInputIA):
    """Ablation replacing pair-specific dynamic gating with two fold-shared trainable scalars."""

    def __init__(self, drug_dim: int = 2048, expression_dim: int = 2000, dropout: float = 0.3, embed_dim: int = 128):
        super().__init__(drug_dim=drug_dim, expression_dim=expression_dim, dropout=dropout, embed_dim=embed_dim)
        self.static_logits = nn.Parameter(torch.zeros(2))

    def forward(self, drug: torch.Tensor, expression: torch.Tensor, return_gates: bool = False):
        d = self.drug_encoder(drug)
        e = self.expression_encoder(expression)
        gamma, beta = (0.25 * self.condition(d).tanh()).chunk(2, dim=-1)
        e_mod = (1.0 + gamma) * e + beta
        gate = self.static_logits.softmax(dim=0).unsqueeze(0).expand(d.size(0), -1)
        fused = torch.cat([gate[:, :1] * d, gate[:, 1:] * e_mod], dim=-1)
        interaction = self.residual_drug(d) * self.residual_expression(e_mod)
        score = (self.predictor(fused) + self.residual(interaction)).squeeze(-1)
        return (score, gate) if return_gates else score


class NoFiLMIA(DualInputIA):
    """Ablation removing drug-conditioned FiLM modulation."""

    def forward(self, drug: torch.Tensor, expression: torch.Tensor, return_gates: bool = False):
        d = self.drug_encoder(drug)
        e = self.expression_encoder(expression)
        d_gate, e_gate = self.gate_drug(d), self.gate_expression(e)
        gate = self.gate(torch.cat([d_gate, e_gate, d_gate * e_gate], dim=-1)).softmax(dim=-1)
        fused = torch.cat([gate[:, :1] * d, gate[:, 1:] * e], dim=-1)
        interaction = self.residual_drug(d) * self.residual_expression(e)
        score = (self.predictor(fused) + self.residual(interaction)).squeeze(-1)
        return (score, gate) if return_gates else score


class NoResidualIA(DualInputIA):
    """Ablation removing the parallel multiplicative interaction residual head R."""

    def forward(self, drug: torch.Tensor, expression: torch.Tensor, return_gates: bool = False):
        d = self.drug_encoder(drug)
        e = self.expression_encoder(expression)
        gamma, beta = (0.25 * self.condition(d).tanh()).chunk(2, dim=-1)
        e_mod = (1.0 + gamma) * e + beta
        d_gate, e_gate = self.gate_drug(d), self.gate_expression(e_mod)
        gate = self.gate(torch.cat([d_gate, e_gate, d_gate * e_gate], dim=-1)).softmax(dim=-1)
        fused = torch.cat([gate[:, :1] * d, gate[:, 1:] * e_mod], dim=-1)
        score = self.predictor(fused).squeeze(-1)
        return (score, gate) if return_gates else score


class AdditiveResidualIA(DualInputIA):
    """Mechanistic control replacing Hadamard product U_d(h_d) * U_e(h_e~) with addition."""

    def forward(self, drug: torch.Tensor, expression: torch.Tensor, return_gates: bool = False):
        d = self.drug_encoder(drug)
        e = self.expression_encoder(expression)
        gamma, beta = (0.25 * self.condition(d).tanh()).chunk(2, dim=-1)
        e_mod = (1.0 + gamma) * e + beta
        d_gate, e_gate = self.gate_drug(d), self.gate_expression(e_mod)
        gate = self.gate(torch.cat([d_gate, e_gate, d_gate * e_gate], dim=-1)).softmax(dim=-1)
        fused = torch.cat([gate[:, :1] * d, gate[:, 1:] * e_mod], dim=-1)
        interaction = self.residual_drug(d) + self.residual_expression(e_mod)
        score = (self.predictor(fused) + self.residual(interaction)).squeeze(-1)
        return (score, gate) if return_gates else score


class ExpressionConditionedIA(DualInputIA):
    """Mechanistic control conditioning FiLM on baseline cell expression h_e instead of h_d."""

    def __init__(self, drug_dim: int = 2048, expression_dim: int = 2000, dropout: float = 0.3, embed_dim: int = 128):
        super().__init__(
            drug_dim=drug_dim,
            expression_dim=expression_dim,
            condition_source="cell",
            dropout=dropout,
            embed_dim=embed_dim,
        )
