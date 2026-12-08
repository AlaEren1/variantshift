"""Losses. Score convention everywhere: higher score = more pathogenic.

Why a within-protein ranking loss: a per-gene additive offset to the score changes BCE (the model can
learn "this gene is mostly pathogenic") but cancels exactly in a loss defined on score *differences
within one protein*. Training only on such pairs therefore cannot be rewarded for learning the gene
prior. This is hypothesis H3 of the proposal, not an established improvement.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def bce_loss(score: torch.Tensor, y: torch.Tensor, prot: torch.Tensor, gene_balanced: bool = False) -> torch.Tensor:
    """Binary cross-entropy. If gene_balanced, every protein in the batch gets equal total weight
    (BRCA1/TP53-sized proteins do not dominate)."""
    per = F.binary_cross_entropy_with_logits(score, y, reduction="none")
    if not gene_balanced:
        return per.mean()
    n_prot = torch.bincount(prot).clamp(min=1).float()
    w = 1.0 / n_prot[prot]
    return (per * w).sum() / w.sum()


def within_protein_rank_loss(score: torch.Tensor, y: torch.Tensor, prot: torch.Tensor) -> torch.Tensor:
    """Mean over proteins of the mean softplus(-(s_path - s_benign)) over that protein's
    (pathogenic, benign) pairs. Proteins lacking one class contribute nothing. Returns 0 (with grad
    graph intact) if the batch has no valid pair."""
    same = prot[:, None] == prot[None, :]
    pair = same & (y[:, None] > 0.5) & (y[None, :] < 0.5)
    if not pair.any():
        return score.sum() * 0.0
    diff = score[:, None] - score[None, :]
    loss_pair = F.softplus(-diff)
    n_pairs = pair.sum(dim=1).float()  # pairs anchored at each pathogenic variant
    per_anchor = (loss_pair * pair).sum(dim=1)
    # per-protein mean over pairs
    n_prot = int(prot.max().item()) + 1
    num = torch.zeros(n_prot, device=score.device).index_add_(0, prot, per_anchor)
    den = torch.zeros(n_prot, device=score.device).index_add_(0, prot, n_pairs)
    valid = den > 0
    return (num[valid] / den[valid]).mean()


def combined_loss(kind: str, score, y, prot, rank_weight: float = 1.0) -> torch.Tensor:
    if kind == "bce":
        return bce_loss(score, y, prot)
    if kind == "gene_bce":
        return bce_loss(score, y, prot, gene_balanced=True)
    if kind == "rank":
        return within_protein_rank_loss(score, y, prot)
    if kind == "bce+rank":
        return bce_loss(score, y, prot) + rank_weight * within_protein_rank_loss(score, y, prot)
    raise ValueError(f"unknown loss {kind}")
