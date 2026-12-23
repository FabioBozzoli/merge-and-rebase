"""
Steer rebase method: few-shot feature-space steering (ported from steer4rebase).

Unlike the other rebase methods in this package, ``steer`` does not transport a
weight-space task-vector delta. It learns, from a tiny few-shot support set, a
correction to the target model B's pooled visual feature that makes B behave
like a fine-tuned source model A, without ever touching B's weights. Only
``global_ridge`` is a pure linear map on B's final feature (foldable into a
weight delta, and ``proj_ridge`` does fold it into B's ``visual.proj``: P <- P + dP, with dP a ridge
from the input h of ``visual.proj`` to the global_ridge target rescaled by ||h P|| per example, so that
normalize(h (P + dP)) = normalize(f_B + T); feature-space correction only); ``global_mlp`` (nonlinear), ``block_ridge`` and ``concat_ridge``
(built from B's *intermediate* per-block activations; the latter is one ridge
on their concatenation) cannot be expressed as a weight delta
under any approximation. So this method does not implement the ``transport()``
weight-delta contract meaningfully -- ``vision_rebase.py`` special-cases
``method_name == "steer"`` (mirroring its existing transfusion_mode/
theseus_like_method special-casing) and applies the correction by wrapping the
target classifier's forward pass instead of adding a state-dict delta.

Two phases, mirroring stage1.py/stage2.py/data.py/linearize.py from
steer4rebase (https://github.com internal repo at rebasin_linear/steer4rebase):

  - ``prepare()``: compute-or-load-from-disk-cache A's and B's features (Stage 0,
    replaces steer4rebase's external bea_utils.py feature collection), fit
    Stage 1 (head-aware logit-space correction) and the selected Stage 2
    predictor (global_ridge / global_mlp / block_ridge / concat_ridge).
  - ``apply_correction()`` / the eval-time hook wrapper in vision_rebase.py:
    apply the fitted Stage 2 predictor to B's real forward-pass activations.
"""
from __future__ import annotations

import math
import os
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call, jvp
from torch.utils.data import DataLoader, Subset

from ...models.openclip_classifier import zero_shot_logits_from_features
from ...utils.linearization import LinearizedModule, forward_ad_safe_attention_context
from ..base import TensorDict
from ..registry import register
from . import closed_form_distillation as cfd

_LINEARIZED_PARAM_PATTERN = re.compile(r"(?:^|.*\.)(params0|delta)\.(\d+)$")


def is_linearized_checkpoint(state_dict: Mapping[str, Any]) -> bool:
    """True for a steer4rebase LinearizedModelV2 checkpoint.

    Such a checkpoint stores weights as two positionally-indexed
    ``nn.ParameterList``s -- ``params0`` (frozen pretrained weights) and
    ``delta`` (the trained tangent directions) -- instead of a normal CLIP
    state dict, so key-based alignment cannot load it.
    """
    return any(_LINEARIZED_PARAM_PATTERN.match(str(k)) for k in state_dict)


def reconstruct_linearized_checkpoint(
    state_dict: Mapping[str, Any], pretrained_model: nn.Module
) -> dict[str, torch.Tensor]:
    """
    Rebuild absolute finetuned weights from a LinearizedModelV2 checkpoint.

    ``LinearizedModelV2`` keeps ``parameter_names`` as a plain tuple attribute,
    so it is absent from the saved state dict and the index -> parameter-name
    mapping has to be recovered. ``params0`` holds the pretrained weights, so
    each index is resolved by matching it exactly against the pretrained
    model's parameters (unique tensors, hence unambiguous), and the finetuned
    weight is ``params0[i] + delta[i]``. Indices that match nothing (e.g. text
    tower parameters absent from this model) are skipped.
    """
    params0: dict[int, torch.Tensor] = {}
    deltas: dict[int, torch.Tensor] = {}
    for key, value in state_dict.items():
        match = _LINEARIZED_PARAM_PATTERN.match(str(key))
        if match is None or not isinstance(value, torch.Tensor):
            continue
        (params0 if match.group(1) == "params0" else deltas)[int(match.group(2))] = value

    if not params0:
        raise ValueError("steer: no 'params0' entries found in the linearized checkpoint.")
    if set(params0) != set(deltas):
        raise ValueError(
            f"steer: linearized checkpoint has mismatched params0/delta indices "
            f"({len(params0)} vs {len(deltas)})."
        )

    named = list(pretrained_model.named_parameters())
    by_shape: dict[tuple[int, ...], list[int]] = {}
    for position, (_, param) in enumerate(named):
        by_shape.setdefault(tuple(param.shape), []).append(position)

    out: dict[str, torch.Tensor] = {}
    used: set[int] = set()
    for index in sorted(params0):
        base = params0[index]
        for position in by_shape.get(tuple(base.shape), []):
            if position in used:
                continue
            name, param = named[position]
            if torch.equal(param.detach().cpu().to(base.dtype), base.cpu()):
                used.add(position)
                out[name] = (base + deltas[index]).to(param.dtype)
                break

    if not out:
        raise ValueError(
            "steer: could not match any linearized checkpoint parameter against the pretrained model. "
            "The checkpoint's params0 do not correspond to this source model's pretrained weights."
        )
    return out


def _l2_normalize(x: torch.Tensor) -> torch.Tensor:
    """
    L2-normalize the final pooled visual feature. Mirrors steer4rebase's
    LinearizedModelV2.forward_base_with_activations, which explicitly
    L2-normalizes the model's output before it is ever used in Stage 1/2 --
    the whole method is fit and evaluated in unit-norm CLIP embedding space,
    matching the standard zero-shot classification convention (normalize,
    then dot with the text head). Only the final global feature is
    normalized this way; intermediate per-block activations (used only as
    block_ridge regression inputs) are left raw, matching the original.
    """
    return F.normalize(x, dim=-1)

# --------------------------------------------------------------------------
# A. Stage 1 / Stage 2 math, ported near-verbatim from stage1.py / stage2.py
# --------------------------------------------------------------------------


def _energy_truncated_pinv(matrix: torch.Tensor, energy_threshold: float) -> tuple[torch.Tensor, int, int]:
    """
    Pseudo-inverse keeping only the leading singular values that carry ``energy_threshold`` of their sum.

    With singular values s_1 >= ... >= s_r (numerically zero ones dropped with ``torch.linalg.pinv``'s
    default tolerance), keeps the smallest k with sum_{i<=k} s_i / sum_i s_i >= energy_threshold, so the
    retained rank adapts to the spectrum: all of it when every direction matters, fewer when the tail is
    negligible. ``energy_threshold=1.0`` reproduces ``torch.linalg.pinv``. Returns (pinv, k, r).
    """
    if not 0.0 < energy_threshold <= 1.0:
        raise ValueError(f"steer stage1 energy threshold must be in (0, 1], got {energy_threshold}")
    u, s, vh = torch.linalg.svd(matrix, full_matrices=False)
    tolerance = max(matrix.shape) * torch.finfo(s.dtype).eps * (float(s[0]) if s.numel() else 0.0)
    rank = int((s > tolerance).sum())
    if rank == 0:
        raise ValueError("steer stage1: the support-set delta matrix has no non-zero singular value.")
    kept = s[:rank]
    cumulative = torch.cumsum(kept, dim=0) / kept.sum()
    k = min(int((cumulative < energy_threshold).sum()) + 1, rank)
    pinv = vh[:k].T @ torch.diag(1.0 / s[:k]) @ u[:, :k].T
    return pinv, k, rank


def _stage1_projection(
    *,
    f_a: torch.Tensor,
    delta_a: torch.Tensor,
    w_a: torch.Tensor,
    f_b: torch.Tensor,
    w_b: torch.Tensor,
    selected: torch.Tensor,
    regularization: float,
    regularization_mode: str = "transported",
    energy_threshold: float = 0.99,
) -> tuple[torch.Tensor, int, int]:
    """
    Fit the Stage 1 logit correction map.

    ``regularization_mode="transported"`` preserves the original objective,
    whose penalty is ``lambda * ||R D_A||_F^2``.  The support-set delta is
    inverted with ``_energy_truncated_pinv`` and the unregularized solution is
    shrunk by ``1 / (1 + lambda)``.

    ``regularization_mode="standard"`` instead solves standard matrix ridge,
    ``||E - R D_A||_F^2 + lambda * ||R||_F^2``, using the primal or dual
    closed form according to the smaller system.

    Returns the map plus the kept and full rank.  Standard ridge does not
    truncate singular values, so its kept rank equals its full numerical rank.
    """
    if regularization < 0:
        raise ValueError("steer stage1 regularization must be non-negative")
    if regularization_mode not in {"transported", "standard"}:
        raise ValueError("steer stage1 regularization_mode must be 'transported' or 'standard'")
    residual = (f_a[selected] + delta_a[selected]) @ w_a.T - f_b[selected] @ w_b.T
    support_delta = delta_a[selected]

    if regularization_mode == "transported":
        pinv, kept_rank, rank = _energy_truncated_pinv(support_delta, energy_threshold)
        logit_map = pinv @ residual
        return (logit_map / (1.0 + regularization)).T, kept_rank, rank

    rank = int(torch.linalg.matrix_rank(support_delta))
    if regularization == 0:
        # The closed-form systems need not be invertible at lambda=0.  The
        # Moore-Penrose solution is the corresponding minimum-norm least-
        # squares solution and keeps zero regularization useful for ablations.
        logit_map = torch.linalg.pinv(support_delta) @ residual
        return logit_map.T, rank, rank

    n, dimension = support_delta.shape
    if n <= dimension:
        # Dual form: R^T = D_A^T (D_A D_A^T + lambda I)^-1 E^T.
        eye = torch.eye(n, dtype=support_delta.dtype, device=support_delta.device)
        logit_map = support_delta.T @ torch.linalg.solve(
            support_delta @ support_delta.T + regularization * eye,
            residual,
        )
    else:
        # Primal form: R^T = (D_A^T D_A + lambda I)^-1 D_A^T E^T.
        eye = torch.eye(dimension, dtype=support_delta.dtype, device=support_delta.device)
        logit_map = torch.linalg.solve(
            support_delta.T @ support_delta + regularization * eye,
            support_delta.T @ residual,
        )
    return logit_map.T, rank, rank


def _stage1_target_corrections(
    *,
    f_a: torch.Tensor,
    delta_a: torch.Tensor,
    w_a: torch.Tensor,
    f_b: torch.Tensor,
    w_b: torch.Tensor,
    delta_a_test: torch.Tensor,
    selected: torch.Tensor,
    regularization: float,
    regularization_mode: str = "transported",
    energy_threshold: float = 0.99,
    correction_space: str = "feature",
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Return train and test target corrections in B's feature space.

    ``correction_space="logit"`` instead returns them in logit space ([n, C]), skipping ``pinv(w_b)``.
    """
    logit_map, _, _ = _stage1_projection(
        f_a=f_a,
        delta_a=delta_a,
        w_a=w_a,
        f_b=f_b,
        w_b=w_b,
        selected=selected,
        regularization=regularization,
        regularization_mode=regularization_mode,
        energy_threshold=energy_threshold,
    )
    if correction_space == "logit":
        return delta_a[selected] @ logit_map.T, delta_a_test @ logit_map.T
    p_b = torch.linalg.pinv(w_b)
    train_target = delta_a[selected] @ logit_map.T @ p_b.T
    test_target = delta_a_test @ logit_map.T @ p_b.T
    return train_target, test_target


def _ridge(features: torch.Tensor, targets: torch.Tensor, regularization: float) -> torch.Tensor:
    if regularization <= 0:
        raise ValueError("steer ridge regularization must be positive")
    n, dimension = features.shape
    eye = torch.eye(n if n <= dimension else dimension, dtype=features.dtype)
    if n <= dimension:
        return features.T @ torch.linalg.solve(features @ features.T + regularization * eye, targets)
    return torch.linalg.solve(features.T @ features + regularization * eye, features.T @ targets)


# ``stage1_mode`` (opt-in, default "delta_projection" = the original two-stage steer).
# "logit_distill" is linear probe distillation, a baseline/ablation and NOT steer: it skips
# Stage 1 and fits, with one ridge on B's final feature, the support-set logit residual
#   min_L ||H_A^ft T_A - (H_B T_B + H_B L)||^2 + lambda ||L||^2,
# i.e. a new head T_B + L shrunk towards B's zero-shot head T_B.
_STAGE1_MODES = frozenset({"delta_projection", "logit_distill"})


def _logit_distill_residual(
    *, f_a: torch.Tensor, delta_a: torch.Tensor, w_a: torch.Tensor, f_b: torch.Tensor, w_b: torch.Tensor
) -> torch.Tensor:
    """Logit residual ``E = (f_A + delta_A) W_A^T - f_B W_B^T`` (A fine-tuned minus B zero-shot, no head biases).

    Same expression as the ``residual`` of ``_stage1_projection``; it is the regression target of
    ``stage1_mode="logit_distill"``.
    """
    return (f_a + delta_a) @ w_a.T - f_b @ w_b.T


def _ridge_or_pinv(features: torch.Tensor, targets: torch.Tensor, regularization: float, scaling: str = "none") -> tuple[torch.Tensor, float]:
    """Ridge ``argmin_L ||targets - features L||^2 + lambda_eff ||L||^2`` for ``stage1_mode="logit_distill"``.

    ``scaling="trace"`` uses ``lambda_eff = regularization * tr(X X^T) / n`` (dimensionless lambda; it is 1 x lambda
    for L2-normalized features). ``lambda_eff == 0`` returns the minimum-norm least-squares solution ``pinv(X) Y``.
    Returns the coefficient and ``lambda_eff``.
    """
    if regularization < 0:
        raise ValueError("steer logit_distill ridge_lambda must be non-negative")
    if scaling not in {"none", "trace"}:
        raise ValueError("steer global_ridge_lambda_scaling must be 'none' or 'trace'")
    effective = float(regularization)
    if scaling == "trace":
        effective *= float(features.square().sum() / features.shape[0])
    if effective == 0.0:
        return torch.linalg.pinv(features) @ targets, 0.0
    return _ridge(features, targets, effective), effective


class _ResidualMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.LeakyReLU(), nn.Linear(hidden_dim, output_dim))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.network(value)


def _fit_global_mlp(
    train_features: torch.Tensor,
    train_target: torch.Tensor,
    *,
    seed: int,
    epochs: int = 100,
    hidden_dim: int = 1024,
) -> _ResidualMLP:
    torch.manual_seed(seed)
    model = _ResidualMLP(train_features.shape[1], hidden_dim, train_target.shape[1]).double()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        loss = (model(train_features) - train_target).square().mean()
        loss.backward()
        optimizer.step()
    model.eval()
    return model


def _fit_block_ridge(
    blocks_train: Mapping[int, torch.Tensor],
    train_targets: torch.Tensor,
    *,
    selected: torch.Tensor,
    regularization: float,
    mode: str,
    rho: float = 0.9,
    regularization_scaling: str = "none",
) -> list[torch.Tensor]:
    """
    Fit per-block ridge coefficients, chained with a smoothed-residual carry.

    ``train_targets`` has shape [n_selected, num_blocks, d_B]. Fitting is
    self-contained (depends only on train-side data), so the resulting
    coefficients can be applied to *any* new block activations at predict
    time -- this is the split-fit/predict factoring of steer4rebase's
    stage2.block_ridge (which fits and predicts in a single call).

    ``regularization_scaling="trace"`` fits block ``b`` with
    ``regularization * tr(X_b X_bᵀ) / n``, i.e. relative to the mean eigenvalue
    of that block's Gram matrix. A single absolute ``regularization`` cannot suit
    every block when their activation scales differ: t5's un-normalized residual
    stream grows by orders of magnitude with depth, so ``regularization=1`` is
    negligible on deep blocks (they interpolate the support) while still biting
    on the final, layer-normed one. Trace scaling makes ``regularization`` a
    dimensionless sweep parameter with comparable effective shrinkage across blocks.
    """
    if mode not in {"independent", "smoothed_residual"}:
        raise ValueError(f"Unknown steer block_ridge mode: {mode}")
    if mode == "smoothed_residual" and not 0.0 <= rho <= 1.0:
        raise ValueError("steer block_ridge rho must be in [0, 1]")
    if regularization_scaling not in {"none", "trace"}:
        raise ValueError(f"Unknown steer block_ridge regularization_scaling: {regularization_scaling}")

    num_blocks = train_targets.shape[1]
    state = torch.zeros_like(train_targets[:, 0])
    coefficients: list[torch.Tensor] = []
    for block_id in range(num_blocks):
        x_train = blocks_train[block_id][selected]
        local_target = train_targets[:, block_id]
        compensation = rho * state if mode == "smoothed_residual" else torch.zeros_like(state)
        fitted_target = local_target + compensation
        block_regularization = regularization
        if regularization_scaling == "trace":
            block_regularization = regularization * float(x_train.square().sum()) / x_train.shape[0]
        coefficient = _ridge(x_train, fitted_target, block_regularization)
        coefficients.append(coefficient)
        if mode == "smoothed_residual":
            block_train_prediction = x_train @ coefficient
            state = compensation + local_target - block_train_prediction
    return coefficients


def _block_ridge_error_profile(
    coefficients: Sequence[torch.Tensor],
    blocks: Mapping[int, torch.Tensor],
    targets: torch.Tensor,
    head: torch.Tensor | None = None,
) -> dict[str, list[float]]:
    """
    Per-block residual errors of a fitted block ridge chain, as raw Frobenius norms
    over the samples (not divided by anything, so they scale with sqrt(n_samples)).

    ``local``: ||T_b - X_b C_b|| (error of block b alone).
    ``cumulative``: ||sum_{k<=b}(T_k - X_k C_k)|| (error left after b blocks, i.e. what
    smoothing is meant to keep from accumulating).
    ``target_cumulative``: ||sum_{k<=b} T_k|| (norm of the true target accumulated up to b; independent of
    the fitted mode, so dividing ``cumulative`` by it gives the relative error of the partial sum).

    When ``head`` (the target linear head ``w_b``, shape [K, D_B]) is given, the same three quantities are also
    reported in logit space (``logit_local``, ``logit_cumulative``, ``logit_target_cumulative``), i.e. the
    errors/targets are multiplied by ``head.T`` before taking the norm.
    """
    local: list[float] = []
    cumulative: list[float] = []
    target_cumulative: list[float] = []
    logit_local: list[float] = []
    logit_cumulative: list[float] = []
    logit_target_cumulative: list[float] = []
    device = coefficients[0].device  # coefficients live on the compute device; cached tensors may be on CPU
    head_t = None if head is None else head.to(device=device, dtype=coefficients[0].dtype).T
    err_sum = torch.zeros_like(targets[:, 0], device=device)
    target_sum = torch.zeros_like(targets[:, 0], device=device)
    for block_id, coefficient in enumerate(coefficients):
        target_b = targets[:, block_id].to(device)
        err = target_b - blocks[block_id].to(device) @ coefficient
        err_sum = err_sum + err
        target_sum = target_sum + target_b
        local.append(float(err.norm()))
        cumulative.append(float(err_sum.norm()))
        target_cumulative.append(float(target_sum.norm()))
        if head_t is not None:
            logit_local.append(float((err @ head_t).norm()))
            logit_cumulative.append(float((err_sum @ head_t).norm()))
            logit_target_cumulative.append(float((target_sum @ head_t).norm()))
    profile = {"local": local, "cumulative": cumulative, "target_cumulative": target_cumulative}
    if head_t is not None:
        profile.update(
            logit_local=logit_local,
            logit_cumulative=logit_cumulative,
            logit_target_cumulative=logit_target_cumulative,
        )
    return profile


def _predict_block_ridge(coefficients: Sequence[torch.Tensor], block_activations: Mapping[int, torch.Tensor]) -> torch.Tensor:
    prediction = None
    for block_id, coefficient in enumerate(coefficients):
        contribution = block_activations[block_id] @ coefficient
        prediction = contribution if prediction is None else prediction + contribution
    if prediction is None:
        raise ValueError("steer block_ridge has no fitted blocks.")
    return prediction


_BLOCK_PAIRINGS = frozenset({"identity", "reversed", "random"})


def _block_pairing_permutation(num_blocks: int, pairing: str, seed: int | None = None) -> torch.Tensor:
    """
    Permutation ``perm`` re-pairing block ridge inputs with targets: input block ``b`` regresses target ``perm[b]``.

    ``identity`` keeps the natural pairing, ``reversed`` pairs block ``b`` with ``num_blocks - 1 - b`` and
    ``random`` draws a uniform permutation from a private generator seeded with ``seed`` (so it does not
    depend on, nor perturb, the global RNG state). The fit itself (carry order, residual state, rho) is
    unchanged: it still runs over input blocks in order, only the target assigned to each block changes.
    """
    if pairing not in _BLOCK_PAIRINGS:
        raise ValueError(f"steer block_pairing must be one of: {sorted(_BLOCK_PAIRINGS)}")
    if pairing == "identity":
        return torch.arange(num_blocks)
    if pairing == "reversed":
        return torch.arange(num_blocks).flip(0)
    if seed is None:
        raise ValueError("steer block_pairing='random' requires an explicit block_pairing_seed")
    generator = torch.Generator().manual_seed(int(seed))
    return torch.randperm(num_blocks, generator=generator)


def _fit_concat_ridge(
    blocks_train: Mapping[int, torch.Tensor],
    train_target: torch.Tensor,
    *,
    regularization: float,
    regularization_scaling: str = "none",
) -> tuple[list[torch.Tensor], dict[str, Any]]:
    """
    Fit a single ridge from the concatenation of all target blocks to ``train_target``.

    Each block ``X_b`` (rows already restricted to the support set) is divided
    by ``s_b = sqrt(tr(X_b X_bᵀ) / n)`` before concatenation, so every block
    enters with unit mean squared norm: raw residual activations grow with
    depth while the final feature is L2-normalized, and an unscaled penalty
    would shrink the blocks unevenly. ``regularization_scaling="trace"``
    further multiplies the penalty by ``tr(X Xᵀ) / n`` of the scaled
    concatenation (= number of blocks).

    The solution ``W`` is split by block rows with ``s_b`` folded in
    (``W_b = W[rows_b] / s_b``), so ``_predict_block_ridge`` on raw block
    activations returns exactly ``X_scaled @ W``.
    """
    if regularization_scaling not in {"none", "trace"}:
        raise ValueError(f"Unknown steer concat_ridge regularization_scaling: {regularization_scaling}")
    block_ids = sorted(blocks_train)
    if block_ids != list(range(len(block_ids))):
        raise ValueError(f"steer concat_ridge expects contiguous block ids from 0, got {block_ids}")
    n = train_target.shape[0]
    scales = [
        float(blocks_train[b].square().sum().div(n).sqrt().clamp_min(1e-12)) for b in block_ids
    ]
    features = torch.cat([blocks_train[b] / scale for b, scale in zip(block_ids, scales)], dim=1)
    effective_regularization = regularization
    if regularization_scaling == "trace":
        effective_regularization = regularization * float(features.square().sum()) / n
    coefficient = _ridge(features, train_target, effective_regularization)
    coefficients: list[torch.Tensor] = []
    offset = 0
    for b, scale in zip(block_ids, scales):
        width = blocks_train[b].shape[1]
        coefficients.append(coefficient[offset : offset + width] / scale)
        offset += width
    info = {"input_dim": int(features.shape[1]), "block_scales": scales, "effective_lambda": effective_regularization}
    return coefficients, info


def _cfd_block_targets(
    names: Sequence[str], delta_a_blocks: torch.Tensor, logit_map: torch.Tensor, p_b: torch.Tensor
) -> tuple[list[list[str]], torch.Tensor]:
    """Per-block distillation targets ``P_B R D_{A,l}`` ([n, B, d_B]) and B's selected parameters of each block.

    A source output block (``ln_post``/``proj``, after the last residual block) has no residual block of B to
    predict it: its delta is added to the last block's, so that the targets still sum to ``P_B R D_A``.
    """
    matches = [re.search(r"(?:^|\.)resblocks\.(\d+)\.", name) for name in names]
    if not all(matches):
        raise ValueError("steer cfd_target='per_block' requires every selected parameter to be in a residual block")
    block_ids = [int(match.group(1)) for match in matches]
    num_blocks = max(block_ids) + 1
    groups = [[name for name, block in zip(names, block_ids, strict=True) if block == b] for b in range(num_blocks)]
    if not all(groups) or delta_a_blocks.shape[1] not in {num_blocks, num_blocks + 1}:
        raise ValueError(
            f"steer cfd_target='per_block' needs parameters in every residual block of B and matching source blocks: "
            f"B selects blocks {sorted(set(block_ids))}, A has {delta_a_blocks.shape[1]} block deltas"
        )
    deltas = delta_a_blocks[:, :num_blocks].clone()
    if delta_a_blocks.shape[1] == num_blocks + 1:
        deltas[:, -1] += delta_a_blocks[:, -1]
    return groups, deltas @ logit_map.T @ p_b.T


def _group_blocks_concat(blocks: Mapping[int, torch.Tensor], num_groups: int) -> dict[int, torch.Tensor]:
    """Group B blocks into ``num_groups`` consecutive groups by concatenation (ported from data.py)."""
    if num_groups <= 0:
        raise ValueError("num_groups must be positive")
    block_ids = sorted(blocks)
    if not block_ids:
        raise ValueError("blocks dict is empty")
    if len(block_ids) < num_groups:
        raise ValueError(f"Cannot group {len(block_ids)} blocks into {num_groups} groups")
    if len(block_ids) == num_groups:
        return dict(blocks)
    boundaries = [round(i * len(block_ids) / num_groups) for i in range(num_groups + 1)]
    grouped: dict[int, torch.Tensor] = {}
    for g in range(num_groups):
        members = block_ids[boundaries[g] : boundaries[g + 1]]
        grouped[g] = torch.cat([blocks[b] for b in members], dim=1)
    return grouped


def _group_blocks_sum_avg(blocks: Mapping[int, torch.Tensor], num_groups: int) -> dict[int, torch.Tensor]:
    """
    Group B blocks by averaging (dimension-preserving alternative to concat).

    ponytail: group_grid.py's real "sum_avg" fits one ridge per member block and
    averages *predictions*; we average *features* before a single ridge instead
    (cheaper, same block_ridge fit/predict split as concat). Swap for the
    per-block-ridge-then-average version if exact reproduction of that specific
    sweep variant is needed.
    """
    if num_groups <= 0:
        raise ValueError("num_groups must be positive")
    block_ids = sorted(blocks)
    if not block_ids:
        raise ValueError("blocks dict is empty")
    if len(block_ids) < num_groups:
        raise ValueError(f"Cannot group {len(block_ids)} blocks into {num_groups} groups")
    if len(block_ids) == num_groups:
        return dict(blocks)
    boundaries = [round(i * len(block_ids) / num_groups) for i in range(num_groups + 1)]
    grouped: dict[int, torch.Tensor] = {}
    for g in range(num_groups):
        members = block_ids[boundaries[g] : boundaries[g + 1]]
        stacked = torch.stack([blocks[b] for b in members], dim=0)
        grouped[g] = stacked.mean(dim=0)
    return grouped


def _group_blocks_last(blocks: Mapping[int, torch.Tensor], num_groups: int) -> dict[int, torch.Tensor]:
    """Group B blocks by keeping only the deepest member of each group (the others are discarded)."""
    if num_groups <= 0:
        raise ValueError("num_groups must be positive")
    block_ids = sorted(blocks)
    if not block_ids:
        raise ValueError("blocks dict is empty")
    if len(block_ids) < num_groups:
        raise ValueError(f"Cannot group {len(block_ids)} blocks into {num_groups} groups")
    if len(block_ids) == num_groups:
        return dict(blocks)
    boundaries = [round(i * len(block_ids) / num_groups) for i in range(num_groups + 1)]
    grouped: dict[int, torch.Tensor] = {}
    for g in range(num_groups):
        members = block_ids[boundaries[g] : boundaries[g + 1]]
        grouped[g] = blocks[members[-1]]
    return grouped


_BLOCK_GROUP_STRATEGIES: dict[str, Callable[[Mapping[int, torch.Tensor], int], dict[int, torch.Tensor]]] = {
    "concat": _group_blocks_concat,
    "sum_avg": _group_blocks_sum_avg,
    "last": _group_blocks_last,
}


# --------------------------------------------------------------------------
# Support-set sampling (ported from data.py)
# --------------------------------------------------------------------------


def _few_shot(labels: torch.Tensor, shots: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    classes = int(labels.max().item()) + 1
    selected = []
    for class_id in range(classes):
        indices = torch.where(labels == class_id)[0]
        if len(indices) < shots:
            raise ValueError(f"Class {class_id} has {len(indices)} examples, need {shots}")
        selected.append(indices[torch.randperm(len(indices), generator=generator)[:shots]])
    return torch.cat(selected)


def _per_class_subset(labels: torch.Tensor, per_class: int, seed: int) -> torch.Tensor:
    """
    Up to ``per_class`` examples of every class (all of them for smaller classes).

    For classes with at least ``per_class`` examples the draw is identical to
    ``_few_shot(labels, per_class, seed)``, so existing subsampled caches keep their rows.
    """
    generator = torch.Generator().manual_seed(seed)
    classes = int(labels.max().item()) + 1
    selected = []
    for class_id in range(classes):
        indices = torch.where(labels == class_id)[0]
        selected.append(indices[torch.randperm(len(indices), generator=generator)[:per_class]])
    return torch.cat(selected)


def _random_sample(labels: torch.Tensor, n: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    total = labels.shape[0]
    return torch.randperm(total, generator=generator)[:n]


# --------------------------------------------------------------------------
# C. ViT / ResNet block-partition helpers (ported from linearize.py)
# --------------------------------------------------------------------------

# Keys here are relative to a CLIP model's `.visual` submodule (no "visual."
# prefix), matching this repo's own convention (see theseus.py's
# `_visual_module`/`_visual_state_dict`), rather than steer4rebase's
# `model.visual.*` (steer4rebase wraps the whole CLIP model as `self.model`).
_VIT_STEM_PARAMETERS = {"class_embedding", "positional_embedding", "conv1.weight", "ln_pre.weight", "ln_pre.bias"}
_VIT_OUTPUT_PARAMETERS = {"proj", "ln_post.weight", "ln_post.bias"}
_VIT_RESBLOCK_PATTERN = re.compile(r"^transformer\.resblocks\.(\d+)\.")

_RESNET_STEM_PARAMETERS = {
    "conv1.weight",
    "conv2.weight",
    "conv3.weight",
    "bn1.weight",
    "bn1.bias",
    "bn2.weight",
    "bn2.bias",
    "bn3.weight",
    "bn3.bias",
}
_RESNET_OUTPUT_PARAMETERS = {"proj"}
_RESNET_ATTNPOOL_PREFIX = "attnpool."
_RESNET_RESBLOCK_PATTERN = re.compile(r"^layer(\d+)\.(\d+)\.")
_RESNET_STAGE_BLOCKS = {1: 3, 2: 4, 3: 6, 4: 3}

_BLOCK_GRANULARITIES = {"residual", "attention", "linear", "model"}


@dataclass(frozen=True)
class _LinearActivationSite:
    """A linear operation and the activation used to predict its correction.

    ``module_name`` is ``None`` only for raw projection parameters such as a
    CLIP ViT's final ``visual.proj`` matrix.  Those sites use the encoder's
    final output, supplied by the caller after the forward pass.
    """

    name: str
    module_name: str | None
    hook: str  # "pre", "post", or "final"


def _is_resnet_visual(visual: nn.Module) -> bool:
    return hasattr(visual, "layer1") and not hasattr(visual, "transformer")


def _clip_vit_parameter_blocks(parameter_names: Iterable[str]) -> tuple[tuple[int | None, ...], int]:
    """Assign each visual parameter to a transformer-block id. Returns (block_ids, num_blocks)."""
    parameter_names = list(parameter_names)
    residual_block_ids = {
        int(m.group(1)) for name in parameter_names if (m := _VIT_RESBLOCK_PATTERN.match(name)) is not None
    }
    if not residual_block_ids:
        raise ValueError("No CLIP visual transformer residual blocks were found.")
    last_residual_block = max(residual_block_ids)
    expected = set(range(last_residual_block + 1))
    if residual_block_ids != expected:
        missing = sorted(expected - residual_block_ids)
        raise ValueError(f"CLIP visual transformer block IDs are not contiguous; missing {missing}.")

    output_block_id = last_residual_block + 1
    block_ids: list[int | None] = []
    for name in parameter_names:
        if name in _VIT_STEM_PARAMETERS:
            block_ids.append(0)
        elif name in _VIT_OUTPUT_PARAMETERS:
            block_ids.append(output_block_id)
        elif (m := _VIT_RESBLOCK_PATTERN.match(name)) is not None:
            block_ids.append(int(m.group(1)))
        else:
            raise ValueError(f"Cannot assign CLIP ViT parameter {name!r} to a block.")
    return tuple(block_ids), output_block_id + 1


def _resnet_block_id_for(stage: int, index: int) -> int:
    return sum(_RESNET_STAGE_BLOCKS[s] for s in range(1, stage)) + index


def _resnet_block_id_to_stage_index(block_id: int) -> tuple[int, int]:
    cumulative = 0
    for stage in range(1, 5):
        if block_id < cumulative + _RESNET_STAGE_BLOCKS[stage]:
            return stage, block_id - cumulative
        cumulative += _RESNET_STAGE_BLOCKS[stage]
    raise ValueError(f"ResNet block id {block_id} out of range.")


def _clip_resnet_parameter_blocks(parameter_names: Iterable[str]) -> tuple[tuple[int | None, ...], int]:
    """Assign each visual parameter to a bottleneck-block id for OpenCLIP's ModifiedResNet."""
    parameter_names = list(parameter_names)
    residual_blocks = {
        (int(m.group(1)), int(m.group(2)))
        for name in parameter_names
        if (m := _RESNET_RESBLOCK_PATTERN.match(name)) is not None
    }
    if not residual_blocks:
        raise ValueError("No CLIP visual ResNet bottleneck blocks were found.")
    max_stage = max(stage for stage, _ in residual_blocks)
    last_residual_id = sum(_RESNET_STAGE_BLOCKS[stage] for stage in range(1, max_stage + 1)) - 1
    output_block_id = last_residual_id + 1

    block_ids: list[int | None] = []
    for name in parameter_names:
        if name in _RESNET_STEM_PARAMETERS:
            block_ids.append(0)
        elif name in _RESNET_OUTPUT_PARAMETERS or name.startswith(_RESNET_ATTNPOOL_PREFIX):
            block_ids.append(output_block_id)
        elif (m := _RESNET_RESBLOCK_PATTERN.match(name)) is not None:
            block_ids.append(_resnet_block_id_for(int(m.group(1)), int(m.group(2))))
        else:
            raise ValueError(f"Cannot assign CLIP ResNet parameter {name!r} to a block.")
    return tuple(block_ids), output_block_id + 1


def _linear_activation_sites(visual: nn.Module) -> tuple[_LinearActivationSite, ...]:
    """Return ordered linear-operation sites for a CLIP visual encoder.

    Besides explicit ``Linear`` and ``Conv2d`` modules, PyTorch's
    ``MultiheadAttention`` owns a packed QKV projection as raw parameters and
    calls its ``out_proj`` functionally (so a hook on the child Linear does not
    fire).  Represent those two operations with pre/post hooks on the parent
    attention module.  A raw top-level ``proj`` matrix is represented by a
    final-output site.
    """
    modules = dict(visual.named_modules())
    mha_out_proj_names = {
        f"{name}.out_proj" for name, module in modules.items() if name and isinstance(module, nn.MultiheadAttention)
    }
    sites: list[_LinearActivationSite] = []
    for name, module in modules.items():
        if not name:
            continue
        if isinstance(module, nn.MultiheadAttention):
            sites.append(_LinearActivationSite(f"{name}.in_proj", name, "pre"))
            sites.append(_LinearActivationSite(f"{name}.out_proj", name, "post"))
        elif isinstance(module, (nn.Linear, nn.Conv2d)) and name not in mha_out_proj_names:
            sites.append(_LinearActivationSite(name, name, "post"))

    direct_parameters = dict(visual.named_parameters(recurse=False))
    if "proj" in direct_parameters:
        sites.append(_LinearActivationSite("proj", None, "final"))
    if not sites:
        raise ValueError("No linear operations were found in the CLIP visual encoder.")
    return tuple(sites)


_VIT_LINEAR_SITE_PATTERN = re.compile(r"^transformer\.resblocks\.(\d+)\.(.+)$")


def _linear_site_groups(source_visual: nn.Module, target_visual: nn.Module) -> tuple[tuple[int, ...], ...]:
    """Map target linear sites to source sites, preserving operation roles.

    Equal-depth models map one-to-one. For a deeper target ViT, consecutive
    target transformer layers are assigned to each source layer, but QKV,
    attention output, MLP expansion, and MLP projection sites are never mixed
    with one another. Stem and final projection remain singleton groups.
    """
    source_sites = _linear_activation_sites(source_visual)
    target_sites = _linear_activation_sites(target_visual)
    target_by_name = {site.name: i for i, site in enumerate(target_sites)}
    if len(target_by_name) != len(target_sites):
        raise ValueError("Target visual encoder exposes duplicate linear site names.")

    source_residual = [
        (i, int(match.group(1)), match.group(2))
        for i, site in enumerate(source_sites)
        if (match := _VIT_LINEAR_SITE_PATTERN.match(site.name)) is not None
    ]
    target_residual = [
        (i, int(match.group(1)), match.group(2))
        for i, site in enumerate(target_sites)
        if (match := _VIT_LINEAR_SITE_PATTERN.match(site.name)) is not None
    ]

    if not source_residual and len(source_sites) != len(target_sites):
        raise ValueError(
            "Linear granularity can group unequal depths only for ViT transformer.resblocks encoders."
        )
    source_depth = max((layer for _, layer, _ in source_residual), default=-1) + 1
    target_depth = max((layer for _, layer, _ in target_residual), default=-1) + 1
    if target_depth < source_depth:
        raise ValueError(
            f"steer linear granularity cannot map shallower target depth {target_depth} to source depth {source_depth}."
        )
    boundaries = [round(i * target_depth / source_depth) for i in range(source_depth + 1)] if source_depth else []

    groups: list[tuple[int, ...]] = []
    for source_site in source_sites:
        match = _VIT_LINEAR_SITE_PATTERN.match(source_site.name)
        if match is None:
            if source_site.name not in target_by_name:
                raise ValueError(f"Target visual encoder lacks source linear site {source_site.name!r}.")
            groups.append((target_by_name[source_site.name],))
            continue
        source_layer = int(match.group(1))
        role = match.group(2)
        members = tuple(
            target_id
            for target_id, target_layer, target_role in target_residual
            if boundaries[source_layer] <= target_layer < boundaries[source_layer + 1] and target_role == role
        )
        if not members:
            raise ValueError(
                f"Target visual encoder has no linear sites matching source layer {source_layer} role {role!r}."
            )
        groups.append(members)
    return tuple(groups)


def _group_linear_site_activations(
    blocks: Mapping[int, torch.Tensor],
    groups: Sequence[Sequence[int]],
    strategy: str,
) -> dict[int, torch.Tensor]:
    grouped: dict[int, torch.Tensor] = {}
    for source_id, members in enumerate(groups):
        tensors = [blocks[target_id] for target_id in members]
        if strategy == "concat":
            grouped[source_id] = torch.cat(tensors, dim=1) if len(tensors) > 1 else tensors[0]
        elif strategy == "sum_avg":
            grouped[source_id] = torch.stack(tensors, dim=0).mean(dim=0) if len(tensors) > 1 else tensors[0]
        else:
            raise ValueError(f"Unknown steer block grouping strategy: {strategy}")
    return grouped


def _linear_parameter_blocks(visual: nn.Module) -> tuple[tuple[int, ...], int]:
    """Assign every visual parameter to its nearest linear-operation site.

    Weight and bias of one operation share a block. Affine normalizations and
    embeddings, which do not have their own linear activation site, are folded
    into the next linear operation in parameter order (or the preceding one at
    the tail). This preserves an exact, exhaustive JVP decomposition while
    keeping the requested one-block-per-linear-layer semantics.
    """
    parameter_names = [name for name, _ in visual.named_parameters()]
    sites = _linear_activation_sites(visual)
    owner_by_name: dict[str, int] = {}
    for block_id, site in enumerate(sites):
        if site.hook == "pre":
            attention_name = site.name.removesuffix(".in_proj")
            prefixes = (
                f"{attention_name}.in_proj_",
                f"{attention_name}.bias_k",
                f"{attention_name}.bias_v",
            )
            for name in parameter_names:
                if name.startswith(prefixes):
                    owner_by_name[name] = block_id
        elif site.hook == "final":
            owner_by_name[site.name] = block_id
        else:
            prefix = f"{site.name}."
            for name in parameter_names:
                if name.startswith(prefix):
                    owner_by_name[name] = block_id

    if not owner_by_name:
        raise ValueError("No visual parameters could be associated with linear-operation sites.")

    def _common_prefix_parts(left: str, right: str) -> int:
        count = 0
        for a, b in zip(left.split("."), right.split("."), strict=False):
            if a != b:
                break
            count += 1
        return count

    block_ids: list[int] = []
    for name in parameter_names:
        owner = owner_by_name.get(name)
        if owner is None:
            # LayerNorm 1 belongs with attention; LayerNorm 2 belongs with the
            # MLP. This is both more meaningful and independent of PyTorch's
            # parameter traversal order (top-level parameters are yielded
            # before child-module parameters, even when they are used last).
            residual_prefix = name.split(".ln_", maxsplit=1)[0]
            if ".ln_1." in name:
                owner = next(
                    (i for i, site in enumerate(sites) if site.name.startswith(f"{residual_prefix}.attn")),
                    None,
                )
            elif ".ln_2." in name:
                owner = next(
                    (i for i, site in enumerate(sites) if site.name.startswith(f"{residual_prefix}.mlp")),
                    None,
                )
            if owner is None and name in _VIT_OUTPUT_PARAMETERS:
                owner = len(sites) - 1
            if owner is None:
                scores = [_common_prefix_parts(name, site.name) for site in sites]
                best = max(scores)
                owner = scores.index(best) if best > 0 else 0
        block_ids.append(owner)

    used = set(block_ids)
    expected = set(range(len(sites)))
    if used != expected:
        missing = sorted(expected - used)
        raise ValueError(f"Linear-operation partition produced empty blocks: {missing}")
    return tuple(block_ids), len(sites)


def _parameter_blocks_for_visual(
    visual: nn.Module, block_granularity: str = "residual"
) -> tuple[tuple[int | None, ...], int]:
    if block_granularity == "model":
        return tuple(0 for _ in visual.parameters()), 1
    if block_granularity == "linear":
        return _linear_parameter_blocks(visual)
    if block_granularity not in {"residual", "attention"}:
        raise ValueError(f"Unknown steer block granularity: {block_granularity}")
    # ``attention`` changes B's predictor features, not A's JVP partition:
    # each source transformer block still contributes one delta target, plus
    # the trailing output block. This mirrors steer_text's attention source.
    names = [name for name, _ in visual.named_parameters()]
    if _is_resnet_visual(visual):
        if block_granularity == "attention":
            raise ValueError("steer attention granularity supports CLIP ViT visual encoders only.")
        return _clip_resnet_parameter_blocks(names)
    return _clip_vit_parameter_blocks(names)


def _num_residual_blocks(visual: nn.Module) -> int:
    """Number of resblocks/bottlenecks (excludes the trailing output/projection block)."""
    if _is_resnet_visual(visual):
        return sum(len(getattr(visual, f"layer{stage}")) for stage in range(1, 5))
    return len(visual.transformer.resblocks)


def _get_block_module(visual: nn.Module, block_id: int) -> nn.Module:
    if _is_resnet_visual(visual):
        stage, index = _resnet_block_id_to_stage_index(block_id)
        return getattr(visual, f"layer{stage}")[index]
    return visual.transformer.resblocks[block_id]


# How 3D ViT token activations [B, L, D] are reduced to one vector per example:
# "mean" averages all tokens (LinearizedModelV2's rule), "cls" keeps the class
# token. OpenCLIP ViTs are batch-first with the class token prepended at index 0.
# 4D conv maps are always GAP-pooled: in a ViT the only one is the patch
# embedding (conv1), which runs before the class token is concatenated.
_TOKEN_POOLINGS = frozenset({"mean", "cls"})

# "feature": Stage 1's logit correction is mapped to B's feature space through pinv(w_b) and added to
# the normalized feature (the original method). "logit": it stays in logit space and is added to the
# logits, so the head's pseudo-inverse never appears.
_CORRECTION_SPACES = frozenset({"feature", "logit"})


def _pool_block_output(output: Any, token_pooling: str = "mean") -> torch.Tensor:
    out = output[0] if isinstance(output, (tuple, list)) else output
    if out.ndim == 3:
        return out[:, 0] if token_pooling == "cls" else out.mean(dim=1)
    if out.ndim == 4:
        return out.mean(dim=(2, 3))
    return out


class _BlockActivationCapture:
    """Forward-hook manager capturing pooled per-block activations of a visual encoder.

    Mirrors LinearizedModelV2.create_activation_hooks' pooling rules (mean-pool
    3D ViT token output, GAP 4D ResNet conv maps). The final pooled/projected
    output is *not* captured here -- callers already have it as the plain
    return value of ``encode_image``.
    """

    def __init__(self, visual: nn.Module, block_ids: Sequence[int], token_pooling: str = "mean") -> None:
        self.visual = visual
        self.block_ids = list(block_ids)
        self.token_pooling = token_pooling
        self.activations: dict[int, torch.Tensor] = {}
        self._handles: list[Any] = []

    def _make_hook(self, block_id: int) -> Callable[..., None]:
        def hook(_module: nn.Module, _inputs: Any, output: Any) -> None:
            self.activations[block_id] = _pool_block_output(output, self.token_pooling).detach()

        return hook

    def __enter__(self) -> _BlockActivationCapture:
        for block_id in self.block_ids:
            module = _get_block_module(self.visual, block_id)
            self._handles.append(module.register_forward_hook(self._make_hook(block_id)))
        return self

    def __exit__(self, *exc: Any) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()


class _AttentionActivationCapture:
    """Capture each ViT block's attention result immediately before ``W_O``.

    Recent OpenCLIP attention modules call an explicit ``out_proj`` child, so
    a normal forward pre-hook gives exactly the desired tensor. PyTorch
    ``nn.MultiheadAttention`` instead applies that child's parameters through
    a functional call and never invokes the child module. For that legacy
    layout we temporarily run the attention with an identity output projection,
    save its raw result, and apply the original projection before returning it.
    The surrounding transformer therefore receives the unchanged value.
    """

    def __init__(self, visual: nn.Module, block_ids: Sequence[int], token_pooling: str = "mean") -> None:
        if _is_resnet_visual(visual):
            raise ValueError("steer attention granularity supports CLIP ViT visual encoders only.")
        self.visual = visual
        self.block_ids = list(block_ids)
        self.token_pooling = token_pooling
        self.activations: dict[int, torch.Tensor] = {}
        self._handles: list[Any] = []
        self._patched_forwards: list[tuple[nn.MultiheadAttention, Callable[..., Any]]] = []

    def _make_pre_hook(self, block_id: int) -> Callable[..., None]:
        def hook(_module: nn.Module, inputs: Any) -> None:
            if inputs and torch.is_tensor(inputs[0]):
                self.activations[block_id] = _pool_block_output(inputs[0], self.token_pooling).detach()

        return hook

    def _patch_multihead_attention(self, module: nn.MultiheadAttention, block_id: int) -> None:
        original_forward = module.forward
        original_out_proj = module.out_proj
        identity_out_proj = nn.Linear(
            original_out_proj.in_features,
            original_out_proj.out_features,
            bias=original_out_proj.bias is not None,
            device=original_out_proj.weight.device,
            dtype=original_out_proj.weight.dtype,
        )
        with torch.no_grad():
            identity_out_proj.weight.copy_(
                torch.eye(
                    original_out_proj.out_features,
                    original_out_proj.in_features,
                    device=original_out_proj.weight.device,
                    dtype=original_out_proj.weight.dtype,
                )
            )
            if identity_out_proj.bias is not None:
                identity_out_proj.bias.zero_()

        def wrapped_forward(*args: Any, **kwargs: Any) -> Any:
            module.out_proj = identity_out_proj
            try:
                output = original_forward(*args, **kwargs)
            finally:
                module.out_proj = original_out_proj

            raw = output[0] if isinstance(output, tuple) else output
            self.activations[block_id] = _pool_block_output(raw, self.token_pooling).detach()
            projected = F.linear(raw, original_out_proj.weight, original_out_proj.bias)
            if isinstance(output, tuple):
                return (projected,) + output[1:]
            return projected

        self._patched_forwards.append((module, original_forward))
        module.forward = wrapped_forward  # type: ignore[method-assign]

    def __enter__(self) -> _AttentionActivationCapture:
        for block_id in self.block_ids:
            block = _get_block_module(self.visual, block_id)
            attention = getattr(block, "attn", None)
            out_proj = getattr(attention, "out_proj", None)
            if not isinstance(attention, nn.Module) or not isinstance(out_proj, nn.Module):
                raise ValueError(
                    f"steer attention granularity could not find an attention out_proj in "
                    f"visual transformer block {block_id} ({type(block).__name__})."
                )
            if isinstance(attention, nn.MultiheadAttention):
                self._patch_multihead_attention(attention, block_id)
            else:
                self._handles.append(out_proj.register_forward_pre_hook(self._make_pre_hook(block_id)))
        return self

    def __exit__(self, *exc: Any) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        for module, original_forward in self._patched_forwards:
            module.forward = original_forward  # type: ignore[method-assign]
        self._patched_forwards.clear()


class _LinearActivationCapture:
    """Capture inputs/outputs at the sites returned by `_linear_activation_sites`."""

    def __init__(self, visual: nn.Module, sites: Sequence[_LinearActivationSite], token_pooling: str = "mean") -> None:
        self.visual = visual
        self.sites = list(sites)
        self.token_pooling = token_pooling
        self.activations: dict[int, torch.Tensor] = {}
        self._handles: list[Any] = []

    def _make_pre_hook(self, block_id: int) -> Callable[..., None]:
        def hook(_module: nn.Module, inputs: Any) -> None:
            self.activations[block_id] = _pool_block_output(inputs, self.token_pooling).detach()

        return hook

    def _make_post_hook(self, block_id: int) -> Callable[..., None]:
        def hook(_module: nn.Module, _inputs: Any, output: Any) -> None:
            self.activations[block_id] = _pool_block_output(output, self.token_pooling).detach()

        return hook

    def __enter__(self) -> _LinearActivationCapture:
        modules = dict(self.visual.named_modules())
        for block_id, site in enumerate(self.sites):
            if site.hook == "final":
                continue
            if site.module_name is None or site.module_name not in modules:
                raise ValueError(f"Cannot find target linear module {site.module_name!r} for site {site.name!r}.")
            module = modules[site.module_name]
            if site.hook == "pre":
                self._handles.append(module.register_forward_pre_hook(self._make_pre_hook(block_id)))
            else:
                self._handles.append(module.register_forward_hook(self._make_post_hook(block_id)))
        return self

    def __exit__(self, *exc: Any) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()


class _NoopActivationCapture:
    def __init__(self) -> None:
        self.activations: dict[int, torch.Tensor] = {}

    def __enter__(self) -> _NoopActivationCapture:
        return self

    def __exit__(self, *exc: Any) -> None:
        return None


def _activation_capture_for_visual(
    visual: nn.Module, block_granularity: str, token_pooling: str = "mean"
) -> tuple[Any, tuple[int, ...], int]:
    """Build a target-side capture and identify sites filled by final output."""
    if block_granularity == "model":
        return _NoopActivationCapture(), (0,), 1
    if block_granularity == "linear":
        sites = _linear_activation_sites(visual)
        final_ids = tuple(i for i, site in enumerate(sites) if site.hook == "final")
        return _LinearActivationCapture(visual, sites, token_pooling), final_ids, len(sites)
    if block_granularity in {"residual", "attention"}:
        num_residual = _num_residual_blocks(visual)
        capture = (
            _BlockActivationCapture(visual, list(range(num_residual)), token_pooling)
            if block_granularity == "residual"
            else _AttentionActivationCapture(visual, list(range(num_residual)), token_pooling)
        )
        return capture, (num_residual,), num_residual + 1
    raise ValueError(f"Unknown steer block granularity: {block_granularity}")


def _complete_captured_activations(
    capture: Any,
    *,
    final_output: torch.Tensor,
    final_ids: Sequence[int],
    expected_blocks: int,
) -> dict[int, torch.Tensor]:
    blocks = dict(capture.activations)
    for block_id in final_ids:
        blocks[block_id] = final_output
    missing = sorted(set(range(expected_blocks)) - set(blocks))
    if missing:
        raise RuntimeError(f"steer failed to capture target activations for blocks {missing}")
    return blocks


# --------------------------------------------------------------------------
# D. Feature computation + disk cache
# --------------------------------------------------------------------------


@torch.no_grad()
def _iter_batches(loader: Any, *, device: torch.device) -> Iterable[tuple[torch.Tensor, torch.Tensor]]:
    for x, y in loader:
        yield x.to(device), y.to(device)


# Train images kept per class when extracting features for these tasks. Their
# full train splits (SVHN ~73k, MNIST 60k) make per-layer caches too large,
# while the support set never exceeds ~20 shots per class. Test stays full.
_TRAIN_FEATURES_PER_CLASS = {"SVHN": 50, "MNIST": 50}


def _dataset_labels(dataset: Any) -> torch.Tensor:
    """Labels of an HFVisionDataset read from its label column, without decoding images."""
    return torch.tensor([dataset._map_label(y) for y in dataset.split[dataset.label_key]])


def _aligned_loader_pair(
    source_loader: Any, target_loader: Any, *, per_class: int | None = None
) -> tuple[Any, Any]:
    """
    Rebuild A's and B's split loaders with ``shuffle=False`` over their
    underlying ``.dataset``, so batch ``i`` of A and batch ``i`` of B are
    guaranteed to be the same example.

    steer's Stage 1/2 fit requires per-example correspondence between A and
    B (delta_A[i] must be paired with B's activations for the *same* image
    i) -- exactly what steer4rebase's own feature collection mirrors with
    "single joint traversal ... to keep pairing". The train-split loaders
    handed in by vision_rebase.py are built with shuffle=True and no fixed
    generator (see data/vision_loaders.py), so two independently-constructed
    DataLoaders over the same dataset shuffle into *different, unrelated*
    orders -- silently pairing unrelated images and making the whole fit
    fit noise. Rebuilding both loaders here with shuffle=False bypasses that
    regardless of how the original loaders were configured.
    """
    source_ds = source_loader.dataset
    target_ds = target_loader.dataset
    if len(source_ds) != len(target_ds):
        raise ValueError(
            f"steer requires source and target datasets to have the same length for pairing, "
            f"got {len(source_ds)} vs {len(target_ds)}."
        )
    if per_class is not None:
        # Fixed seed, independent of the run seed, so every run shares one cache.
        indices = _per_class_subset(_dataset_labels(source_ds), per_class, seed=0).tolist()
        source_ds, target_ds = Subset(source_ds, indices), Subset(target_ds, indices)
    batch_size = source_loader.batch_size
    aligned_source = DataLoader(source_ds, batch_size=batch_size, shuffle=False)
    aligned_target = DataLoader(target_ds, batch_size=batch_size, shuffle=False)
    return aligned_source, aligned_target


@torch.no_grad()
def _collect_standard_split(
    *,
    clf_source_finetuned_visual: nn.Module,
    clf_source_pretrained_visual: nn.Module,
    target_visual: nn.Module,
    source_loader: Any,
    target_loader: Any,
    device: torch.device,
    block_granularity: str | None = None,
    token_pooling: str = "mean",
) -> dict[str, Any]:
    """
    Standard/nonlinear regime: plain forward passes, delta_A = f_A_ft(x) - f_A_pre(x).

    With ``block_granularity`` set, B's per-site activations are captured in the
    same forward pass and returned as ``features_B_blocks`` (concat_ridge).
    """
    target_capture = None
    if block_granularity is not None:
        target_capture, final_ids, num_target_blocks = _activation_capture_for_visual(
            target_visual, block_granularity, token_pooling
        )
        features_b_blocks: dict[int, list[torch.Tensor]] = {b: [] for b in range(num_target_blocks)}
    features_a: list[torch.Tensor] = []
    delta_a: list[torch.Tensor] = []
    features_b: list[torch.Tensor] = []
    labels: list[torch.Tensor] = []
    for (x_a, y_a), (x_b, _y_b) in zip(_iter_batches(source_loader, device=device), _iter_batches(target_loader, device=device), strict=True):
        f_a_ft = _l2_normalize(clf_source_finetuned_visual(x_a))
        f_a_pre = _l2_normalize(clf_source_pretrained_visual(x_a))
        features_a.append(f_a_pre.cpu())
        delta_a.append((f_a_ft - f_a_pre).cpu())
        if target_capture is None:
            out_b = _l2_normalize(target_visual(x_b))
        else:
            out_b, blocks = _target_batch_activations(target_visual, x_b, target_capture, final_ids, num_target_blocks)
            for block_id in range(num_target_blocks):
                features_b_blocks[block_id].append(blocks[block_id].cpu())
        features_b.append(out_b.cpu())
        labels.append(y_a.cpu())
    data: dict[str, Any] = {
        "features_A": torch.cat(features_a, dim=0),
        "delta_A": torch.cat(delta_a, dim=0),
        "features_B": torch.cat(features_b, dim=0),
        "y_A": torch.cat(labels, dim=0),
    }
    if target_capture is not None:
        data["features_B_blocks"] = {b: torch.cat(chunks, dim=0) for b, chunks in features_b_blocks.items()}
    return data


@torch.no_grad()
def _target_batch_activations(
    target_visual: nn.Module,
    x_b: torch.Tensor,
    target_capture: Any,
    final_ids: Sequence[int],
    num_target_blocks: int,
) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
    """B's normalized final feature and per-site activations for one batch."""
    # Capture object instances can be reused across batches: their hook
    # handles are removed on exit and each fired site overwrites its last
    # activation.
    with target_capture as capture:
        out_b = _l2_normalize(target_visual(x_b)).detach()
    blocks = _complete_captured_activations(
        capture,
        final_output=out_b,
        final_ids=final_ids,
        expected_blocks=num_target_blocks,
    )
    return out_b, blocks


def _collect_target_blocks_split(
    *,
    target_visual: nn.Module,
    target_loader: Any,
    device: torch.device,
    block_granularity: str,
    token_pooling: str,
) -> dict[str, torch.Tensor]:
    """Target-side half of ``_collect_linear_split``: B's final feature and per-site activations.

    Everything on A's side (features_A, delta_A, delta_A_blocks) and B's final
    feature are independent of ``token_pooling``, so a non-default pooling can
    reuse them from the mean-pooled cache and only recompute this part.
    """
    target_capture, final_ids, num_target_blocks = _activation_capture_for_visual(
        target_visual, block_granularity, token_pooling
    )
    features_b: list[torch.Tensor] = []
    features_b_blocks: dict[int, list[torch.Tensor]] = {b: [] for b in range(num_target_blocks)}
    labels: list[torch.Tensor] = []
    for x_b, y_b in _iter_batches(target_loader, device=device):
        out_b, blocks = _target_batch_activations(target_visual, x_b, target_capture, final_ids, num_target_blocks)
        for block_id in range(num_target_blocks):
            features_b_blocks[block_id].append(blocks[block_id].cpu())
        features_b.append(out_b.cpu())
        labels.append(y_b.cpu())
    return {
        "features_B": torch.cat(features_b, dim=0),
        "features_B_blocks": {b: torch.cat(chunks, dim=0) for b, chunks in features_b_blocks.items()},
        "y": torch.cat(labels, dim=0),
    }


def _reuse_mean_pooled_split(
    mean_cache_dir: Path,
    target_part: Callable[[], dict[str, torch.Tensor]],
    *,
    verbose: bool,
    need_source_blocks: bool = True,
) -> dict[str, Any] | None:
    """Combine pooling-invariant tensors from ``mean_cache_dir`` with freshly pooled B blocks.

    Returns None (caller falls back to a full extraction) when the mean cache
    is missing or does not describe the same examples/model: labels must match
    exactly and B's recomputed final feature must match the cached one.
    ``need_source_blocks=False`` accepts a cache without ``delta_A_blocks``
    (standard regime), so B's blocks can be added to it without redoing A.
    """
    cached = _load_cached_split(mean_cache_dir, need_source_blocks=need_source_blocks, need_target_blocks=False)
    if cached is None:
        return None
    fresh = target_part()
    same_labels = torch.equal(fresh["y"].long(), cached["y_A"].long())
    same_features = fresh["features_B"].shape == cached["features_B"].shape and torch.allclose(
        fresh["features_B"].double(), cached["features_B"].double(), rtol=1e-3, atol=1e-4
    )
    if not (same_labels and same_features):
        print(
            f"[steer] WARNING: mean-pooled cache at {mean_cache_dir} does not match the current target "
            f"(labels match={same_labels}, final features match={same_features}); extracting all features."
        )
        return None
    if verbose:
        print(f"[steer] reusing pooling-invariant features from {mean_cache_dir}; recomputed target blocks only")
    reused: dict[str, Any] = dict(cached)
    reused["features_B_blocks"] = fresh["features_B_blocks"]
    reused["_reused_from"] = (mean_cache_dir, tuple(cached))
    return reused


# B's final features recomputed on different GPUs/kernels agree to ~1e-5 in
# 1 - cosine (ViT-L/14 caches: worst row 0.9989); a different model, transform
# or example order gives far lower similarity.
_EXTERNAL_BLOCKS_MIN_COSINE = 0.995


def _attach_external_target_blocks(data: dict[str, Any], external_dir: Path, *, verbose: bool) -> None:
    """Attach ``features_B_blocks`` from another cache of the same examples, after checking it matches.

    The external split must hold the same examples in the same order (identical
    labels) seen by the same target (row-wise cosine of B's final features
    >= ``_EXTERNAL_BLOCKS_MIN_COSINE``); otherwise this raises instead of
    pairing blocks with the wrong images.
    """
    required = ("features_B_blocks.pt", "features_B.pt", "y_A.pt")
    missing = [name for name in required if not (external_dir / name).exists()]
    if missing:
        raise FileNotFoundError(f"steer target_blocks_cache_dir: {external_dir} lacks {missing}")
    labels = torch.load(external_dir / "y_A.pt", map_location="cpu", weights_only=True)
    if not torch.equal(labels.long(), data["y_A"].long()):
        raise ValueError(f"steer target_blocks_cache_dir: labels at {external_dir} differ from the feature cache")
    external_b = torch.load(external_dir / "features_B.pt", map_location="cpu", weights_only=True).double()
    own_b = data["features_B"].double()
    if external_b.shape != own_b.shape:
        raise ValueError(
            f"steer target_blocks_cache_dir: features_B shape {tuple(external_b.shape)} at {external_dir} "
            f"!= {tuple(own_b.shape)}"
        )
    cosine = F.cosine_similarity(external_b, own_b, dim=1)
    if float(cosine.min()) < _EXTERNAL_BLOCKS_MIN_COSINE:
        raise ValueError(
            f"steer target_blocks_cache_dir: B's final features at {external_dir} do not match the feature cache "
            f"(min cosine {float(cosine.min()):.4f} < {_EXTERNAL_BLOCKS_MIN_COSINE})"
        )
    data["features_B_blocks"] = torch.load(external_dir / "features_B_blocks.pt", map_location="cpu", weights_only=True)
    if verbose:
        print(
            f"[steer] using B's block activations from {external_dir} "
            f"(features_B min cosine {float(cosine.min()):.6f}, mean 1-cos {float((1 - cosine).mean()):.2e})"
        )


def _collect_linear_split(
    *,
    source_pretrained_visual: nn.Module,
    source_finetuned_params: Mapping[str, torch.Tensor],
    target_visual: nn.Module,
    source_loader: Any,
    target_loader: Any,
    device: torch.device,
    block_granularity: str = "residual",
    token_pooling: str = "mean",
) -> dict[str, torch.Tensor]:
    """
    Linear regime: Taylor-linearized delta_A via LinearizedModule (torch.func.jvp),
    decomposed per visual block. Reuses this repo's existing linearization
    primitive (utils/linearization.py) instead of porting steer4rebase's
    deprecated-functorch LinearizedModelV2.
    """
    block_ids, num_a_blocks = _parameter_blocks_for_visual(source_pretrained_visual, block_granularity)
    param_names = [name for name, _ in source_pretrained_visual.named_parameters()]
    linmod = LinearizedModule.from_module(source_pretrained_visual, device=device, copy_module=False, param_names=param_names)
    theta0 = dict(zip(linmod.param_names, linmod.theta0, strict=True))

    target_capture, target_final_ids, num_target_blocks = _activation_capture_for_visual(
        target_visual, block_granularity, token_pooling
    )

    features_a: list[torch.Tensor] = []
    delta_a: list[torch.Tensor] = []
    delta_a_blocks: list[torch.Tensor] = []
    features_b: list[torch.Tensor] = []
    # For residual granularity this preserves steer4rebase's cache layout:
    # residual blocks first, then the final pooled/output feature. The new
    # linear/model granularities use isolated cache directories and store their
    # own contiguous 0..N-1 site layout.
    features_b_blocks: dict[int, list[torch.Tensor]] = {b: [] for b in range(num_target_blocks)}
    labels: list[torch.Tensor] = []

    for (x_a, y_a), (x_b, _y_b) in zip(_iter_batches(source_loader, device=device), _iter_batches(target_loader, device=device), strict=True):
        with torch.no_grad():
            f0 = _l2_normalize(source_pretrained_visual(x_a))

        full_out = linmod.forward(current_params=source_finetuned_params, args=(x_a,), output_transform=_l2_normalize)
        delta_full = (full_out - f0).detach()

        block_residuals = torch.zeros(x_a.shape[0], num_a_blocks, delta_full.shape[-1], dtype=delta_full.dtype)
        for block_id in range(num_a_blocks):
            masked_params = {
                name: (source_finetuned_params[name] if bid == block_id else theta0[name])
                for name, bid in zip(param_names, block_ids, strict=True)
            }
            block_out = linmod.forward(current_params=masked_params, args=(x_a,), output_transform=_l2_normalize)
            block_residuals[:, block_id, :] = (block_out - f0).detach()

        reconstructed = block_residuals.sum(dim=1)
        if not torch.allclose(reconstructed, delta_full.cpu(), rtol=1e-3, atol=1e-4):
            import logging

            logging.getLogger(__name__).warning(
                "steer: per-block delta decomposition does not sum to the full linearized delta "
                "(max abs diff=%.6g). Continuing with per-block values as computed.",
                (reconstructed - delta_full.cpu()).abs().max().item(),
            )

        features_a.append(f0.cpu())
        delta_a.append(delta_full.cpu())
        delta_a_blocks.append(block_residuals)
        labels.append(y_a.cpu())

        out_b, captured_blocks = _target_batch_activations(
            target_visual, x_b, target_capture, target_final_ids, num_target_blocks
        )
        for block_id in range(num_target_blocks):
            features_b_blocks[block_id].append(captured_blocks[block_id].cpu())
        features_b.append(out_b.detach().cpu())

    return {
        "features_A": torch.cat(features_a, dim=0),
        "delta_A": torch.cat(delta_a, dim=0),
        "delta_A_blocks": torch.cat(delta_a_blocks, dim=0),
        "features_B": torch.cat(features_b, dim=0),
        "features_B_blocks": {b: torch.cat(chunks, dim=0) for b, chunks in features_b_blocks.items()},
        "y_A": torch.cat(labels, dim=0),
    }


def _collect_integrated_split(
    *,
    source_finetuned_visual: nn.Module,
    source_pretrained_visual: nn.Module,
    target_visual: nn.Module,
    source_loader: Any,
    target_loader: Any,
    device: torch.device,
    integration_points: int,
    block_granularity: str = "residual",
    token_pooling: str = "mean",
    compute_blocks: bool = True,
    integration_batch_size: int | None = None,
) -> dict[str, Any]:
    """
    Integrated regime (opt-in, nonlinear fine-tuning): per-block residuals of A as path integrals.

    With theta(t) = theta0 + t * dtheta and F(theta) = l2_normalize(visual(x; theta)), block l's
    contribution to the exact residual D(x) = F(theta1) - F(theta0) is

        D_l(x) = int_0^1 J F(theta(t)) (M_l dtheta) dt,        sum_l D_l(x) = D(x),

    estimated by the midpoint rule on ``integration_points`` = K nodes t_k = (k + 1/2) / K:
    D_l ~= (1/K) sum_k JVP(F, primals=theta(t_k), tangents=M_l dtheta). The primals interpolate
    *all* parameters (same model for every block at a given t_k); only the tangent is masked, and it
    is not scaled by t_k. ``delta_A`` is the exact two-forward residual (computed exactly as the
    standard regime does), so Stage 1 is fit on it; ``delta_A_blocks`` holds the integrated
    contributions, the per-block Stage 2 targets. ``integration_rel_error`` is the per-example
    ||sum_l D_l - D|| / ||D||: quadrature + numerical error of the sum only (errors of different
    blocks can cancel in it). Cost: K * num_blocks JVPs per batch.

    Memory: block l's JVP differentiates only with respect to block l's own parameters (the other
    interpolated parameters are plain constants of the call), which is the same directional derivative
    as a full-size tangent that is zero outside the block but carries no dual tensors for the rest of
    the network; a block whose update is exactly zero is skipped (its integral is exactly zero).
    ``integration_batch_size`` splits each loader batch into chunks for the JVPs only (lower peak
    activation memory, same per-example result up to floating point).

    ``compute_blocks=False`` skips the integration (no ``delta_A_blocks``): two forwards only.
    Buffers are taken from the pretrained visual and assumed common to both endpoints.
    """
    num_points = int(integration_points)
    block_ids, num_a_blocks = _parameter_blocks_for_visual(source_pretrained_visual, block_granularity)
    param_names = [name for name, _ in source_pretrained_visual.named_parameters()]
    theta0 = {name: p.detach() for name, p in source_pretrained_visual.named_parameters()}
    finetuned = {name: p.detach() for name, p in source_finetuned_visual.named_parameters()}
    missing = [name for name in param_names if name not in finetuned]
    if missing:
        raise ValueError(f"steer integrated regime: finetuned source lacks parameters {missing[:10]}")
    buffers = {name: b.detach() for name, b in source_pretrained_visual.named_buffers()}
    delta = {name: finetuned[name].to(theta0[name].device) - theta0[name] for name in param_names}
    # TANGENTS: dtheta on the selected block (never scaled by t); implicitly zero elsewhere, because
    # the JVP of block l is taken with respect to that block's parameters only.
    block_param_names = [
        [name for name, bid in zip(param_names, block_ids, strict=True) if bid == block_id] for block_id in range(num_a_blocks)
    ]
    block_tangents = [{name: delta[name] for name in names} for names in block_param_names]
    active_blocks = [
        block_id for block_id in range(num_a_blocks) if any(bool(delta[name].any()) for name in block_param_names[block_id])
    ]
    chunk_size = int(integration_batch_size) if integration_batch_size is not None else None

    target_capture, target_final_ids, num_target_blocks = _activation_capture_for_visual(
        target_visual, block_granularity, token_pooling
    )

    features_a: list[torch.Tensor] = []
    delta_a: list[torch.Tensor] = []
    delta_a_blocks: list[torch.Tensor] = []
    rel_errors: list[torch.Tensor] = []
    features_b: list[torch.Tensor] = []
    features_b_blocks: dict[int, list[torch.Tensor]] = {b: [] for b in range(num_target_blocks)}
    labels: list[torch.Tensor] = []

    for (x_a, y_a), (x_b, _y_b) in zip(_iter_batches(source_loader, device=device), _iter_batches(target_loader, device=device), strict=True):
        # Exact global residual, same two forwards as _collect_standard_split.
        with torch.no_grad():
            f_a_ft = _l2_normalize(source_finetuned_visual(x_a))
            f_a_pre = _l2_normalize(source_pretrained_visual(x_a))
        delta_full = (f_a_ft - f_a_pre).detach()

        if compute_blocks:
            accumulated = torch.zeros(x_a.shape[0], num_a_blocks, delta_full.shape[-1], dtype=torch.float64, device=device)
            chunks = [slice(0, x_a.shape[0])] if chunk_size is None else [
                slice(start, start + chunk_size) for start in range(0, x_a.shape[0], chunk_size)
            ]
            with forward_ad_safe_attention_context(x_a.device):
                for k in range(num_points):
                    t = (k + 0.5) / num_points
                    # PRIMALS: every parameter interpolated, no mask.
                    theta_t = {name: theta0[name] + t * delta[name] for name in param_names}
                    for block_id in active_blocks:
                        block_primals = {name: theta_t[name] for name in block_param_names[block_id]}
                        for rows in chunks:

                            def _f(
                                params: Mapping[str, torch.Tensor],
                                _x: torch.Tensor = x_a[rows],
                                _theta: Mapping[str, torch.Tensor] = theta_t,
                            ) -> torch.Tensor:
                                merged = {**_theta, **params}
                                out = functional_call(source_pretrained_visual, (merged, buffers), args=(_x,), strict=False)
                                return _l2_normalize(out)

                            _, tangent_out = jvp(_f, (block_primals,), (block_tangents[block_id],))
                            accumulated[rows, block_id, :] += tangent_out.detach().double() / num_points
                            del tangent_out
                    del theta_t
            error = (accumulated.sum(dim=1) - delta_full.double()).norm(dim=-1)
            rel_errors.append((error / (delta_full.double().norm(dim=-1) + 1e-12)).cpu())
            delta_a_blocks.append(accumulated.to(dtype=delta_full.dtype).cpu())

        features_a.append(f_a_pre.cpu())
        delta_a.append(delta_full.cpu())
        labels.append(y_a.cpu())

        out_b, captured_blocks = _target_batch_activations(
            target_visual, x_b, target_capture, target_final_ids, num_target_blocks
        )
        for block_id in range(num_target_blocks):
            features_b_blocks[block_id].append(captured_blocks[block_id].cpu())
        features_b.append(out_b.detach().cpu())

    data: dict[str, Any] = {
        "features_A": torch.cat(features_a, dim=0),
        "delta_A": torch.cat(delta_a, dim=0),
        "features_B": torch.cat(features_b, dim=0),
        "features_B_blocks": {b: torch.cat(chunks, dim=0) for b, chunks in features_b_blocks.items()},
        "y_A": torch.cat(labels, dim=0),
    }
    if compute_blocks:
        data["delta_A_blocks"] = torch.cat(delta_a_blocks, dim=0)
        data["integration_rel_error"] = torch.cat(rel_errors, dim=0)
    return data


@contextmanager
def _preproj_output(visual: nn.Module):
    """Make ``visual(x)`` return its *input of* ``visual.proj`` (the pooled feature h, [B, width]).

    ``visual.proj`` is a bare ``nn.Parameter`` (``pooled @ proj`` in open_clip's ViT), not a module, so it
    cannot take a forward hook; and ``ln_post`` alone is not enough because with ``final_ln_after_pool=False``
    it runs on all tokens before pooling. Setting ``proj = None`` for the duration of the context makes
    open_clip's forward return exactly ``pooled``. The original ``Parameter`` object is restored on exit.
    Yields the projection matrix [width, d_B].
    """
    proj = getattr(visual, "proj", None)
    if not isinstance(proj, (nn.Parameter, torch.Tensor)) or proj.ndim != 2:
        raise ValueError("steer proj_ridge requires a CLIP ViT target with a 2-D visual.proj matrix.")
    visual.proj = None
    try:
        yield proj
    finally:
        visual.proj = proj


@torch.no_grad()
def _collect_target_preproj_split(
    *, target_visual: nn.Module, target_loader: Any, device: torch.device
) -> dict[str, torch.Tensor]:
    """B's input of ``visual.proj`` (``preproj`` [N, width]) and the norm of its projection (``znorm`` [N]).

    ``z = h @ proj`` is B's un-normalized feature, so ``znorm = ||z||`` is the per-example factor that turns a
    correction expressed on the L2-normalized feature into one on ``z`` (see ``proj_ridge``).
    """
    preproj: list[torch.Tensor] = []
    znorm: list[torch.Tensor] = []
    labels: list[torch.Tensor] = []
    with _preproj_output(target_visual) as proj:
        proj_dev = proj.detach().to(device=device, dtype=torch.float32)
        for x_b, y_b in _iter_batches(target_loader, device=device):
            h = target_visual(x_b).detach().float()
            preproj.append(h.cpu())
            znorm.append((h @ proj_dev).norm(dim=-1).cpu())
            labels.append(y_b.cpu())
    return {
        "features_B_preproj": torch.cat(preproj, dim=0),
        "features_B_znorm": torch.cat(znorm, dim=0),
        "y_B": torch.cat(labels, dim=0),
    }


def _assert_rows_match(
    recomputed: torch.Tensor,
    cached: torch.Tensor,
    split: str,
    *,
    min_median_cosine: float = 0.999,
    min_cosine: float = 0.99,
    description: str = "proj_ridge: recomputed pre-proj features",
) -> None:
    """Row-wise alignment check between recomputed and cached unit-norm features.

    Caches may come from another device/precision: ViT-L rows differ by numerical noise (e.g. one Cars row of
    8144 at cosine 0.9989, median 0.999997), so neither an elementwise tolerance nor a strict per-row bound
    fits. A misaligned or foreign cache instead lowers the *median* cosine and produces rows far below 0.99.
    """
    cosine = (recomputed.double() * cached.double()).sum(dim=-1)
    median, lowest = float(cosine.median()), float(cosine.min())
    if median < min_median_cosine or lowest < min_cosine:
        raise ValueError(
            f"steer {description} disagree with the cached {split} features "
            f"(median row cosine {median:.5f} < {min_median_cosine} or min {lowest:.5f} < {min_cosine}); "
            "the cache does not belong to this target model/order."
        )


def _load_or_compute_preproj(
    cache_dir: Path, *, compute_fn: Callable[[], dict[str, torch.Tensor]], force: bool, verbose: bool
) -> dict[str, torch.Tensor]:
    """Cache B's pre-``visual.proj`` features next to the split cache (extra files; existing caches stay valid)."""
    names = ("features_B_preproj", "features_B_znorm", "y_B")
    if not force and all((cache_dir / f"{n}.pt").exists() for n in names):
        try:
            data = {n: torch.load(cache_dir / f"{n}.pt", map_location="cpu", weights_only=True) for n in names}
            if verbose:
                print(f"[steer] using cached pre-proj features at {cache_dir}")
            return data
        except Exception:
            pass
    if verbose:
        print(f"[steer] computing pre-proj features for {cache_dir}")
    data = compute_fn()
    _save_split_cache(cache_dir, data)
    return data


def _cache_split_dir(
    feature_cache_dir: str,
    source_tag: str,
    target_tag: str,
    task: str,
    regime: str,
    split: str,
    block_granularity: str = "residual",
    token_pooling: str = "mean",
) -> Path:
    cache_regime = regime if block_granularity == "residual" else f"{regime}_{block_granularity}granularity"
    # Mean pooling keeps the historical layout so existing caches stay valid.
    if token_pooling != "mean":
        cache_regime = f"{cache_regime}_{token_pooling}pool"
    return Path(feature_cache_dir) / f"{source_tag}_to_{target_tag}" / task / cache_regime / split


def _load_cached_head(path: Path) -> torch.Tensor | None:
    """Load a head_A.pt/head_B.pt as steer4rebase's data.py::load_head does.

    steer4rebase saves classification heads as either a raw tensor or a dict
    with a "weight" key (``bea_utils._head_state``); unwrap the same way.
    """
    if not path.exists():
        return None
    try:
        value = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        return None
    if isinstance(value, Mapping):
        value = value.get("weight")
    if not isinstance(value, torch.Tensor):
        return None
    return value.double()


def _load_cached_split(
    cache_dir: Path, *, need_source_blocks: bool, need_target_blocks: bool
) -> dict[str, torch.Tensor] | None:
    required = ["features_A", "delta_A", "features_B", "y_A"]
    if need_source_blocks:
        required.append("delta_A_blocks")
    if need_target_blocks:
        required.append("features_B_blocks")
    if not all((cache_dir / f"{name}.pt").exists() for name in required):
        return None
    try:
        return {name: torch.load(cache_dir / f"{name}.pt", map_location="cpu", weights_only=True) for name in required}
    except Exception:
        return None


def _save_split_cache(cache_dir: Path, data: Mapping[str, torch.Tensor]) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    for name, value in data.items():
        # Write-then-rename: concurrent jobs sharing a cache never read a partial file.
        tmp = cache_dir / f".{name}.pt.{os.getpid()}.tmp"
        torch.save(value, tmp)
        os.replace(tmp, cache_dir / f"{name}.pt")


def _load_or_compute_split(
    *,
    feature_cache_dir: str,
    source_tag: str,
    target_tag: str,
    task: str,
    feature_regime: str,
    split: str,
    force_recompute_features: bool,
    need_source_blocks: bool,
    need_target_blocks: bool,
    compute_fn: Callable[[], dict[str, Any]],
    verbose: bool,
    block_granularity: str = "residual",
    token_pooling: str = "mean",
) -> dict[str, Any]:
    cache_dir = _cache_split_dir(
        feature_cache_dir,
        source_tag,
        target_tag,
        task,
        feature_regime,
        split,
        block_granularity,
        token_pooling,
    )
    if not force_recompute_features:
        cached = _load_cached_split(
            cache_dir, need_source_blocks=need_source_blocks, need_target_blocks=need_target_blocks
        )
        if cached is not None:
            if verbose:
                print(f"[steer] using cached features at {cache_dir}")
            return cached
    if verbose:
        print(f"[steer] computing features for {cache_dir}")
    data = compute_fn()
    # Tensors reused from this very cache dir are already on disk: write only
    # the new ones (e.g. features_B_blocks added to an existing standard cache).
    reused_dir, reused_keys = data.pop("_reused_from", (None, ()))
    to_save = {k: v for k, v in data.items() if not (reused_dir == cache_dir and k in reused_keys)}
    _save_split_cache(cache_dir, to_save)
    if verbose:
        print(f"[steer] computed and cached features to {cache_dir}")
    return data


# --------------------------------------------------------------------------
# E / SteerRebase
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class SteerRebase:
    """
    Few-shot feature-space steering (ported from steer4rebase).

    ``prepare()`` computes-or-loads cached A/B features, fits Stage 1 (head-aware
    logit correction) and the selected Stage 2 predictor. ``apply_correction()``
    applies the fitted predictor to new activations at eval time. ``transport()``
    exists only for protocol-shape consistency with other rebase methods -- it
    returns an empty delta, since steer never touches target weights; see
    vision_rebase.py's ``steer_mode`` dispatch for how evaluation is wired.
    """

    name: str = "steer"

    def prepare(
        self,
        *,
        clf_source: Any,
        clf_source_pretrained: Any,
        clf_target: Any,
        source_loaders: Any,
        target_loaders: Any,
        classnames: list[str],
        task: str,
        source_build_cfg_task: Any,
        build_cfg_task: Any,
        device: str = "cuda",
        feature_regime: str = "standard",
        stage_2_strategy: str = "global_ridge",
        block_granularity: str = "residual",
        block_group_strategy: str = "concat",
        token_pooling: str = "mean",
        feature_cache_dir: str = "src/.cache/steer_features",
        force_recompute_features: bool = False,
        source_tag: str = "source",
        target_tag: str = "target",
        few_shot: int | None = None,
        total_support_examples: int | None = None,
        stage1_lambda: float = 1.0,
        stage1_regularization_mode: str = "transported",
        stage1_energy_threshold: float = 0.99,
        ridge_lambda: float = 1.0,
        block_ridge_mode: str = "independent",
        rho: float = 0.9,
        block_ridge_lambda_scaling: str = "none",
        block_ridge_diagnostics: bool = False,
        block_ridge_input: str = "per_block",
        block_pairing: str = "identity",
        block_pairing_seed: int | None = None,
        cached_eval_batch_size: int | None = None,
        mlp_hidden_dim: int = 1024,
        mlp_epochs: int = 100,
        target_blocks_cache_dir: str | None = None,
        target_blocks_regime: str = "linear",
        train_features_per_class: int | None = None,
        correction_space: str = "feature",
        stage1_mode: str = "delta_projection",
        global_ridge_lambda_scaling: str = "none",
        proj_ridge_lambda_scaling: str = "trace",
        integration_points: int | None = None,
        integration_batch_size: int | None = None,
        seed: int = 42,
        verbose: bool = True,
        **kwargs: Any,
    ) -> dict[str, Any]:
        cfd_options = {key[4:]: value for key, value in kwargs.items() if key.startswith("cfd_")}
        closed_form = stage_2_strategy == "closed_form_distillation"
        if cfd_options and not closed_form:
            raise ValueError("steer cfd_* options require stage_2_strategy='closed_form_distillation'")
        unknown_cfd_options = cfd_options.keys() - {
            "parameter_mask", "solver", "gamma", "gamma_grid", "gram_max_memory_gb", "compute_dtype", "input_chunk",
            "task_vector_dir", "gram_workers", "kfac_probes", "kfac_variant", "target", "gram_method",
            "projection_dim", "projection_seed", "projection_type",
        }
        if unknown_cfd_options:
            raise ValueError(f"Unknown closed-form distillation options: {sorted(unknown_cfd_options)}")
        if cfd_options.keys() & {"kfac_probes", "kfac_variant"} and cfd_options.get("solver") != "kfac":
            raise ValueError("steer cfd_kfac_* options require cfd_solver='kfac'")
        projected = cfd_options.get("solver") == "dual_projected"
        if not projected and cfd_options.keys() & {"projection_dim", "projection_seed", "projection_type"}:
            raise ValueError("steer cfd_projection_* options require cfd_solver='dual_projected'")
        if projected:
            dim = cfd_options.get("projection_dim")
            if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
                raise ValueError("steer cfd_solver='dual_projected' requires a positive integer cfd_projection_dim")
        cfd_target = cfd_options.get("target", "global")
        if cfd_target not in {"global", "per_block"}:
            raise ValueError("steer cfd_target must be 'global' or 'per_block'")
        cfd_per_block = closed_form and cfd_target == "per_block"
        if cfd_per_block and cfd_options.get("solver") != "kfac":
            raise ValueError("steer cfd_target='per_block' requires cfd_solver='kfac'")
        if cfd_per_block and (feature_regime not in {"linear", "integrated"} or block_granularity != "residual"):
            raise ValueError(
                "steer cfd_target='per_block' requires feature_regime='linear' or 'integrated' and "
                "block_granularity='residual' (it needs one source delta per residual block)"
            )
        gamma_grid = cfd_options.get("gamma_grid")
        if gamma_grid is not None:
            if not isinstance(gamma_grid, (list, tuple)) or not gamma_grid or any(
                not isinstance(g, (int, float)) or isinstance(g, bool) or not math.isfinite(g) or g < 0
                for g in gamma_grid
            ) or len(set(gamma_grid)) != len(gamma_grid):
                raise ValueError("steer cfd_gamma_grid must be a non-empty list of distinct finite nonnegative numbers")
            if 0 in gamma_grid and cfd_options.get("solver") != "kfac":
                raise ValueError("steer cfd_gamma_grid includes zero, which requires cfd_solver='kfac'")
        if stage1_mode not in _STAGE1_MODES:
            raise ValueError(f"steer stage1_mode must be one of: {sorted(_STAGE1_MODES)}")
        logit_distill = stage1_mode == "logit_distill"
        if logit_distill and stage_2_strategy not in {"global_ridge", "concat_ridge"}:
            raise ValueError(
                "steer stage1_mode='logit_distill' (linear probe distillation) requires stage_2_strategy='global_ridge' "
                "(input: B's final feature) or 'concat_ridge' (input: all of B's blocks, concatenated)"
            )
        if logit_distill and stage_2_strategy == "concat_ridge" and ridge_lambda <= 0:
            raise ValueError("steer stage1_mode='logit_distill' with concat_ridge requires ridge_lambda > 0")
        if global_ridge_lambda_scaling != "none" and not (logit_distill and stage_2_strategy == "global_ridge"):
            raise ValueError(
                "steer global_ridge_lambda_scaling is only supported with stage1_mode='logit_distill' and stage_2_strategy='global_ridge' "
                "(concat_ridge scales every block to unit mean squared norm; use block_ridge_lambda_scaling)"
            )
        if correction_space not in _CORRECTION_SPACES:
            raise ValueError(f"steer correction_space must be one of: {sorted(_CORRECTION_SPACES)}")
        # "logit": Stage 1's target stays in logit space (no pinv(w_b)), every Stage 2 predictor
        # regresses a [C] logit offset, and eval adds it to the logits without passing through the head.
        logit_space = correction_space == "logit"
        if feature_regime not in {"standard", "linear", "integrated"}:
            raise ValueError("steer feature_regime must be 'standard', 'linear' or 'integrated'")
        if stage_2_strategy not in {
            "global_ridge", "global_mlp", "block_ridge", "concat_ridge", "proj_ridge", "closed_form_distillation"
        }:
            raise ValueError(
                "steer stage_2_strategy must be one of: global_ridge, global_mlp, block_ridge, concat_ridge, "
                "proj_ridge, closed_form_distillation"
            )
        if closed_form and (logit_space or logit_distill):
            raise ValueError(
                "steer closed_form_distillation requires correction_space='feature' and stage1_mode='delta_projection'"
            )
        if stage_2_strategy == "proj_ridge":
            # The correction is folded into visual.proj, so it must be linear in h *before* the
            # L2 normalization: this holds for the feature-space target only.
            if logit_space or logit_distill:
                raise ValueError("steer proj_ridge requires correction_space='feature' and stage1_mode='delta_projection'")
        if proj_ridge_lambda_scaling not in {"none", "trace"}:
            raise ValueError("steer proj_ridge_lambda_scaling must be 'none' or 'trace'")
        if stage_2_strategy == "block_ridge" and feature_regime not in {"linear", "integrated"}:
            raise ValueError(
                "steer block_ridge requires feature_regime='linear' or 'integrated' (the standard regime has no per-block deltas)."
            )
        if block_granularity not in _BLOCK_GRANULARITIES:
            raise ValueError(f"steer block_granularity must be one of: {sorted(_BLOCK_GRANULARITIES)}")
        if block_group_strategy not in _BLOCK_GROUP_STRATEGIES:
            raise ValueError(f"steer block_group_strategy must be one of: {sorted(_BLOCK_GROUP_STRATEGIES)}")
        if token_pooling not in _TOKEN_POOLINGS:
            raise ValueError(f"steer token_pooling must be one of: {sorted(_TOKEN_POOLINGS)}")
        if block_ridge_lambda_scaling not in {"none", "trace"}:
            raise ValueError("steer block_ridge_lambda_scaling must be 'none' or 'trace'")
        if stage1_regularization_mode not in {"transported", "standard"}:
            raise ValueError("steer stage1_regularization_mode must be 'transported' or 'standard'")
        if block_ridge_input not in {"per_block", "final"}:
            raise ValueError("steer block_ridge_input must be 'per_block' or 'final'")
        if block_ridge_input == "final" and stage_2_strategy != "block_ridge":
            raise ValueError("steer block_ridge_input='final' requires stage_2_strategy='block_ridge'")
        if block_pairing not in _BLOCK_PAIRINGS:
            raise ValueError(f"steer block_pairing must be one of: {sorted(_BLOCK_PAIRINGS)}")
        if block_pairing != "identity" and (stage_2_strategy != "block_ridge" or block_ridge_input != "per_block"):
            raise ValueError("steer block_pairing != 'identity' requires stage_2_strategy='block_ridge' and block_ridge_input='per_block'")
        if block_pairing == "random" and block_pairing_seed is None:
            raise ValueError("steer block_pairing='random' requires an explicit block_pairing_seed")
        if cached_eval_batch_size is not None and int(cached_eval_batch_size) <= 0:
            raise ValueError("steer cached_eval_batch_size must be a positive integer or None")
        if train_features_per_class is not None and int(train_features_per_class) <= 0:
            raise ValueError("steer train_features_per_class must be a positive integer")
        if (few_shot is None) == (total_support_examples is None):
            raise ValueError("steer requires exactly one of few_shot or total_support_examples")
        # Integrated regime (opt-in): per-block residuals of a nonlinearly fine-tuned A as midpoint-rule
        # path integrals of masked JVPs (see _collect_integrated_split). The number of quadrature
        # nodes is part of the cache key, so from here on feature_regime names the cache
        # ("integrated_k<K>") and every existing cache call site below is left untouched.
        integrated = feature_regime == "integrated"
        if integrated:
            if integration_points is None or isinstance(integration_points, bool) or int(integration_points) != integration_points:
                raise ValueError("steer feature_regime='integrated' requires an integer integration_points >= 1")
            integration_points = int(integration_points)
            if integration_points < 1:
                raise ValueError("steer feature_regime='integrated' requires an integer integration_points >= 1")
            feature_regime = f"integrated_k{integration_points}"
            if integration_batch_size is not None and (isinstance(integration_batch_size, bool) or int(integration_batch_size) < 1):
                raise ValueError("steer integration_batch_size must be a positive integer")
        elif integration_points is not None or integration_batch_size is not None:
            raise ValueError("steer integration_points/integration_batch_size are only supported with feature_regime='integrated'")

        dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        log_prefix = "[steer]"
        # block_ridge needs A's per-block deltas and B's block activations;
        # concat_ridge only B's block activations (so it also runs in the
        # standard regime). block_ridge_input="final" feeds every block ridge
        # B's final feature, so B's block activations are not needed.
        final_input = block_ridge_input == "final"
        need_source_blocks = stage_2_strategy == "block_ridge" or cfd_per_block
        need_target_blocks = stage_2_strategy in {"block_ridge", "concat_ridge"} and not final_input
        # Only strategies reading B's blocks see token-pooled activations; every
        # other strategy shares the mean-pooled cache, whose tensors are identical for it.
        cache_pooling = token_pooling if need_target_blocks else "mean"
        # B's block activations do not depend on A's regime: in the standard
        # regime they can be read from another (e.g. linear) cache of the same
        # pair/task instead of being extracted. Nothing is written in that case.
        external_target_blocks = (
            need_target_blocks and feature_regime == "standard" and target_blocks_cache_dir is not None
        )
        load_target_blocks = need_target_blocks and not external_target_blocks

        # steer4rebase's data.py loads head_A.pt/head_B.pt from the train split
        # directory (a dict with a "weight" key, or a raw tensor) rather than
        # recomputing them -- honor that cache convention here too, so heads
        # placed on disk (e.g. from the original steering.py pipeline) are
        # actually used instead of being silently replaced by a live
        # zero-shot recomputation that may use a different prompt ensemble.
        eval_basis_mismatch = False
        head_cache_dir = _cache_split_dir(
            feature_cache_dir,
            source_tag,
            target_tag,
            task,
            feature_regime,
            "train",
            block_granularity,
            cache_pooling,
        )
        cached_w_a = None if force_recompute_features else _load_cached_head(head_cache_dir / "head_A.pt")
        cached_w_b = None if force_recompute_features else _load_cached_head(head_cache_dir / "head_B.pt")
        if cache_pooling != "mean" and (cached_w_a is None or cached_w_b is None) and not force_recompute_features:
            # Heads do not depend on pooling: keep fitting in the same basis as
            # the mean-pooled run instead of silently switching to live heads.
            mean_head_dir = _cache_split_dir(
                feature_cache_dir, source_tag, target_tag, task, feature_regime, "train", block_granularity
            )
            cached_w_a = _load_cached_head(mean_head_dir / "head_A.pt")
            cached_w_b = _load_cached_head(mean_head_dir / "head_B.pt")
            if cached_w_a is not None and cached_w_b is not None:
                head_cache_dir.mkdir(parents=True, exist_ok=True)
                torch.save(cached_w_a, head_cache_dir / "head_A.pt")
                torch.save(cached_w_b, head_cache_dir / "head_B.pt")

        clf_source.build_zeroshot_text_features(classnames, source_build_cfg_task, cache_dir="src/.cache/zs_cache")
        clf_target.build_zeroshot_text_features(classnames, build_cfg_task, cache_dir="src/.cache/zs_cache")
        live_w_a = clf_source._zs_text_features.detach().to(device="cpu", dtype=torch.float64)
        live_w_b = clf_target._zs_text_features.detach().to(device="cpu", dtype=torch.float64)

        if cached_w_a is not None and cached_w_b is not None:
            w_a, w_b = cached_w_a, cached_w_b
            if verbose:
                print(f"{log_prefix} using cached heads at {head_cache_dir}")
            # Unlike steer4rebase's run.py -- which both fits *and* evaluates
            # against data.w_b -- vision_rebase.py evaluates through a live
            # forward pass classified with clf_target's own zero-shot head
            # (eval/utils.py::eval_task_top1 rebuilds it). If the cached head
            # differs, Stage 1/2 are fit in a different basis than the one the
            # correction is scored in, and the live "rebased" numbers are not
            # comparable to the cached-space diagnostics below.
            if w_b.shape != live_w_b.shape or not torch.allclose(w_b, live_w_b, rtol=1e-4, atol=1e-6):
                if w_b.shape != live_w_b.shape:
                    print(
                        f"{log_prefix} WARNING: cached head_B has shape {tuple(w_b.shape)} but the live "
                        f"zero-shot head used at eval has shape {tuple(live_w_b.shape)}."
                    )
                else:
                    # A pure scale difference (e.g. task-arithmetic heads carry a
                    # logit_scale factor while ours are L2-normalized) leaves argmax
                    # unchanged and cancels out of Stage 1 (logit_map scales with the
                    # head, pinv(w_b) inversely). A *direction* difference means the
                    # two heads are genuinely different classifiers, and the live
                    # 'rebased' score is then measured in the wrong basis.
                    cos = F.cosine_similarity(w_b, live_w_b, dim=-1)
                    scale = w_b.norm(dim=-1) / live_w_b.norm(dim=-1).clamp_min(1e-12)
                    print(
                        f"{log_prefix} cached head_B differs from the live eval head: "
                        f"max abs diff={float((w_b - live_w_b).abs().max()):.6g}, "
                        f"per-class cosine min={float(cos.min()):.6f} mean={float(cos.mean()):.6f}, "
                        f"norm ratio mean={float(scale.mean()):.4f}"
                    )
                    if float(cos.min()) > 0.999:
                        print(
                            f"{log_prefix} -> directions match; the heads differ only by scale, which does "
                            f"not affect argmax or the fitted correction."
                        )
                    else:
                        eval_basis_mismatch = True
                        print(
                            f"{log_prefix} WARNING: cached head_B does not match the zero-shot head this run "
                            f"evaluates with (per-class cosine mean={float(cos.mean()):.4f}; near-zero means "
                            f"the two heads live in different embedding spaces, i.e. the cache was built for a "
                            f"different model than '{target_tag}'). The cached-space diagnostics below remain "
                            f"valid and are the numbers comparable to steer4rebase's run.py, but the live "
                            f"'rebased' column is measured against a different classifier and is meaningless. "
                            f"To get valid live numbers, point feature_cache_dir at a fresh directory with "
                            f"force_recompute_features=true, or align source/target in the config with the "
                            f"models the cache was generated from."
                        )
        else:
            w_a, w_b = live_w_a, live_w_b
            head_cache_dir.mkdir(parents=True, exist_ok=True)
            torch.save(w_a, head_cache_dir / "head_A.pt")
            torch.save(w_b, head_cache_dir / "head_B.pt")

        source_finetuned_visual = clf_source.model.visual.to(dev).eval()
        source_pretrained_visual = clf_source_pretrained.model.visual.to(dev).eval()
        target_visual = clf_target.model.visual.to(dev).eval()
        if token_pooling == "cls":
            if _is_resnet_visual(target_visual):
                raise ValueError("steer token_pooling='cls' requires a CLIP ViT target; ResNets have no class token.")
            if not need_target_blocks and verbose:
                # The final encode_image feature is already the projected class
                # token, so only the intermediate block activations change.
                print(
                    f"{log_prefix} token_pooling='cls' has no effect with stage_2_strategy='{stage_2_strategy}', "
                    f"block_ridge_input='{block_ridge_input}'."
                )

        # The whole method transports A's fine-tuning delta, so an A whose visual
        # weights equal the pretrained ones yields delta_A == 0 and silently
        # degenerate results. This happens whenever the finetuned checkpoint fails
        # to load (mismatched keyspace under a non-strict load), so check rather
        # than trust the caller.
        finetuned_params = dict(source_finetuned_visual.named_parameters())
        pretrained_params = dict(source_pretrained_visual.named_parameters())
        if all(
            torch.equal(v.detach(), pretrained_params[k].detach())
            for k, v in finetuned_params.items()
            if k in pretrained_params
        ):
            raise ValueError(
                "steer: the finetuned source visual encoder is identical to the pretrained one, so "
                "delta_A would be zero. The tuned checkpoint most likely failed to load into the source "
                "model (mismatched keyspace)."
            )
        def _compute(split: str, cache_split: str) -> dict[str, Any]:
            source_loader, target_loader = _aligned_loader_pair(
                getattr(source_loaders, split),
                getattr(target_loaders, split),
                per_class=train_per_class if split == "train" else None,
            )
            if integrated:
                return _collect_integrated_split(
                    source_finetuned_visual=source_finetuned_visual,
                    source_pretrained_visual=source_pretrained_visual,
                    target_visual=target_visual,
                    source_loader=source_loader,
                    target_loader=target_loader,
                    device=dev,
                    integration_points=integration_points,
                    block_granularity=block_granularity,
                    token_pooling=token_pooling,
                    compute_blocks=need_source_blocks if split == "train" else test_need_source_blocks,
                    integration_batch_size=integration_batch_size,
                )
            if feature_regime == "standard":
                if load_target_blocks and not force_recompute_features:
                    # Add B's blocks to an existing standard cache (mean-pooled
                    # dir, possibly this one) without redoing A's forward passes.
                    reused = _reuse_mean_pooled_split(
                        _cache_split_dir(
                            feature_cache_dir, source_tag, target_tag, task, feature_regime, cache_split, block_granularity
                        ),
                        lambda: _collect_target_blocks_split(
                            target_visual=target_visual,
                            target_loader=target_loader,
                            device=dev,
                            block_granularity=block_granularity,
                            token_pooling=token_pooling,
                        ),
                        verbose=verbose,
                        need_source_blocks=False,
                    )
                    if reused is not None:
                        return reused
                return _collect_standard_split(
                    clf_source_finetuned_visual=source_finetuned_visual,
                    clf_source_pretrained_visual=source_pretrained_visual,
                    target_visual=target_visual,
                    source_loader=source_loader,
                    target_loader=target_loader,
                    device=dev,
                    block_granularity=block_granularity if load_target_blocks else None,
                    token_pooling=token_pooling,
                )
            if cache_pooling != "mean" and not force_recompute_features:
                reused = _reuse_mean_pooled_split(
                    _cache_split_dir(
                        feature_cache_dir, source_tag, target_tag, task, feature_regime, cache_split, block_granularity
                    ),
                    lambda: _collect_target_blocks_split(
                        target_visual=target_visual,
                        target_loader=target_loader,
                        device=dev,
                        block_granularity=block_granularity,
                        token_pooling=token_pooling,
                    ),
                    verbose=verbose,
                )
                if reused is not None:
                    return reused
            source_finetuned_params = {name: p.detach().to(dev) for name, p in source_finetuned_visual.named_parameters()}
            return _collect_linear_split(
                source_pretrained_visual=source_pretrained_visual,
                source_finetuned_params=source_finetuned_params,
                target_visual=target_visual,
                source_loader=source_loader,
                target_loader=target_loader,
                device=dev,
                block_granularity=block_granularity,
                token_pooling=token_pooling,
            )

        # train_features_per_class caps the train features of *every* task (classes with fewer
        # examples are kept whole); otherwise only the tasks in _TRAIN_FEATURES_PER_CLASS are capped.
        train_per_class = (
            int(train_features_per_class) if train_features_per_class is not None else _TRAIN_FEATURES_PER_CLASS.get(task)
        )
        # Separate cache dir so a subsampled cache never masquerades as a full one.
        train_split = "train" if train_per_class is None else f"train_{train_per_class}perclass"
        train_data = _load_or_compute_split(
            feature_cache_dir=feature_cache_dir,
            source_tag=source_tag,
            target_tag=target_tag,
            task=task,
            feature_regime=feature_regime,
            split=train_split,
            force_recompute_features=force_recompute_features,
            need_source_blocks=need_source_blocks,
            need_target_blocks=load_target_blocks,
            compute_fn=lambda: _compute("train", train_split),
            verbose=verbose,
            block_granularity=block_granularity,
            token_pooling=cache_pooling,
        )
        # A's per-block deltas on the test split feed only block_ridge_diagnostics; in the integrated
        # regime they cost K * num_blocks JVPs per batch, so they are skipped unless that is requested.
        test_need_source_blocks = need_source_blocks and not closed_form and (block_ridge_diagnostics or not integrated)
        test_data = _load_or_compute_split(
            feature_cache_dir=feature_cache_dir,
            source_tag=source_tag,
            target_tag=target_tag,
            task=task,
            feature_regime=feature_regime,
            split="test",
            force_recompute_features=force_recompute_features,
            need_source_blocks=test_need_source_blocks,
            need_target_blocks=load_target_blocks,
            compute_fn=lambda: _compute("test", "test"),
            verbose=verbose,
            block_granularity=block_granularity,
            token_pooling=cache_pooling,
        )

        if external_target_blocks:
            for split_name, data in ((train_split, train_data), ("test", test_data)):
                _attach_external_target_blocks(
                    data,
                    _cache_split_dir(
                        target_blocks_cache_dir,
                        source_tag,
                        target_tag,
                        task,
                        target_blocks_regime,
                        split_name,
                        block_granularity,
                        cache_pooling,
                    ),
                    verbose=verbose,
                )

        integration_info: dict[str, Any] = {}
        if integrated:
            integration_info["integration_points"] = integration_points
            rel_error = train_data.pop("integration_rel_error", None)
            if rel_error is None:
                rel_error_path = (
                    _cache_split_dir(
                        feature_cache_dir, source_tag, target_tag, task, feature_regime, train_split, block_granularity, cache_pooling
                    )
                    / "integration_rel_error.pt"
                )
                if rel_error_path.exists():
                    rel_error = torch.load(rel_error_path, map_location="cpu", weights_only=True)
            if rel_error is not None:
                integration_info["integration_rel_error_mean"] = float(rel_error.double().mean())
                integration_info["integration_rel_error_max"] = float(rel_error.double().max())
            if verbose:
                shown = (
                    f"mean={integration_info['integration_rel_error_mean']:.3e} max={integration_info['integration_rel_error_max']:.3e}"
                    if rel_error is not None
                    else "not available"
                )
                print(
                    f"{log_prefix} prepare: integrated per-block residuals, K={integration_points} midpoint nodes; "
                    f"relative error of the block sum vs the exact residual on {train_split}: {shown}"
                )
                if dev.type == "cuda":
                    print(
                        f"{log_prefix} prepare: peak GPU memory after feature loading/extraction: "
                        f"allocated {torch.cuda.max_memory_allocated(dev) / 2**30:.2f} GiB, "
                        f"reserved {torch.cuda.max_memory_reserved(dev) / 2**30:.2f} GiB"
                    )

        f_a = train_data["features_A"].double()
        delta_a = train_data["delta_A"].double()
        f_b = train_data["features_B"].double()
        train_labels = train_data["y_A"].long()
        delta_a_test = test_data["delta_A"].double()
        f_b_test = test_data["features_B"].double()
        test_labels = test_data["y_A"].long()

        if few_shot is not None:
            selected = _few_shot(train_labels, few_shot, seed)
        else:
            selected = _random_sample(train_labels, int(total_support_examples), seed)

        teacher_test_acc = None
        if logit_distill:
            # Linear probe distillation (opt-in baseline, not steer): no Stage 1 projection through
            # delta_A -- the regression target is the support-set logit residual itself. In feature
            # space it is mapped through pinv(w_b); since pinv(w_b)^T w_b^T = I_C (w_b full row rank)
            # and ridge is linear in its targets, both spaces yield the same corrected logits.
            residual_train = _logit_distill_residual(f_a=f_a[selected], delta_a=delta_a[selected], w_a=w_a, f_b=f_b[selected], w_b=w_b)
            residual_test = _logit_distill_residual(
                f_a=test_data["features_A"].double(), delta_a=delta_a_test, w_a=w_a, f_b=f_b_test, w_b=w_b
            )
            logit_map, stage1_kept_rank, stage1_rank = None, None, None
            if logit_space:
                train_target = residual_train
                stage1_test_acc = _logit_accuracy(f_b_test, w_b, test_labels, residual_test)
            else:
                p_b = torch.linalg.pinv(w_b)
                train_target = residual_train @ p_b.T
                stage1_test_acc = _accuracy(f_b_test + residual_test @ p_b.T, w_b, test_labels)
            # With the full residual as "oracle" target, f_B W_B^T + E = A's own logits.
            teacher_test_acc = stage1_test_acc
            if verbose:
                print(
                    f"{log_prefix} prepare: stage1_mode=logit_distill (linear probe distillation, NOT steer; input: "
                    f"{'concatenated blocks of B' if stage_2_strategy == 'concat_ridge' else 'final feature of B'}): "
                    "Stage 1 skipped; stage1_lambda/stage1_energy_threshold/stage1_regularization_mode ignored"
                )
                print(f"{log_prefix} prepare: teacher (A fine-tuned) cached test acc = {teacher_test_acc:.4f}")
        else:
            logit_map, stage1_kept_rank, stage1_rank = _stage1_projection(
                f_a=f_a,
                delta_a=delta_a,
                w_a=w_a,
                f_b=f_b,
                w_b=w_b,
                selected=selected,
                regularization=stage1_lambda,
                regularization_mode=stage1_regularization_mode,
                energy_threshold=stage1_energy_threshold,
            )
            if logit_space:
                train_target = delta_a[selected] @ logit_map.T
                test_target = delta_a_test @ logit_map.T
                stage1_test_acc = _logit_accuracy(f_b_test, w_b, test_labels, test_target)
            else:
                p_b = torch.linalg.pinv(w_b)
                train_target = delta_a[selected] @ logit_map.T @ p_b.T
                test_target = delta_a_test @ logit_map.T @ p_b.T
                stage1_test_acc = _accuracy(f_b_test + test_target, w_b, test_labels)
            if verbose:
                if stage1_regularization_mode == "transported":
                    print(
                        f"{log_prefix} prepare: stage1 transported regularization; pinv kept "
                        f"{stage1_kept_rank}/{stage1_rank} singular values "
                        f"(energy threshold {stage1_energy_threshold})"
                    )
                else:
                    print(
                        f"{log_prefix} prepare: stage1 standard ridge regularization; "
                        f"numerical rank {stage1_rank}"
                    )
                print(f"{log_prefix} prepare: stage1 oracle test acc = {stage1_test_acc:.4f} (uses A's delta at test time; diagnostic only)")

        if closed_form:
            _, aligned_target_loader = _aligned_loader_pair(
                source_loaders.train, target_loaders.train, per_class=train_per_class
            )
            target_dataset = aligned_target_loader.dataset
            if len(target_dataset) != len(train_labels):
                raise ValueError("steer closed_form_distillation: target train size differs from the cache")
            support = Subset(target_dataset, selected.tolist())
            images, labels = next(iter(DataLoader(support, batch_size=len(support), shuffle=False)))
            if not torch.equal(labels.long(), train_labels[selected]):
                raise ValueError("steer closed_form_distillation: target support labels differ from the cache")

            names = cfd.select_parameters(target_visual, mask=cfd_options.get("parameter_mask", "mlp_output"))
            operator = cfd.MaskedJacobian(
                target_visual,
                images.to(dev),
                names,
                output_fn=_l2_normalize,
                input_chunk=cfd_options.get("input_chunk"),
            )
            with torch.no_grad():
                support_features = operator.forward().cpu()
            _assert_rows_match(
                support_features,
                f_b[selected],
                "train support",
                description="closed_form_distillation: recomputed target features",
            )
            block_names, block_targets, block_sum_gap = None, None, None
            if cfd_per_block:
                block_names, block_targets = _cfd_block_targets(
                    names, train_data["delta_A_blocks"][selected].double(), logit_map, p_b
                )
                block_sum_gap = float((block_targets.sum(1) - train_target).norm() / train_target.norm().clamp_min(1e-150))
            distiller = cfd.ClosedFormDistiller(
                operator,
                train_target if block_targets is None else block_targets,
                block_names=block_names,
                solver=cfd_options.get("solver", "auto"),
                gram_max_memory_gb=cfd_options.get("gram_max_memory_gb", 16.0),
                compute_dtype=cfd_options.get("compute_dtype", "float32"),
                gram_workers=cfd_options.get("gram_workers", 1),
                gram_method=cfd_options.get("gram_method", "auto"),
                projection_dim=cfd_options.get("projection_dim"),
                projection_seed=cfd_options.get("projection_seed", seed if cfd_options.get("solver") == "dual_projected" else 0),
                projection_type=cfd_options.get("projection_type", "gaussian_orthogonal"),
                kfac_probes=cfd_options.get("kfac_probes"),
                kfac_seed=seed,
                kfac_variant=cfd_options.get("kfac_variant", "ggn"),
            )
            if verbose:
                curvature = (
                    "K-FAC/GGN factors" if distiller.solver == "kfac"
                    else f"{distiller.solver} Gram {distiller.gram_size} x {distiller.gram_size}"
                )
                print(
                    f"{log_prefix} closed_form_distillation: {len(support)} support images, "
                    f"{len(names)} parameter tensors, {curvature} "
                    f"({distiller.gram_bytes / 2**30:.2f} GiB, {distiller.gram_workers} workers)"
                )
            if gamma_grid is not None:
                val_loader = target_loaders.val
                baseline_val = clf_target.top1(val_loader, device=str(dev))
                base_logits = support_features.double() @ w_b.T
                oracle_shift = train_target @ w_b.T
                oracle_logits = base_logits + oracle_shift
                logit_scale = float(oracle_shift.norm().clamp_min(1e-30))
                support_baseline_acc = float(base_logits.argmax(dim=1).eq(labels).double().mean())
                support_oracle_acc = float(oracle_logits.argmax(dim=1).eq(labels).double().mean())
                if verbose:
                    print(f"{log_prefix} CFD gamma grid {gamma_grid}; zero-shot val acc={baseline_val:.4f}")
                    print(f"{log_prefix} CFD support ({len(labels)} images): "
                          f"zero-shot acc={support_baseline_acc:.4f}, stage 1 oracle acc={support_oracle_acc:.4f}")
            trials: list[dict[str, Any]] = []
            best_score = None
            gammas = gamma_grid if gamma_grid is not None else (float(cfd_options.get("gamma", 1.0)),)
            for gamma in gammas:
                result = distiller.solve(float(gamma))
                metrics = {f"cfd_{key}": value for key, value in result.info.items()}
                if gamma_grid is not None:
                    with cfd.applied_task_vector(target_visual, result.delta):
                        with torch.no_grad():
                            merged_features = torch.cat([
                                _l2_normalize(target_visual(batch)).cpu()
                                for batch in operator.inputs.split(operator.input_chunk or len(support))
                            ])
                        val_acc = clf_target.top1(val_loader, device=str(dev))
                    live_residual = (merged_features.double() - support_features.double() - train_target).norm()
                    metrics["cfd_nonlinear_reconstruction_rel_error"] = float(
                        live_residual / train_target.norm().clamp_min(1e-150)
                    )
                    metrics["stage2_val_acc"] = val_acc
                    with torch.no_grad():
                        linear_shift = operator.jvp(result.delta).cpu().double() @ w_b.T
                    live_shift = (merged_features.double() - support_features.double()) @ w_b.T
                    metrics.update(
                        cfd_support_zero_shot_acc=support_baseline_acc,
                        cfd_support_stage1_acc=support_oracle_acc,
                        cfd_support_linear_acc=float((base_logits + linear_shift).argmax(dim=1).eq(labels).double().mean()),
                        cfd_support_live_acc=float((base_logits + live_shift).argmax(dim=1).eq(labels).double().mean()),
                        cfd_support_linear_logit_rel_error=float((linear_shift - oracle_shift).norm()) / logit_scale,
                        cfd_support_live_logit_rel_error=float((live_shift - oracle_shift).norm()) / logit_scale,
                        cfd_support_linearization_logit_rel_error=float((live_shift - linear_shift).norm()) / logit_scale,
                    )
                    if distiller.solver == "kfac":
                        # Check the derivative along the actual update at a small step.
                        step = 0.01
                        with torch.no_grad():
                            plus = operator.forward({name: base + step * result.delta[name]
                                                     for name, base in operator.base.items()})
                            minus = operator.forward({name: base - step * result.delta[name]
                                                      for name, base in operator.base.items()})
                        fd_shift = ((plus.double() - minus.double()) / (2 * step)).cpu() @ w_b.T
                        metrics["cfd_fd_logit_rel_error"] = float(
                            (fd_shift - linear_shift).norm() / linear_shift.norm().clamp_min(1e-30)
                        )
                    trials.append(metrics)
                    if verbose:
                        condition = metrics.get("cfd_regularized_condition_number")
                        condition_log = f"condition_number={condition:.8g} " if condition is not None else ""
                        if metrics.get("cfd_regularized_matrix_singular"):
                            condition_log = "condition_number=inf "
                        if metrics.get("cfd_linear_solve") == "pseudoinverse":
                            condition_log += (
                                f"solve=pseudoinverse cutoff={metrics['cfd_pseudoinverse_eigenvalue_cutoff']:.8g} "
                            )
                        print(
                            f"{log_prefix} CFD gamma={gamma:g} "
                            f"{condition_log}"
                            f"linear_rel={metrics['cfd_reconstruction_rel_error']:.5g} "
                            f"nonlinear_rel={metrics['cfd_nonlinear_reconstruction_rel_error']:.5g} "
                            f"norm_ratio={metrics['cfd_linear_update_norm_ratio']:.5g} "
                            f"cosine={metrics['cfd_linear_update_cosine']} "
                            f"best_linear_alpha={metrics['cfd_linear_best_alpha']} "
                            f"curvature_ratio={metrics['cfd_regularized_curvature_ratio']} "
                            f"delta_norm={metrics['cfd_delta_norm']:.5g} "
                            f"objective_ratio={metrics['cfd_objective_ratio_vs_no_update']:.5g} "
                            f"val_acc={val_acc:.4f}"
                        )
                        print(
                            f"{log_prefix} CFD gamma={gamma:g} support logits | "
                            f"accuracy stage1={support_oracle_acc:.4f} "
                            f"linear={metrics['cfd_support_linear_acc']:.4f} "
                            f"live={metrics['cfd_support_live_acc']:.4f} | "
                            f"relative error vs stage1 shift: linear={metrics['cfd_support_linear_logit_rel_error']:.5g} "
                            f"live={metrics['cfd_support_live_logit_rel_error']:.5g} | "
                            f"live vs linear={metrics['cfd_support_linearization_logit_rel_error']:.5g}"
                        )
                        if distiller.solver == "kfac":
                            print(
                                f"{log_prefix} CFD gamma={gamma:g} "
                                f"JVP vs centered difference (step {step:g})={metrics['cfd_fd_logit_rel_error']:.3e}"
                            )
                score = (metrics.get("stage2_val_acc", 0.0), -metrics["cfd_reconstruction_rel_error"], float(gamma))
                if best_score is None or score > best_score:
                    best_score = score
                    diagnostics = dict(metrics)
                    delta = {name: value.detach().cpu().contiguous().clone() for name, value in result.delta.items()}
            diagnostics["cfd_radial_fraction"] = cfd.radial_fraction(support_features, train_target)
            if block_sum_gap is not None:
                diagnostics["cfd_block_target_sum_gap"] = block_sum_gap
            if gamma_grid is not None:
                diagnostics["stage0_val_acc"] = baseline_val
                diagnostics["cfd_gamma_trials"] = trials
                if verbose:
                    print(
                        f"{log_prefix} CFD selected gamma={diagnostics['cfd_gamma']:g} "
                        f"by validation accuracy ({diagnostics['stage2_val_acc']:.4f})"
                    )
            del result, distiller, operator

            if task_vector_dir := cfd_options.get("task_vector_dir"):
                path = Path(task_vector_dir) / f"{task}_{target_tag}_closed_form_task_vector.pt"
                cfd.save_task_vector(
                    delta,
                    path,
                    key_prefix="visual.",
                    metadata={**diagnostics, "task": task, "seed": seed, "support_indices": selected.tolist()},
                )
                diagnostics["cfd_task_vector_path"] = str(path)
            prepared = {
                "stage_2_strategy": stage_2_strategy,
                "feature_regime": feature_regime,
                "needs_target_blocks": False,
                "eval_basis_mismatch": eval_basis_mismatch,
                "cfd_delta": delta,
                "diagnostics": diagnostics,
            }
            diagnostics["stage0_test_acc"] = clf_target.top1(target_loaders.test, device=str(dev))
            diagnostics["stage1_test_acc"] = stage1_test_acc
            with steer_correction_context(clf_target, prepared):
                diagnostics["stage2_test_acc"] = clf_target.top1(target_loaders.test, device=str(dev))
            if verbose:
                print(f"{log_prefix} closed_form_distillation: {diagnostics}")
            return prepared

        num_source_blocks = None
        block_group_size = None
        block_error_profile: dict[str, Any] | None = None
        stage2_global_equiv_test_acc = None
        block_pairing_info: dict[str, Any] = {}
        global_ridge_lambda_effective = None
        if stage_2_strategy == "global_ridge":
            if logit_distill:
                coefficient, global_ridge_lambda_effective = _ridge_or_pinv(
                    f_b[selected], train_target, ridge_lambda, global_ridge_lambda_scaling
                )
                coefficient = coefficient.to(dev)
            else:
                coefficient = _ridge(f_b[selected], train_target, ridge_lambda).to(dev)

            def correction_fn(activations: Mapping[str, torch.Tensor], *, _coef=coefficient) -> torch.Tensor:
                global_act = activations["global"].double().to(_coef.device)
                return (global_act @ _coef).to(dtype=activations["global"].dtype, device=activations["global"].device)

        elif stage_2_strategy == "proj_ridge":
            # Fold the correction into B's own visual.proj: P <- P + dP, with dP the ridge from h (the input of
            # visual.proj) to the *same* target as global_ridge, rescaled per example by ||z_i|| so that
            # normalize(h (P + dP)) = normalize(f_B + T). No intercept/centering: proj has no bias.
            def _preproj(split_name: str, cache_split: str) -> dict[str, torch.Tensor]:
                _, aligned_target_loader = _aligned_loader_pair(
                    getattr(source_loaders, split_name),
                    getattr(target_loaders, split_name),
                    per_class=train_per_class if split_name == "train" else None,
                )
                return _load_or_compute_preproj(
                    _cache_split_dir(
                        feature_cache_dir, source_tag, target_tag, task, feature_regime, cache_split, block_granularity, cache_pooling
                    ),
                    compute_fn=lambda: _collect_target_preproj_split(
                        target_visual=target_visual, target_loader=aligned_target_loader, device=dev
                    ),
                    force=force_recompute_features,
                    verbose=verbose,
                )

            preproj_train, preproj_test = _preproj("train", train_split), _preproj("test", "test")
            proj_matrix = target_visual.proj.detach().cpu().double()
            h_train, h_test = preproj_train["features_B_preproj"].double(), preproj_test["features_B_preproj"].double()
            # Train: the split is seed-independent, so the cache must agree exactly (guards sample alignment).
            if h_train.shape[0] != f_b.shape[0] or not torch.equal(train_labels.cpu(), preproj_train["y_B"].long()):
                raise ValueError("steer proj_ridge: pre-proj features and cached features disagree on train labels/size.")
            _assert_rows_match(_l2_normalize(h_train @ proj_matrix), f_b, "train")
            f_b_test_live = _l2_normalize(h_test @ proj_matrix)
            if h_test.shape[0] == f_b_test.shape[0] and torch.equal(test_labels.cpu(), preproj_test["y_B"].long()):
                _assert_rows_match(f_b_test_live, f_b_test, "test")
            else:
                # The held-out test subset is drawn with the run seed (build_vision_loaders) while the test cache
                # is shared across seeds, so this run's test order can differ from the cached one. The Stage 2
                # diagnostics then use the live test order, which is the set the live eval is scored on.
                if verbose:
                    print(f"{log_prefix} prepare: proj_ridge test cache was built with another seed's test subset; "
                          "stage0/stage2 diagnostics use this run's test split (stage1 oracle stays on the cached one)")
                f_b_test, test_labels = f_b_test_live, preproj_test["y_B"].long()
            znorm_train = preproj_train["features_B_znorm"].double()
            scaled_target = znorm_train[selected, None] * train_target
            delta_proj, proj_ridge_lambda_effective = _ridge_or_pinv(
                h_train[selected], scaled_target, ridge_lambda, proj_ridge_lambda_scaling
            )
            if delta_proj.shape != proj_matrix.shape:
                raise ValueError(f"steer proj_ridge: delta {tuple(delta_proj.shape)} != visual.proj {tuple(proj_matrix.shape)}")
            proj_train_residual = float(
                (h_train[selected] @ delta_proj - scaled_target).norm() / scaled_target.norm().clamp_min(1e-30)
            )
            proj_delta_rel_norm = float(delta_proj.norm() / proj_matrix.norm())
            delta_proj = delta_proj.to(dev)
            proj_matrix = proj_matrix.to(dev)

            def correction_fn(activations: Mapping[str, torch.Tensor], *, _p=proj_matrix, _dp=delta_proj) -> torch.Tensor:
                # Cached-space equivalent of the folded model: normalize(h (P + dP)) - f_B.
                h = activations["preproj"].double().to(_p.device)
                folded = _l2_normalize(h @ (_p + _dp))
                return (folded - activations["global"].double().to(_p.device)).to(
                    dtype=activations["global"].dtype, device=activations["global"].device
                )

        elif stage_2_strategy == "global_mlp":
            model = _fit_global_mlp(
                f_b[selected], train_target, seed=10_000 + seed * 100 + int(selected.numel()), epochs=mlp_epochs, hidden_dim=mlp_hidden_dim
            ).to(dev)

            def correction_fn(activations: Mapping[str, torch.Tensor], *, _model=model) -> torch.Tensor:
                model_device = next(_model.parameters()).device
                with torch.no_grad():
                    out = _model(activations["global"].double().to(model_device))
                return out.to(dtype=activations["global"].dtype, device=activations["global"].device)

        elif stage_2_strategy == "concat_ridge":
            # Select the support rows before upcasting and drop the full-split
            # blocks: they are the largest tensors here (GBs for ViT-L).
            features_b_blocks_train = {b: v[selected].double() for b, v in train_data.pop("features_B_blocks").items()}
            num_target_blocks_total = len(features_b_blocks_train)
            concat_dim = sum(v.shape[1] for v in features_b_blocks_train.values())
            if verbose and concat_dim > 50_000:
                print(
                    f"{log_prefix} WARNING: concat_ridge input has {concat_dim} dims; X needs "
                    f"{int(selected.numel()) * concat_dim * 8 / 2**30:.1f} GiB in float64."
                )
            fitted, concat_info = _fit_concat_ridge(
                features_b_blocks_train,
                train_target,
                regularization=ridge_lambda,
                regularization_scaling=block_ridge_lambda_scaling,
            )
            coefficients = [c.to(dev) for c in fitted]
            if verbose:
                scales = ", ".join(f"{s:.3g}" for s in concat_info["block_scales"])
                print(
                    f"{log_prefix} prepare: concat_ridge over {num_target_blocks_total} blocks, "
                    f"input dim {concat_info['input_dim']}, lambda_eff {concat_info['effective_lambda']:.4g}, "
                    f"block scales [{scales}]"
                )

            def correction_fn(
                activations: Mapping[str, torch.Tensor],
                *,
                _coefficients=coefficients,
            ) -> torch.Tensor:
                # One block at a time, so only a single block is ever upcast/moved.
                out = None
                for block_id, coefficient in enumerate(_coefficients):
                    contribution = activations["blocks"][block_id].to(coefficient.device).double() @ coefficient
                    out = contribution if out is None else out + contribution
                return out.to(dtype=activations["global"].dtype, device=activations["global"].device)

        elif final_input:  # block_ridge, every block ridge reads B's final feature
            delta_a_blocks_train = train_data["delta_A_blocks"].double()
            if logit_space:
                block_targets = delta_a_blocks_train[selected] @ logit_map.T  # [n_sel, num_A_blocks, C]
            else:
                block_targets = delta_a_blocks_train[selected] @ logit_map.T @ p_b.T  # [n_sel, num_A_blocks, D_B]
            num_source_blocks = block_targets.shape[1]
            f_b_selected = f_b[selected]
            fitted = _fit_block_ridge(
                {b: f_b_selected for b in range(num_source_blocks)},
                block_targets,
                selected=torch.arange(int(selected.numel())),
                regularization=ridge_lambda,
                mode=block_ridge_mode,
                rho=rho,
                regularization_scaling=block_ridge_lambda_scaling,
            )
            # Shared input: sum_b X @ W_b == X @ sum_b W_b, so predict with one matmul.
            coefficient_sum = torch.stack(fitted).sum(dim=0).to(dev)

            # The independent-mode limit: ridge is linear in its target, so N
            # ridges on a shared X sum to one ridge on sum_b T_b (~ train_target
            # in the linear regime). Its accuracy isolates the smoothed carry's effect.
            equiv_lambda = ridge_lambda
            if block_ridge_lambda_scaling == "trace":
                equiv_lambda = ridge_lambda * float(f_b_selected.square().sum()) / f_b_selected.shape[0]
            equiv_coefficient = _ridge(f_b_selected, block_targets.sum(dim=1), equiv_lambda)
            if logit_space:
                stage2_global_equiv_test_acc = _logit_accuracy(f_b_test, w_b, test_labels, f_b_test @ equiv_coefficient)
            else:
                stage2_global_equiv_test_acc = _accuracy(f_b_test + f_b_test @ equiv_coefficient, w_b, test_labels)

            def correction_fn(activations: Mapping[str, torch.Tensor], *, _coef=coefficient_sum) -> torch.Tensor:
                global_act = activations["global"].double().to(_coef.device)
                return (global_act @ _coef).to(dtype=activations["global"].dtype, device=activations["global"].device)

        else:  # block_ridge
            delta_a_blocks_train = train_data["delta_A_blocks"].double()
            if logit_space:
                block_targets = delta_a_blocks_train[selected] @ logit_map.T  # [n_sel, num_A_blocks, C]
            else:
                block_targets = delta_a_blocks_train[selected] @ logit_map.T @ p_b.T  # [n_sel, num_A_blocks, D_B]

            features_b_full_train = {b: v.double() for b, v in train_data["features_B_blocks"].items()}
            num_target_blocks_total = len(features_b_full_train)
            num_source_blocks = block_targets.shape[1]
            num_target_residual = None
            num_source_residual_blocks = None
            linear_site_groups = None

            if block_granularity in {"residual", "attention"}:
                # Residual and attention layouts both expose one predictor per
                # transformer block plus the final projected feature. The latter
                # has a different width and must remain outside block grouping.
                num_target_residual = num_target_blocks_total - 1
                num_source_residual_blocks = num_source_blocks - 1
                if num_source_residual_blocks < 1:
                    raise ValueError("steer block_ridge: source has no residual blocks to target.")
                if num_target_residual < 1:
                    raise ValueError("steer block_ridge: target has no residual blocks to target.")

                residual_train = {b: features_b_full_train[b] for b in range(num_target_residual)}
                output_train = features_b_full_train[num_target_residual]
                if num_target_residual == num_source_residual_blocks:
                    grouped_residual = residual_train
                    block_group_size = 1
                elif num_target_residual > num_source_residual_blocks:
                    grouped_residual = _BLOCK_GROUP_STRATEGIES[block_group_strategy](
                        residual_train, num_source_residual_blocks
                    )
                    block_group_size = num_target_residual / num_source_residual_blocks
                else:
                    raise ValueError(
                        f"steer block_ridge: target has fewer residual blocks ({num_target_residual}) "
                        f"than source ({num_source_residual_blocks}); cannot group."
                    )
                grouped_train = dict(grouped_residual)
                grouped_train[num_source_residual_blocks] = output_train
            elif block_granularity == "linear":
                linear_site_groups = _linear_site_groups(source_pretrained_visual, target_visual)
                if len(linear_site_groups) != num_source_blocks:
                    raise ValueError(
                        f"steer linear granularity produced {len(linear_site_groups)} target groups for "
                        f"{num_source_blocks} source blocks."
                    )
                grouped_train = _group_linear_site_activations(
                    features_b_full_train, linear_site_groups, block_group_strategy
                )
                block_group_size = num_target_blocks_total / num_source_blocks
            else:  # model: exactly one source and one target block
                if num_source_blocks != 1 or num_target_blocks_total != 1:
                    raise ValueError(
                        f"steer model granularity expected one source/target block, got "
                        f"{num_source_blocks}/{num_target_blocks_total}."
                    )
                grouped_train = features_b_full_train
                block_group_size = 1

            pairing_perm = None
            if block_pairing != "identity":
                pairing_perm = _block_pairing_permutation(num_source_blocks, block_pairing, block_pairing_seed)
                # Input block b now regresses target perm[b]; everything downstream is unchanged.
                block_targets = block_targets[:, pairing_perm.to(block_targets.device)]
                block_pairing_info = {
                    "block_pairing": block_pairing,
                    "block_pairing_seed": None if block_pairing == "reversed" else block_pairing_seed,
                    "block_pairing_perm": pairing_perm.tolist(),
                }
                if verbose:
                    print(f"{log_prefix} prepare: block_pairing={block_pairing} perm={pairing_perm.tolist()}")

            local_selected = torch.arange(int(selected.numel()))
            local_blocks_train = {b: v[selected] for b, v in grouped_train.items()}
            coefficients = [
                c.to(dev)
                for c in _fit_block_ridge(
                    local_blocks_train,
                    block_targets,
                    selected=local_selected,
                    regularization=ridge_lambda,
                    mode=block_ridge_mode,
                    rho=rho,
                    regularization_scaling=block_ridge_lambda_scaling,
                )
            ]

            if block_ridge_diagnostics:
                if block_granularity != "residual" or block_group_size != 1 or "delta_A_blocks" not in test_data:
                    print(f"{log_prefix} block_ridge_diagnostics skipped: needs residual granularity, 1:1 blocks, cached test deltas.")
                else:
                    # Same space as block_targets: in logit space the residuals are already [C] logits,
                    # so there is no pinv(w_b) and no extra head projection.
                    test_targets = test_data["delta_A_blocks"].double() @ logit_map.T
                    if not logit_space:
                        test_targets = test_targets @ p_b.T
                    if pairing_perm is not None:
                        test_targets = test_targets[:, pairing_perm.to(test_targets.device)]
                    profile_head = None if logit_space else w_b
                    test_blocks = {b: v.double() for b, v in test_data["features_B_blocks"].items()}
                    block_error_profile = {
                        "mode": block_ridge_mode,
                        "rho": rho,
                        "correction_space": correction_space,
                        "train": _block_ridge_error_profile(coefficients, local_blocks_train, block_targets, head=profile_head),
                        "test": _block_ridge_error_profile(coefficients, test_blocks, test_targets, head=profile_head),
                    }
                    if verbose:
                        for split_name in ("train", "test"):
                            prof = block_error_profile[split_name]
                            for key in prof:
                                print(f"{log_prefix} block_err[{split_name}/{key}] " + " ".join(f"{v:.3f}" for v in prof[key]))

            def correction_fn(
                activations: Mapping[str, torch.Tensor],
                *,
                _coefficients=coefficients,
                _num_target_residual=num_target_residual,
                _num_source_residual_blocks=num_source_residual_blocks,
                _strategy=block_group_strategy,
                _granularity=block_granularity,
                _num_target_blocks_total=num_target_blocks_total,
                _linear_site_groups=linear_site_groups,
            ) -> torch.Tensor:
                coef_device = _coefficients[0].device
                if _granularity in {"residual", "attention"}:
                    residual = {
                        b: activations["blocks"][b].double().to(coef_device)
                        for b in range(_num_target_residual)
                    }
                    if _num_target_residual != _num_source_residual_blocks:
                        residual = _BLOCK_GROUP_STRATEGIES[_strategy](residual, _num_source_residual_blocks)
                    blocks = dict(residual)
                    blocks[_num_source_residual_blocks] = (
                        activations["blocks"][_num_target_residual].double().to(coef_device)
                    )
                elif _granularity == "linear":
                    raw_blocks = {
                        b: activations["blocks"][b].double().to(coef_device)
                        for b in range(_num_target_blocks_total)
                    }
                    blocks = _group_linear_site_activations(raw_blocks, _linear_site_groups, _strategy)
                else:
                    blocks = {
                        b: activations["blocks"][b].double().to(coef_device)
                        for b in range(_num_target_blocks_total)
                    }
                out = _predict_block_ridge(_coefficients, blocks)
                return out.to(dtype=activations["global"].dtype, device=activations["global"].device)

        # Stage 2 accuracy in *cached-tensor space*, computed exactly the way
        # steer4rebase's run.py reports it:
        #     accuracy(f_b_test + prediction, w_b, test_labels)
        # i.e. predicted from the cached test features/blocks, with no alpha
        # and no live forward pass. This is the number directly comparable to
        # the original repo's reported results; the "rebased" column printed
        # by vision_rebase.py instead goes through the live eval path
        # (activation hooks + alpha sweep), so comparing the two isolates a
        # Stage 1/2 problem from a live-integration problem.
        cached_test_activations: dict[str, Any] = {"global": f_b_test}
        if stage_2_strategy == "proj_ridge":
            cached_test_activations["preproj"] = h_test
        if need_target_blocks:
            # Left in the cached dtype: every correction_fn upcasts per block itself.
            cached_test_activations["blocks"] = dict(test_data["features_B_blocks"])
        if cached_eval_batch_size is not None:
            # Opt-in (default None leaves the branch below untouched): evaluate the cached-space check in row
            # chunks so the float64 copy of every test block never sits on the device at once (peak VRAM
            # ~ chunk x blocks instead of n_test x blocks). Rows are independent, so the result is the same.
            _chunk = int(cached_eval_batch_size)
            _n_test = f_b_test.shape[0]
            _pieces = []
            for _i in range(0, _n_test, _chunk):
                _acts: dict[str, Any] = {"global": f_b_test[_i : _i + _chunk]}
                if stage_2_strategy == "proj_ridge":
                    _acts["preproj"] = h_test[_i : _i + _chunk]
                if need_target_blocks:
                    _acts["blocks"] = {b: v[_i : _i + _chunk] for b, v in test_data["features_B_blocks"].items()}
                _pieces.append(correction_fn(_acts))
            _cached_correction = torch.cat(_pieces, dim=0)
            if logit_space:
                stage2_test_acc = _logit_accuracy(f_b_test, w_b, test_labels, _cached_correction)
            else:
                stage2_test_acc = _accuracy(f_b_test + _cached_correction, w_b, test_labels)
        elif logit_space:
            stage2_test_acc = _logit_accuracy(f_b_test, w_b, test_labels, correction_fn(cached_test_activations))
        else:
            stage2_test_acc = _accuracy(f_b_test + correction_fn(cached_test_activations), w_b, test_labels)
        # Uncorrected zero-shot accuracy of B in cached-tensor space. This must
        # match the target_zeroshot baseline vision_rebase.py measures with a
        # live forward pass; a material gap means the cached features/head do
        # not come from the model being evaluated (e.g. a cache built with the
        # source/target assignment swapped), which invalidates any comparison
        # between the cached-space diagnostics and the live "rebased" column.
        stage0_test_acc = _accuracy(f_b_test, w_b, test_labels)
        if verbose:
            print(
                f"{log_prefix} prepare: cached-space B zero-shot test acc = {stage0_test_acc:.4f} "
                f"(compare with the target_zeroshot baseline below -- they should match)"
            )
            print(
                f"{log_prefix} prepare: stage2 ({stage_2_strategy}) cached test acc = {stage2_test_acc:.4f} "
                f"(predicted from B's cached features, no alpha -- matches run.py's reported metric)"
            )
            if stage2_global_equiv_test_acc is not None:
                print(
                    f"{log_prefix} prepare: stage2 independent-equivalent global ridge cached test acc = "
                    f"{stage2_global_equiv_test_acc:.4f} (block_ridge_input='final' with mode='independent' "
                    f"reduces to this; the gap is the effect of mode='{block_ridge_mode}')"
                )

        prepared: dict[str, Any] = {
            "correction_fn": correction_fn,
            "stage_2_strategy": stage_2_strategy,
            "feature_regime": feature_regime,
            "stage1_regularization_mode": stage1_regularization_mode,
            "block_granularity": block_granularity,
            "token_pooling": token_pooling,
            "block_ridge_lambda_scaling": block_ridge_lambda_scaling,
            "block_ridge_input": block_ridge_input,
            "needs_target_blocks": need_target_blocks,
            "num_source_blocks": num_source_blocks,
            "block_group_size": block_group_size,
            "eval_basis_mismatch": eval_basis_mismatch,
            "diagnostics": {
                "stage0_test_acc": stage0_test_acc,
                "stage1_test_acc": stage1_test_acc,
                "stage2_test_acc": stage2_test_acc,
                "stage2_global_equiv_test_acc": stage2_global_equiv_test_acc,
                "stage1_kept_rank": stage1_kept_rank,
                "stage1_rank": stage1_rank,
                "stage1_regularization_mode": stage1_regularization_mode,
                "stage1_energy_threshold": stage1_energy_threshold,
                **({"block_error_profile": block_error_profile} if block_error_profile is not None else {}),
                **block_pairing_info,
            },
        }
        if stage_2_strategy == "proj_ridge":
            prepared["proj_delta"] = delta_proj.cpu()
            prepared["diagnostics"].update(
                {
                    "proj_ridge_lambda_scaling": proj_ridge_lambda_scaling,
                    "proj_ridge_lambda_effective": proj_ridge_lambda_effective,
                    "proj_ridge_train_residual_rel": proj_train_residual,
                    "proj_delta_rel_norm": proj_delta_rel_norm,
                }
            )
            if verbose:
                print(
                    f"{log_prefix} prepare: proj_ridge dP {tuple(delta_proj.shape)} (= visual.proj), "
                    f"lambda_eff {proj_ridge_lambda_effective:.4g}, train residual {proj_train_residual:.3e}, "
                    f"||dP||/||P|| {proj_delta_rel_norm:.3e}"
                )
        if integrated:
            prepared["integration_points"] = integration_points
            prepared["diagnostics"].update(integration_info)
        if logit_distill:
            prepared["stage1_mode"] = stage1_mode
            prepared["diagnostics"].update(
                {
                    "stage1_mode": stage1_mode,
                    "teacher_test_acc": teacher_test_acc,
                    "global_ridge_lambda_scaling": global_ridge_lambda_scaling,
                    "global_ridge_lambda_effective": global_ridge_lambda_effective,
                    "lpd_input": "concat_blocks" if stage_2_strategy == "concat_ridge" else "final_feature",
                }
            )
            if stage_2_strategy == "concat_ridge":
                prepared["diagnostics"].update(
                    {"concat_input_dim": concat_info["input_dim"], "concat_effective_lambda": concat_info["effective_lambda"]}
                )
        if logit_space:
            # The correction is in units of the cached head's logits. Unlike the feature-space
            # correction (whose scale cancels through pinv(w_b)), a logit offset does not rescale
            # with the head, so convert it to units of the live eval head at apply time.
            prepared["correction_space"] = correction_space
            prepared["logit_unit_scale"] = float(w_b.norm(dim=-1).mean() / live_w_b.norm(dim=-1).mean().clamp_min(1e-12))
        return prepared

    def apply_correction(self, prepared: Mapping[str, Any], *, activations: Mapping[str, torch.Tensor], alpha: float = 1.0) -> torch.Tensor:
        correction = prepared["correction_fn"](activations)
        return correction * float(alpha)

    def transport(
        self,
        *,
        source_base: Mapping[str, torch.Tensor],
        target_base: Mapping[str, torch.Tensor],
        delta: Mapping[str, torch.Tensor],
        strict: bool = False,
        prepared: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> TensorDict:
        del source_base, target_base, delta, strict, prepared, kwargs
        return {}


def _accuracy(features: torch.Tensor, head: torch.Tensor, labels: torch.Tensor) -> float:
    normed = features / features.norm(dim=1, keepdim=True).clamp_min(1e-12)
    logits = normed @ head.T
    return float(logits.argmax(dim=1).eq(labels).double().mean())


def _logit_accuracy(features: torch.Tensor, head: torch.Tensor, labels: torch.Tensor, correction: torch.Tensor) -> float:
    """Accuracy with a logit-space ``correction`` added after the head (``correction_space="logit"``)."""
    normed = features / features.norm(dim=1, keepdim=True).clamp_min(1e-12)
    logits = normed @ head.T + correction
    return float(logits.argmax(dim=1).eq(labels).double().mean())


@contextmanager
def steer_correction_context(clf_target: Any, prepared: Mapping[str, Any], *, alpha: float = 1.0):
    """
    Wrap ``clf_target.model.encode_image`` so calls during the ``with`` block
    return the L2-normalized visual feature plus ``alpha * correction``.
    Stage 1/2 are fit entirely in normalized-feature space (see
    ``_l2_normalize``), so the correction must be added there too -- not to
    the raw pooled feature -- to match the scale it was calibrated against.
    Used by vision_rebase.py's steer_mode eval branch in place of
    axpy_state_dict + load_into_model.

    With ``correction_space="logit"`` it wraps ``clf_target.forward`` instead and adds
    ``alpha * correction`` to the zero-shot logits (scaled by ``logit_scale``), never through the head.
    """
    visual = clf_target.model.visual
    if prepared["stage_2_strategy"] == "closed_form_distillation":
        with cfd.applied_task_vector(visual, prepared["cfd_delta"], alpha=alpha):
            yield
        return
    original_encode_image = clf_target.model.encode_image
    needs_blocks = bool(
        prepared.get("needs_target_blocks", prepared["stage_2_strategy"] in {"block_ridge", "concat_ridge"})
    )
    block_granularity = str(prepared.get("block_granularity", "residual"))
    token_pooling = str(prepared.get("token_pooling", "mean"))

    if prepared["stage_2_strategy"] == "proj_ridge":
        # The correction lives in B's weights: visual.proj += alpha * dP for the duration of the context.
        # encode_image only re-applies the L2 normalization every other strategy's output already has.
        proj = getattr(visual, "proj", None)
        if not isinstance(proj, nn.Parameter) or proj.shape != tuple(prepared["proj_delta"].shape):
            raise ValueError("steer proj_ridge: the target's visual.proj does not match the fitted delta.")
        original_proj = proj.detach().clone()

        def proj_encode_image(images: torch.Tensor) -> torch.Tensor:
            return _l2_normalize(original_encode_image(images))

        with torch.no_grad():
            proj.add_((float(alpha) * prepared["proj_delta"]).to(device=proj.device, dtype=proj.dtype))
        clf_target.model.encode_image = proj_encode_image
        try:
            yield
        finally:
            clf_target.model.encode_image = original_encode_image
            with torch.no_grad():
                proj.copy_(original_proj)
        return

    if prepared.get("correction_space", "feature") == "logit":
        # The correction is a logit offset: patch the classifier's forward and add it after the head,
        # in the cached head's units converted to the live head's and scaled like the logits.
        logit_unit_scale = float(prepared.get("logit_unit_scale", 1.0))
        had_instance_forward = "forward" in vars(clf_target)
        previous_forward = clf_target.forward

        @torch.no_grad()
        def patched_forward(images: torch.Tensor) -> torch.Tensor:
            if needs_blocks:
                capture_context, final_ids, expected_blocks = _activation_capture_for_visual(
                    visual, block_granularity, token_pooling
                )
                with capture_context as capture:
                    out = original_encode_image(images)
                out_norm = _l2_normalize(out)
                blocks = _complete_captured_activations(
                    capture,
                    final_output=out_norm,
                    final_ids=final_ids,
                    expected_blocks=expected_blocks,
                )
                activations = {"global": out_norm, "blocks": blocks}
            else:
                out = original_encode_image(images)
                out_norm = _l2_normalize(out)
                activations = {"global": out_norm}
            logits = zero_shot_logits_from_features(clf_target, out_norm, normalize_image_features=False)
            correction = _STEER_SINGLETON.apply_correction(prepared, activations=activations, alpha=alpha)
            logits = logits + float(clf_target.logit_scale) / logit_unit_scale * correction.to(
                dtype=logits.dtype, device=logits.device
            )
            clf_target._last_visual_features = out
            clf_target._last_image_features = out_norm
            clf_target._last_logits = logits
            return logits

        clf_target.forward = patched_forward
        try:
            yield
        finally:
            if had_instance_forward:
                clf_target.forward = previous_forward
            else:
                del clf_target.forward
        return

    def patched_encode_image(images: torch.Tensor) -> torch.Tensor:
        if needs_blocks:
            capture_context, final_ids, expected_blocks = _activation_capture_for_visual(
                visual, block_granularity, token_pooling
            )
            with capture_context as capture:
                out = original_encode_image(images)
            out_norm = _l2_normalize(out)
            blocks = _complete_captured_activations(
                capture,
                final_output=out_norm,
                final_ids=final_ids,
                expected_blocks=expected_blocks,
            )
            activations = {"global": out_norm, "blocks": blocks}
        else:
            out = original_encode_image(images)
            out_norm = _l2_normalize(out)
            activations = {"global": out_norm}
        method = _STEER_SINGLETON
        correction = method.apply_correction(prepared, activations=activations, alpha=alpha)
        return out_norm + correction.to(dtype=out_norm.dtype, device=out_norm.device)

    clf_target.model.encode_image = patched_encode_image
    try:
        yield
    finally:
        clf_target.model.encode_image = original_encode_image


_STEER_SINGLETON = SteerRebase()
register(_STEER_SINGLETON)
