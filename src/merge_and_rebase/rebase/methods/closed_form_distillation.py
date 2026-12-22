"""
Closed-form masked Jacobian distillation (exact dense reference implementation).

Given a receiver ``f_B(x; theta)`` and a functional target ``Y`` (for REFRACT: ``Y = P_B R D_A``, the
``train_target`` of ``steer`` with ``stage_2_strategy='global_ridge'``), find the parameter update
``Delta theta = S delta`` -- ``S`` keeps only a masked subset of the receiver's weights, by default every
``mlp.c_proj.weight`` -- that solves, in the receiver's tangent space,

    delta* = argmin_delta  (1/m) ||J_S delta - Y||_2^2 + gamma ||delta||_2^2,
    J_S = d f_B(x_1..x_m; theta0 + S delta) / d delta |_{delta=0}   in R^{(m d) x p}.

The normal equations give two equivalent closed forms (``n = m d``):

    primal:  delta = (J^T J + m gamma I_p)^{-1}  J^T Y          (p x p system)
    dual:    delta =  J^T (J J^T + m gamma I_n)^{-1} Y          (n x n system)

``J`` is *never* materialized: it only exists through the two matrix-free operators ``J v`` (forward-mode,
``torch.func.jvp``) and ``J^T u`` (reverse-mode, ``torch.func.vjp``) of :class:`MaskedJacobian`. The Gram
matrix, however, is dense and built column by column from those operators (``K_p e_i = J^T (J e_i)``,
``K_d e_i = J (J^T e_i)``) and solved with ``torch.linalg.solve``: no iterative solver, sketch or low-rank
approximation is used anywhere. Avoiding ``J`` does **not** avoid the cost of the dense Gram matrix, see
``docs/closed_form_distillation.md`` for the complexity and memory budget.

``solver="kfac"`` is the one *approximate*, opt-in exception (never chosen by ``auto``): the primal system is
solved with the per-layer factors collected by the fine-tuning K-FAC/GGN implementation.
``J^T Y`` stays exact.

After fitting, ``delta*`` is an ordinary task vector (:func:`applied_task_vector`, :func:`merge_task_vector`):
inference is the plain nonlinear receiver forward of ``theta0 + S delta*``.
"""
from __future__ import annotations

import logging
import math
import os
import re
import shutil
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import torch
import torch.multiprocessing as mp
import torch.nn as nn
from torch.func import functional_call, jvp, vjp

from ...utils.linearization import forward_ad_safe_attention_context

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------
# Parameter masking
# --------------------------------------------------------------------------

#: Named masks (suffix match on the parameter name). ``mlp_output`` is the default of the method: the
#: output projection of the MLP of every Transformer block (``...resblocks.N.mlp.c_proj.weight``).
PARAMETER_MASKS: dict[str, tuple[str, ...]] = {"mlp_output": ("mlp.c_proj.weight",)}

ParameterMask = str | Sequence[str] | Callable[[str], bool]

_BLOCK_INDEX_PATTERN = re.compile(r"(?:^|\.)(?:resblocks|layers|layer|blocks|h)\.(\d+)\.")

_DTYPES = {"float32": torch.float32, "float64": torch.float64}


def resolve_compute_dtype(dtype: str | torch.dtype) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        if dtype not in _DTYPES.values():
            raise ValueError(f"closed_form_distillation compute dtype must be float32 or float64, got {dtype}")
        return dtype
    if dtype not in _DTYPES:
        raise ValueError(f"closed_form_distillation compute_dtype must be one of {sorted(_DTYPES)}, got {dtype!r}")
    return _DTYPES[dtype]


def _mask_predicate(mask: ParameterMask) -> Callable[[str], bool]:
    if callable(mask):
        return mask
    if isinstance(mask, str):
        if mask not in PARAMETER_MASKS:
            raise ValueError(
                f"unknown parameter_mask {mask!r}; named masks: {sorted(PARAMETER_MASKS)} "
                "(or pass a list of name suffixes / a predicate on the parameter name)"
            )
        suffixes: tuple[str, ...] = PARAMETER_MASKS[mask]
    else:
        suffixes = tuple(mask)
        if not suffixes or not all(isinstance(s, str) and s for s in suffixes):
            raise ValueError("parameter_mask must be a non-empty sequence of non-empty name suffixes")
    return lambda name: name.endswith(suffixes)


def select_parameters(module: nn.Module, mask: ParameterMask = "mlp_output") -> list[str]:
    """Names (in ``named_parameters()`` order) of the parameters kept by ``mask``.

    ``module`` must be the receiver's *own* encoder (e.g. ``clf.model.visual``): a CLIP text tower has
    ``mlp.c_proj.weight`` parameters too, and they would be selected (with an all-zero Jacobian) if the whole
    model were enumerated.
    """
    keep = _mask_predicate(mask)
    names = [name for name, _ in module.named_parameters() if keep(name)]
    if not names:
        available = [name for name, _ in module.named_parameters()]
        raise ValueError(
            f"parameter_mask {mask!r} selected no parameter of {type(module).__name__} (unsupported architecture "
            f"or parameter naming). First parameter names: {available[:8]}"
        )
    return names


@dataclass(frozen=True)
class ParameterLayout:
    """Ordering of the selected parameters. JVP, VJP and task-vector reconstruction all use this one order."""

    names: tuple[str, ...]
    shapes: tuple[torch.Size, ...]

    @property
    def sizes(self) -> tuple[int, ...]:
        return tuple(int(s.numel()) for s in self.shapes)

    @property
    def num_parameters(self) -> int:
        return sum(self.sizes)

    @property
    def num_blocks(self) -> int:
        """Number of distinct Transformer blocks covered (by the ``resblocks.N.`` style index in the names)."""
        indices = set()
        for name in self.names:
            match = _BLOCK_INDEX_PATTERN.search(name)
            if match:
                indices.add(int(match.group(1)))
        return len(indices)

    def flatten(self, tensors: Mapping[str, torch.Tensor]) -> torch.Tensor:
        self._check_keys(tensors)
        return torch.cat([tensors[n].reshape(-1) for n in self.names])

    def unflatten(self, vector: torch.Tensor) -> dict[str, torch.Tensor]:
        if vector.ndim != 1 or vector.numel() != self.num_parameters:
            raise ValueError(f"flat parameter vector must have shape ({self.num_parameters},), got {tuple(vector.shape)}")
        return {n: c.reshape(s) for n, c, s in zip(self.names, vector.split(list(self.sizes)), self.shapes, strict=True)}

    def _check_keys(self, tensors: Mapping[str, torch.Tensor]) -> None:
        if set(tensors) != set(self.names):
            raise ValueError(
                f"parameter dict keys do not match the selection: missing={sorted(set(self.names) - set(tensors))[:5]} "
                f"extra={sorted(set(tensors) - set(self.names))[:5]}"
            )
        for n, s in zip(self.names, self.shapes, strict=True):
            if tensors[n].shape != s:
                raise ValueError(f"parameter {n!r} has shape {tuple(tensors[n].shape)}, expected {tuple(s)}")

    def describe(self) -> dict[str, Any]:
        return {
            "names": list(self.names),
            "num_tensors": len(self.names),
            "num_parameters": self.num_parameters,
            "num_blocks": self.num_blocks,
        }


# --------------------------------------------------------------------------
# Matrix-free masked Jacobian
# --------------------------------------------------------------------------


class MaskedJacobian:
    """Matrix-free access to ``J_S in R^{(m d) x p}`` of ``f(x_1..x_m; theta0 + S delta)`` at ``delta = 0``.

    * the selected parameters are the explicit differentiable inputs of the functional forward; every other
      parameter / buffer is frozen (detached, never modified);
    * the selected parameters are *cloned* at construction: the model is anchored at ``theta0`` for the whole
      fit, whatever happens to ``module`` afterwards (and fitting never writes into ``module``);
    * ``deltas`` are dicts ``name -> tensor`` with the original parameter shapes; the ``*_flat`` variants use
      :class:`ParameterLayout` order. Outputs/cotangents are ``[m, d]``; flattening an output row-major gives
      the ``md`` ordering used by every Gram matrix.

    ``input_chunk`` bounds the number of examples per functional pass (memory only, the result is exact).
    """

    def __init__(
        self,
        module: nn.Module,
        inputs: torch.Tensor,
        selected_names: Sequence[str],
        *,
        output_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        input_chunk: int | None = None,
    ) -> None:
        params = dict(module.named_parameters())
        missing = [n for n in selected_names if n not in params]
        if missing:
            raise ValueError(f"selected parameters not found on {type(module).__name__}: {missing[:5]}")
        if len(set(selected_names)) != len(selected_names):
            raise ValueError("selected parameter names must be unique")
        if inputs.ndim < 2 or inputs.shape[0] < 1:
            raise ValueError(f"inputs must be a non-empty batch [m, ...], got shape {tuple(inputs.shape)}")
        if input_chunk is not None and input_chunk < 1:
            raise ValueError("input_chunk must be a positive integer")
        self.module = module
        self.output_fn = output_fn
        self.base: dict[str, torch.Tensor] = {n: params[n].detach().clone() for n in selected_names}
        devices = {t.device for t in self.base.values()}
        if len(devices) != 1:
            raise ValueError(f"selected parameters live on several devices: {sorted(map(str, devices))}")
        self.device = next(iter(devices))
        if inputs.device != self.device:
            raise ValueError(f"inputs are on {inputs.device} but the selected parameters are on {self.device}")
        self.inputs = inputs.detach()
        self.input_chunk = input_chunk
        selected = set(selected_names)
        self._fixed: dict[str, torch.Tensor] = {n: p.detach() for n, p in params.items() if n not in selected}
        self._fixed.update({n: b.detach() for n, b in module.named_buffers()})
        self.layout = ParameterLayout(
            tuple(selected_names), tuple(self.base[n].shape for n in selected_names)
        )
        self.num_examples = int(inputs.shape[0])
        step = self.num_examples if input_chunk is None else int(input_chunk)
        self._slices = [slice(i, min(i + step, self.num_examples)) for i in range(0, self.num_examples, step)]
        with torch.no_grad():
            out = self.forward(self.base)
        if out.ndim != 2:
            raise ValueError(f"the receiver forward must return [m, d] features, got shape {tuple(out.shape)}")
        self.output_dim = int(out.shape[1])
        self.output_dtype = out.dtype

    # -- sizes ---------------------------------------------------------------
    @property
    def num_outputs(self) -> int:
        """``n = m d``: number of rows of ``J_S``."""
        return self.num_examples * self.output_dim

    @property
    def num_parameters(self) -> int:
        """``p``: number of columns of ``J_S``."""
        return self.layout.num_parameters

    # -- functional forward --------------------------------------------------
    def _chunk_forward(self, selected: Mapping[str, torch.Tensor], x: torch.Tensor) -> torch.Tensor:
        out = functional_call(self.module, {**self._fixed, **selected}, (x,), strict=False)
        return self.output_fn(out) if self.output_fn is not None else out

    def forward(self, selected_parameters: Mapping[str, torch.Tensor] | None = None) -> torch.Tensor:
        """``f(x_1..x_m; selected)`` as ``[m, d]``, all unselected parameters frozen at ``theta0``."""
        selected = self.base if selected_parameters is None else dict(selected_parameters)
        self.layout._check_keys(selected)
        with forward_ad_safe_attention_context(self.device):
            return torch.cat([self._chunk_forward(selected, self.inputs[sl]) for sl in self._slices], dim=0)

    # -- operators -------------------------------------------------------------
    def jvp(self, v: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """``J_S v`` as ``[m, d]`` (forward mode, ``torch.func.jvp``)."""
        self.layout._check_keys(v)
        tangent = {n: v[n].to(device=self.device, dtype=self.base[n].dtype) for n in self.layout.names}
        outs = []
        with forward_ad_safe_attention_context(self.device):
            for sl in self._slices:
                x = self.inputs[sl]
                _, out_tangent = jvp(lambda sel, x=x: self._chunk_forward(sel, x), (self.base,), (tangent,))
                outs.append(out_tangent)
        return torch.cat(outs, dim=0)

    def vjp(self, u: torch.Tensor) -> dict[str, torch.Tensor]:
        """``J_S^T u`` for ``u`` of shape ``[m, d]`` (reverse mode, ``torch.func.vjp``).

        Chunks of examples whose cotangent is identically zero contribute exactly zero and are skipped
        (this makes ``J^T e_i`` for a basis vector cost one example, not ``m``).
        """
        if tuple(u.shape) != (self.num_examples, self.output_dim):
            raise ValueError(f"cotangent must have shape {(self.num_examples, self.output_dim)}, got {tuple(u.shape)}")
        u = u.to(self.device)
        acc = {n: torch.zeros_like(t) for n, t in self.base.items()}
        with forward_ad_safe_attention_context(self.device):
            for sl in self._slices:
                u_chunk = u[sl]
                if not bool(u_chunk.any()):
                    continue
                x = self.inputs[sl]
                out, pullback = vjp(lambda sel, x=x: self._chunk_forward(sel, x), self.base)
                (grads,) = pullback(u_chunk.to(dtype=out.dtype))
                for n in acc:
                    acc[n] += grads[n]
        return acc

    # -- flat-vector views (layout order) -----------------------------------
    def jvp_flat(self, v: torch.Tensor) -> torch.Tensor:
        """``J_S v`` for a flat ``[p]`` vector, returned flattened row-major to ``[n]``."""
        return self.jvp(self.layout.unflatten(v.to(self.device))).reshape(-1)

    def vjp_flat(self, u: torch.Tensor) -> torch.Tensor:
        """``J_S^T u`` for a flat ``[n]`` (or ``[m, d]``) cotangent, returned flat ``[p]``."""
        return self.layout.flatten(self.vjp(u.reshape(self.num_examples, self.output_dim)))


# --------------------------------------------------------------------------
# K-FAC approximation of J^T J (opt-in, approximate)
# --------------------------------------------------------------------------

#: eigh of the raw factor + its eigenvectors are alive together: ~2 factor-sized buffers at the peak.
KFAC_PEAK_COPIES = 2


def kfac_factor_bytes(shapes: Sequence[torch.Size], dtype: torch.dtype) -> int:
    """Bytes of the K-FAC factors ``A_l (in x in)`` and ``G_l (out x out)`` of every ``[out, in]`` weight."""
    item = torch.empty((), dtype=dtype).element_size()
    for shape in shapes:
        if len(shape) != 2:
            raise ValueError(f"kfac needs 2-D (nn.Linear) weights, got a parameter of shape {tuple(shape)}")
    return sum((int(s[0]) ** 2 + int(s[1]) ** 2) * item for s in shapes)


KFAC_VARIANTS = ("ggn", "expand", "tutorial_reduce")


def kfac_tutorial_reduce_factors(
    op: MaskedJacobian,
    *,
    probes: int | None = None,
    seed: int = 0,
    dtype: torch.dtype = torch.float32,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], int]:
    """Type-II K-FAC for squared feature loss (Dangel et al., §4.3 and §5).

    The output Hessian is I for half squared error. Backpropagate its
    coordinate basis through the same normalized forward used by the JVP.
    For weights shared across tokens, extend this with K-FAC-reduce
    (Eschenhagen et al., §3.2): average activations and sum the propagated
    vectors over tokens before taking outer products. Return both sums
    over examples so the summed normal equations use kron(G, A) / m.
    """
    if probes is not None and (isinstance(probes, bool) or not isinstance(probes, int) or probes < 1):
        raise ValueError("kfac probes must be a positive integer")
    modules = {}
    a_gram = {}
    g_gram = {}
    for name in op.layout.names:
        owner, _, parameter = name.rpartition(".")
        layer = op.module.get_submodule(owner)
        if parameter != "weight" or not isinstance(layer, nn.Linear):
            raise ValueError(f"solver='kfac' requires an nn.Linear weight, got {name!r}")
        modules[name] = layer
        a_gram[name] = torch.zeros(layer.in_features, layer.in_features, device=op.device, dtype=dtype)
        g_gram[name] = torch.zeros(layer.out_features, layer.out_features, device=op.device, dtype=dtype)

    def token_axis(tensor: torch.Tensor, batch: int, name: str) -> int | None:
        if tensor.ndim == 2 and tensor.shape[0] == batch:
            return None
        if tensor.ndim == 3:
            if tensor.shape[:2] == (1, 1):
                return 1
            batch_axes = [axis for axis in (0, 1) if tensor.shape[axis] == batch]
            if len(batch_axes) == 1:
                return 1 - batch_axes[0]
        raise ValueError(f"Cannot identify the image and token axes for {name}: {tuple(tensor.shape)}, batch={batch}")

    selected = {name: value.detach().requires_grad_() for name, value in op.base.items()}
    generator = torch.Generator(device=op.device).manual_seed(seed) if probes is not None else None
    basis = torch.eye(op.output_dim, dtype=op.output_dtype, device=op.device) if probes is None else None
    captured: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    def record(name: str):
        def hook(_layer, inputs, output):
            if name in captured:
                raise ValueError(f"K-FAC-reduce expects one call per layer, got multiple for {name}")
            captured[name] = (inputs[0].detach(), output)
        return hook

    handles = []
    try:
        for name, layer in modules.items():
            handles.append(layer.register_forward_hook(record(name)))
        with torch.enable_grad(), forward_ad_safe_attention_context(op.device):
            for index, sl in enumerate(op._slices, start=1):
                captured.clear()
                inputs = op.inputs[sl]
                features = op._chunk_forward(selected, inputs)
                batch = inputs.shape[0]
                outputs = tuple(captured[name][1] for name in modules)
                axes = {}
                for name, (activations, _) in captured.items():
                    axis = axes[name] = token_axis(activations, batch, name)
                    activations = activations.to(dtype=dtype)
                    if axis is not None:
                        activations = activations.mean(dim=axis)
                    a_gram[name].addmm_(activations.T, activations)

                count = op.output_dim if probes is None else probes
                for i in range(count):
                    if basis is not None:
                        vector = basis[i].expand_as(features)
                    else:
                        vector = torch.randn(features.shape, device=op.device, dtype=features.dtype, generator=generator)
                    grads = torch.autograd.grad(features, outputs, vector, retain_graph=i + 1 < count)
                    for name, grad in zip(modules, grads, strict=True):
                        grad = grad.to(dtype=dtype)
                        if axes[name] is not None:
                            grad = grad.sum(dim=axes[name])
                        g_gram[name].addmm_(grad.T, grad, alpha=1.0 if probes is None else 1.0 / probes)
                print(f"[cfd K-FAC-reduce] batch {index}/{len(op._slices)}, "
                      f"{batch} images, {count} output directions", flush=True)
    finally:
        for handle in handles:
            handle.remove()
    return a_gram, g_gram, op.num_examples


def kfac_ggn_factors(
    op: MaskedJacobian,
    *,
    probes: int | None = None,
    seed: int = 0,
    dtype: torch.dtype = torch.float32,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], int]:
    """Use the fine-tuning collector for the selected weights and the Jacobian's own output transform.

    The collector divides both factors by the number of tokens ``T`` of the layer. ``A`` is multiplied back by ``T``,
    so that ``(G (x) A) / m`` approximates the summed curvature ``J^T J`` of the distillation normal equations.
    The regularizer keeps its own normalization.
    """
    from ...finetune.regularizers import kfac_ggn

    if probes is not None and (isinstance(probes, bool) or not isinstance(probes, int) or probes < 1):
        raise ValueError("kfac probes must be a positive integer")
    params = dict(op.module.named_parameters())
    blocks = {}
    for name in op.layout.names:
        owner, _, parameter = name.rpartition(".")
        module = op.module.get_submodule(owner)
        if parameter != "weight" or not isinstance(module, nn.Linear) or module.weight is not params[name]:
            raise ValueError(f"solver='kfac' requires an nn.Linear weight, got {name!r}")
        if not torch.equal(params[name].detach(), op.base[name]):
            raise ValueError(f"solver='kfac': {name!r} changed since the MaskedJacobian was built (theta0 anchor lost)")
        # The distillation mask selects weights only. The regularizer supports augmented bias factors as well.
        blocks[name] = kfac_ggn.MatrixBlock(key=name, module_name=owner, bias_key=None)
    plan = kfac_ggn.TrackedCurvaturePlan(
        matrix_blocks=blocks,
        full_blocks={},
        param_shapes=dict(zip(op.layout.names, op.layout.shapes, strict=True)),
        ignored_trainable=[],
        actual_param_names={name: name for name in blocks},
    )
    config = kfac_ggn.KfacGgnConfig(
        precision="fp64" if dtype == torch.float64 else "fp32",
        fisher_seed=seed if probes is not None else None,
        fisher_num_samples_expectation=probes or 0,
    )
    # The collector traverses the same support batches once per factor.
    batches = [op.inputs[sl] for sl in op._slices]
    gradients = {name: param.grad for name, param in params.items()}
    training = {module: module.training for module in op.module.modules()}
    rng = torch.random.fork_rng() if probes is not None else nullcontext()
    tokens: dict[str, int] = {}
    try:
        op.module.eval()
        # Tokens per example of every selected layer, read from one forward pass.
        handles = [
            op.module.get_submodule(block.module_name).register_forward_pre_hook(
                lambda module, inputs, *, key=key: tokens.__setitem__(key, inputs[0].numel() // module.in_features)
            )
            for key, block in blocks.items()
        ]
        try:
            with torch.no_grad():
                op.module(op.inputs[:1])
        finally:
            for handle in handles:
                handle.remove()
        with rng, torch.enable_grad():
            stats = kfac_ggn.collect_curvature(
                op.module,
                batches,
                tracked_params=plan,
                config=config,
                device=op.device,
                progress_label="cfd",
                output_fn=op.output_fn if op.output_fn is not None else nn.Identity(),
            )
    finally:
        for name, grad in gradients.items():
            params[name].grad = grad
        for module, was_training in training.items():
            module.training = was_training

    if stats.num_examples_aaT != op.num_examples or stats.num_examples_ggT != op.num_examples:
        raise RuntimeError("K-FAC/GGN factors did not cover the full distillation support set")
    if probes is not None:
        for factor in stats.ggT.values():
            factor.div_(probes)  # Monte Carlo estimate of the exhaustive output-coordinate sum.
    a_gram = {name: factor * tokens[name] for name, factor in stats.aaT.items()}
    return a_gram, stats.ggT, stats.num_examples_ggT


@dataclass
class KfacPreconditioner:
    """Eigendecompositions of the K-FAC factors: ``(F + c I)^{-1} V`` for ``c`` > 0, any number of ``c``."""

    eig_a: dict[str, tuple[torch.Tensor, torch.Tensor]]
    eig_g: dict[str, tuple[torch.Tensor, torch.Tensor]]
    rows: int

    @classmethod
    def from_curvature(
        cls, a_gram: Mapping[str, torch.Tensor], g_gram: Mapping[str, torch.Tensor], rows: int
    ) -> KfacPreconditioner:
        def eig(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            values, vectors = torch.linalg.eigh(0.5 * (matrix + matrix.T))
            return values.clamp_min(0.0), vectors

        return cls({n: eig(a) for n, a in a_gram.items()}, {n: eig(g) for n, g in g_gram.items()}, rows)

    def solve(self, rhs: Mapping[str, torch.Tensor], ridge: float) -> dict[str, torch.Tensor]:
        """Apply the inverse with damping or the spectral pseudoinverse at zero damping."""
        out = {}
        cutoff = self.pseudoinverse_cutoff() if ridge == 0 else None
        for n, v in rhs.items():
            (la, qa), (lg, qg) = self.eig_a[n], self.eig_g[n]
            v = v.to(qa.dtype)
            tilde = qg.T @ v @ qa
            eigenvalues = lg[:, None] * la[None, :] / self.rows + ridge
            if cutoff is None:
                tilde = tilde / eigenvalues
            else:
                keep = eigenvalues > cutoff
                tilde = (tilde / eigenvalues.masked_fill(~keep, 1)).masked_fill(~keep, 0)
            out[n] = qg @ tilde @ qa.T
        return out

    def pseudoinverse_cutoff(self) -> float:
        """Use a global relative cutoff of one machine epsilon for undamped blocks."""
        _, largest = self.regularized_spectrum_bounds(0.0)
        eigenvalues, _ = next(iter(self.eig_a.values()))
        return torch.finfo(eigenvalues.dtype).eps * largest

    def regularized_spectrum_bounds(self, ridge: float) -> tuple[float, float]:
        """Extrema of the full block-diagonal matrix inverted by ``solve``."""
        extremes = torch.stack([
            eigen_a[[0, -1]].double() * self.eig_g[name][0][[0, -1]].double()
            for name, (eigen_a, _) in self.eig_a.items()
        ])
        smallest = float(extremes[:, 0].min()) / self.rows + ridge
        largest = float(extremes[:, 1].max()) / self.rows + ridge
        return smallest, largest

    def dense_layer(self, name: str) -> torch.Tensor:
        """Dense ``G (x) A / R`` of one layer (tests only: ``(out*in)^2`` entries)."""
        (la, qa), (lg, qg) = self.eig_a[name], self.eig_g[name]
        a, g = (qa * la) @ qa.T, (qg * lg) @ qg.T
        return torch.kron(g, a) / self.rows


# --------------------------------------------------------------------------
# Memory model, Gram matrices and closed-form solvers
# --------------------------------------------------------------------------


class GramMemoryError(RuntimeError):
    """The dense Gram matrix would exceed the configured memory limit. No approximation is substituted."""


def choose_solver(num_outputs: int, num_parameters: int) -> str:
    """Smaller Gram wins: primal if ``p < n``, dual if ``n <= p``."""
    return "primal" if num_parameters < num_outputs else "dual"


def gram_memory_bytes(size: int, dtype: torch.dtype) -> int:
    """Bytes of one dense ``size x size`` matrix."""
    return int(size) * int(size) * torch.empty((), dtype=dtype).element_size()


#: ``torch.linalg.solve`` keeps ``K`` (reusable for other gammas), the system matrix ``A = K + m gamma I``
#: (a clone) and the LU factors: about three Gram-sized buffers at the peak.
SOLVE_PEAK_GRAM_COPIES = 3


def radial_fraction(features: torch.Tensor, target: torch.Tensor) -> float:
    """``sum_k <Y_k, f_k>^2 / ||f_k||^2  /  ||Y||^2``: share of the target along the receiver's own output.

    When the receiver output is L2-normalized, ``J_S`` is orthogonal to ``f_B(x_k)`` for every example, so this
    share of ``Y`` can never be reconstructed: it is a floor on ``||J delta - Y||^2 / ||Y||^2``.
    """
    f = features.double()
    y = target.double()
    radial = ((y * f).sum(dim=1) ** 2 / (f * f).sum(dim=1).clamp_min(1e-300)).sum()
    return float(radial / (y * y).sum().clamp_min(1e-300))


@dataclass
class ClosedFormResult:
    delta: dict[str, torch.Tensor]
    info: dict[str, Any] = field(default_factory=dict)


def _gram_columns(
    operator: MaskedJacobian, solver: str, dtype: torch.dtype, start: int, stop: int, *, report: bool = False
) -> torch.Tensor:
    size = operator.num_parameters if solver == "primal" else operator.num_outputs
    columns = torch.empty(size, stop - start, dtype=dtype, device=operator.device)
    basis = torch.zeros(size, dtype=dtype, device=operator.device)
    if solver == "primal":
        inner, outer = operator.jvp_flat, operator.vjp_flat
    else:
        inner, outer = operator.vjp_flat, operator.jvp_flat
    for column in range(start, stop):
        basis[column] = 1.0
        columns[:, column - start] = outer(inner(basis))
        basis[column] = 0.0
        completed = column - start + 1
        if report and (completed % 256 == 0 or column + 1 == stop):
            print(f"[cfd] {operator.device} columns [{start}, {stop}): {completed}/{stop - start}", flush=True)
    return columns


def _write_gram_shard(
    rank: int,
    receiver: nn.Module,
    inputs: torch.Tensor,
    names: tuple[str, ...],
    output_fn: Callable[[torch.Tensor], torch.Tensor] | None,
    input_chunk: int | None,
    devices: tuple[torch.device, ...],
    ranges: tuple[tuple[int, int], ...],
    solver: str,
    dtype: torch.dtype,
    directory: Path,
) -> None:
    device = devices[rank]
    if device.type == "cuda":
        torch.cuda.set_device(device)
    operator = MaskedJacobian(receiver.to(device), inputs.to(device), names, output_fn=output_fn, input_chunk=input_chunk)
    start, stop = ranges[rank]
    print(f"[cfd] worker {rank} on {device} building Gram columns [{start}, {stop})", flush=True)
    columns = _gram_columns(operator, solver, dtype, start, stop, report=True)
    torch.save(columns.cpu(), directory / f"{rank}.pt")


class ClosedFormDistiller:
    """Direct (dense, non-iterative) primal / dual solver for the masked-Jacobian ridge problem.

    The Gram matrix is built once (``build_gram``) and cached; ``solve(gamma)`` can then be called for several
    ``gamma`` without modifying it (the ridge is added to a *clone*).
    """

    def __init__(
        self,
        operator: MaskedJacobian,
        target: torch.Tensor,
        *,
        solver: str = "auto",
        gram_max_memory_gb: float = 16.0,
        compute_dtype: str | torch.dtype = "float32",
        symmetrize: bool = True,
        kfac_probes: int | None = None,
        kfac_seed: int = 0,
        kfac_variant: str = "ggn",
        gram_workers: int = 1,
        block_names: Sequence[Sequence[str]] | None = None,
    ) -> None:
        """``block_names`` (K-FAC only) splits the problem into one independent ridge per block of parameters:
        ``target`` is then ``[m, B, d]`` and block ``b`` solves
        ``(1/m)||J_b delta_b - target[:, b]||^2 + gamma ||delta_b||^2`` with ``J_b`` the Jacobian of the final
        output with respect to ``block_names[b]``. The K-FAC factors are collected once and shared.
        """
        if kfac_variant not in KFAC_VARIANTS:
            raise ValueError(f"kfac_variant must be one of {KFAC_VARIANTS}")
        if solver not in {"auto", "primal", "dual", "kfac"}:
            raise ValueError("closed_form_distillation solver must be 'auto', 'primal', 'dual' or 'kfac'")
        if kfac_probes is not None and solver != "kfac":
            raise ValueError("kfac_probes is only supported with solver='kfac'")
        if gram_max_memory_gb <= 0:
            raise ValueError("gram_max_memory_gb must be positive")
        self.block_names = None
        self.block_targets = None
        if block_names is not None:
            if solver != "kfac":
                raise ValueError("per-block targets are only supported with solver='kfac'")
            self.block_names = tuple(tuple(names) for names in block_names)
            flat = [name for names in self.block_names for name in names]
            if sorted(flat) != sorted(operator.layout.names) or not all(self.block_names):
                raise ValueError("block_names must be non-empty groups partitioning the selected parameters")
            expected = (operator.num_examples, len(self.block_names), operator.output_dim)
            if tuple(target.shape) != expected:
                raise ValueError(f"per-block target must have shape [m, blocks, d] = {expected}, got {tuple(target.shape)}")
            self.block_targets = target.detach()
            target = target.sum(1)  # the global target, used by the diagnostics
        expected = (operator.num_examples, operator.output_dim)
        if tuple(target.shape) != expected:
            raise ValueError(
                f"target Y must have shape [m, d] = {expected} (support examples x receiver output dim), "
                f"got {tuple(target.shape)}"
            )
        if not torch.isfinite(target).all():
            raise ValueError("target Y contains non-finite values")
        self.op = operator
        self.dtype = resolve_compute_dtype(compute_dtype)
        self.m = operator.num_examples
        self.n = operator.num_outputs
        self.p = operator.num_parameters
        self.requested_solver = solver
        self.solver = choose_solver(self.n, self.p) if solver == "auto" else solver
        self.gram_max_memory_gb = float(gram_max_memory_gb)
        self.symmetrize = symmetrize
        self.target = target.detach().to(device=operator.device, dtype=self.dtype)
        self.kfac_probes, self.kfac_seed = kfac_probes, int(kfac_seed)
        self.kfac_variant = "ggn" if kfac_variant == "expand" else kfac_variant
        self.gram_workers = gram_workers
        if self.solver == "kfac":
            if isinstance(gram_workers, bool) or not isinstance(gram_workers, int) or gram_workers != 1:
                raise ValueError("parallel Gram construction is only supported with the dense solvers")
            self.gram_size = 0  # no dense Gram: per-layer Kronecker factors instead
            self.gram_bytes = kfac_factor_bytes(operator.layout.shapes, self.dtype)
            self.peak_bytes = KFAC_PEAK_COPIES * self.gram_bytes
        else:
            self.gram_size = self.p if self.solver == "primal" else self.n
            if isinstance(gram_workers, bool) or not isinstance(gram_workers, int) or not 1 <= gram_workers <= self.gram_size:
                raise ValueError(f"gram_workers must be an integer in [1, {self.gram_size}]")
            if gram_workers > 1 and operator.device.type not in {"cpu", "cuda"}:
                raise ValueError("parallel Gram construction requires a CPU or CUDA receiver")
            if gram_workers > 1 and operator.device.type == "cuda" and gram_workers > torch.cuda.device_count():
                raise ValueError(f"parallel Gram construction requires {gram_workers} visible CUDA devices")
            self.gram_bytes = gram_memory_bytes(self.gram_size, self.dtype)
            self.peak_bytes = SOLVE_PEAK_GRAM_COPIES * self.gram_bytes
        self._kfac: KfacPreconditioner | None = None
        self._gram_spectrum_bounds: tuple[float, float] | None = None
        self._gram: torch.Tensor | None = None
        self._jty: torch.Tensor | None = None
        self.check_memory()

    # -- memory -------------------------------------------------------------
    def check_memory(self) -> None:
        """Raise *before* allocating anything if the dense Gram exceeds ``gram_max_memory_gb``."""
        limit = self.gram_max_memory_gb * 2**30
        if self.gram_bytes > limit and self.solver == "kfac":
            raise GramMemoryError(
                f"closed_form_distillation kfac factors need {self.gram_bytes / 2**30:.1f} GiB, exceeding "
                f"gram_max_memory_gb={self.gram_max_memory_gb:g}. Use a smaller parameter mask or raise the limit."
            )
        if self.gram_bytes > limit:
            raise GramMemoryError(
                f"closed_form_distillation {self.solver} Gram is {self.gram_size} x {self.gram_size} "
                f"(n = m*d = {self.m}*{self.op.output_dim} = {self.n}, p = {self.p}): "
                f"{self.gram_bytes / 2**30:.1f} GiB in {str(self.dtype).removeprefix('torch.')} "
                f"(~{self.peak_bytes / 2**30:.1f} GiB peak with the solve workspace) exceeds "
                f"gram_max_memory_gb={self.gram_max_memory_gb:g}. Use fewer support examples (smaller m), a "
                "smaller parameter mask, or raise the limit. No approximate solver is substituted."
            )

    # -- Gram construction (operator products only) ---------------------------
    def build_gram(self) -> torch.Tensor:
        if self._gram is not None:
            return self._gram
        self.check_memory()
        if self.gram_workers == 1:
            gram = _gram_columns(self.op, self.solver, self.dtype, 0, self.gram_size)
        else:
            gram = self._build_parallel_gram()
        if self.symmetrize:
            gram = 0.5 * (gram + gram.T)
        self._gram = gram
        return gram

    def _build_parallel_gram(self) -> torch.Tensor:
        size = self.gram_size
        ranges = tuple(
            (rank * size // self.gram_workers, (rank + 1) * size // self.gram_workers)
            for rank in range(self.gram_workers)
        )
        device = self.op.device
        if device.type == "cuda":
            other_devices = [torch.device("cuda", i) for i in range(torch.cuda.device_count()) if i != device.index]
            devices = (device, *other_devices[: self.gram_workers - 1])
        else:
            devices = (device,) * self.gram_workers

        with TemporaryDirectory(prefix="cfd-gram-", dir=os.environ.get("CFD_GRAM_TMPDIR")) as directory_name:
            directory = Path(directory_name)
            if shutil.disk_usage(directory).free <= self.gram_bytes:
                raise GramMemoryError(f"parallel Gram shards need {self.gram_bytes / 2**30:.2f} GiB in {directory.parent}")
            # Spawn isolated processes because forward AD and attention backend contexts are process-wide.
            # Workers get a CPU copy of the exact parameter and buffer values used by the original operator.
            receiver = deepcopy(self.op.module).cpu()
            tensors = dict(receiver.named_parameters())
            tensors.update(dict(receiver.named_buffers()))
            with torch.no_grad():
                for name, value in (self.op._fixed | self.op.base).items():
                    tensors[name].copy_(value)
            mp.spawn(
                _write_gram_shard,
                args=(
                    receiver, self.op.inputs.cpu(), self.op.layout.names, self.op.output_fn, self.op.input_chunk,
                    devices, ranges, self.solver, self.dtype, directory,
                ),
                nprocs=self.gram_workers,
            )
            gram = torch.empty(size, size, dtype=self.dtype, device=device)
            for rank, (start, stop) in enumerate(ranges):
                shard = torch.load(directory / f"{rank}.pt", map_location="cpu", mmap=True, weights_only=True)
                gram[:, start:stop].copy_(shard)
                del shard
            print(f"[cfd] assembled Gram from {self.gram_workers} workers on {device}", flush=True)
            return gram

    def _jty_flat(self) -> torch.Tensor:
        if self._jty is None:
            if self.block_names is None:
                self._jty = self.op.vjp_flat(self.target).to(dtype=self.dtype)
            else:
                rhs = {}
                for b, names in enumerate(self.block_names):
                    grads = self.op.vjp(self.block_targets[:, b].to(device=self.op.device, dtype=self.dtype))
                    rhs.update({name: grads[name] for name in names})
                self._jty = self.op.layout.flatten(rhs).to(dtype=self.dtype)
        return self._jty

    # -- solve ----------------------------------------------------------------
    def solve(self, gamma: float) -> ClosedFormResult:
        """Closed-form ``delta*`` for the ridge ``gamma`` (objective ``(1/m)||J delta - Y||^2 + gamma ||delta||^2``)."""
        if not math.isfinite(gamma) or gamma < 0 or (gamma == 0 and self.solver != "kfac"):
            raise ValueError(
                "ridge gamma must be > 0 and finite for the dense solver; K-FAC/GGN also supports gamma=0 "
                "via the pseudoinverse"
            )
        if self.solver == "kfac":
            if self._kfac is None:
                collect = kfac_tutorial_reduce_factors if self.kfac_variant == "tutorial_reduce" else kfac_ggn_factors
                a_gram, g_gram, examples = collect(
                    self.op, probes=self.kfac_probes, seed=self.kfac_seed, dtype=self.dtype
                )
                # Both variants return per-example sums (with their own token aggregation).
                self._kfac = KfacPreconditioner.from_curvature(a_gram, g_gram, examples)
                del a_gram, g_gram
            rhs = self.op.layout.unflatten(self._jty_flat())
            solved = self._kfac.solve(rhs, self.m * float(gamma))
            delta = {n: t.to(dtype=self.op.base[n].dtype) for n, t in solved.items()}
            return ClosedFormResult(delta=delta, info=self.diagnostics(delta, gamma))
        gram = self.build_gram()
        system = gram.clone()  # the cached Gram is never modified: other gammas reuse it
        system.diagonal().add_(self.m * float(gamma))
        if self.solver == "primal":
            flat = torch.linalg.solve(system, self._jty_flat().unsqueeze(1)).squeeze(1)
        else:
            alpha = torch.linalg.solve(system, self.target.reshape(-1, 1)).squeeze(1)
            flat = self.op.vjp_flat(alpha).to(dtype=self.dtype)
        del system
        delta = {n: t.to(dtype=self.op.base[n].dtype) for n, t in self.op.layout.unflatten(flat).items()}
        return ClosedFormResult(delta=delta, info=self.diagnostics(delta, gamma))

    def diagnostics(self, delta: Mapping[str, torch.Tensor], gamma: float) -> dict[str, Any]:
        """Reconstruction quality ``||J delta - Y||`` (linearized) and bookkeeping of the solve."""
        pred = self.op.jvp(delta).double()
        target = self.target.double()
        y_norm_sq = float(target.square().sum())
        pred_norm_sq = float(pred.square().sum())
        alignment = float((pred * target).sum())
        residual_sq = float((pred - target).square().sum())
        delta_sq = float(self.op.layout.flatten(delta).double().square().sum())
        regularizer = self.m * gamma * delta_sq
        nonzero_target = max(y_norm_sq, 1e-300)
        info = {
            "solver": self.solver,
            "approximate": self.solver == "kfac",
            "kfac_probes": self.kfac_probes,
            "kfac_variant": self.kfac_variant if self.solver == "kfac" else None,
            "requested_solver": self.requested_solver,
            "gamma": float(gamma),
            "m": self.m,
            "d": self.op.output_dim,
            "n": self.n,
            "p": self.p,
            "compute_dtype": str(self.dtype).removeprefix("torch."),
            "gram_gib": self.gram_bytes / 2**30,
            "gram_workers": self.gram_workers,
            "peak_gib_estimate": self.peak_bytes / 2**30,
            "reconstruction_sq_error": residual_sq,
            "reconstruction_rel_error": math.sqrt(residual_sq / nonzero_target),
            "target_norm": math.sqrt(y_norm_sq),
            "linear_update_norm": math.sqrt(pred_norm_sq),
            "linear_update_norm_ratio": math.sqrt(pred_norm_sq / nonzero_target),
            "linear_update_cosine": alignment / math.sqrt(pred_norm_sq * y_norm_sq) if pred_norm_sq and y_norm_sq else None,
            "linear_best_alpha": max(0.0, alignment / pred_norm_sq) if pred_norm_sq else None,
            "objective_ratio_vs_no_update": (residual_sq + regularizer) / nonzero_target,
            "regularized_curvature_ratio": (pred_norm_sq + regularizer) / alignment if alignment > 0 else None,
            "delta_norm": math.sqrt(delta_sq),
        }
        info["target_split"] = "global" if self.block_names is None else "per_block"
        if self.block_names is not None:
            errors = []
            for b, names in enumerate(self.block_names):
                only = {n: (delta[n] if n in names else torch.zeros_like(delta[n])) for n in self.op.layout.names}
                wanted = self.block_targets[:, b].to(device=self.op.device, dtype=torch.float64)
                residual = self.op.jvp(only).double() - wanted
                errors.append(float(residual.norm() / wanted.norm().clamp_min(1e-150)))
            info["block_reconstruction_rel_errors"] = errors
        if self._kfac is not None:
            smallest, largest = self._kfac.regularized_spectrum_bounds(self.m * float(gamma))
            info.update(
                regularized_eigenvalue_min=smallest,
                regularized_eigenvalue_max=largest,
                regularized_condition_number=largest / smallest if smallest > 0 else None,
                regularized_matrix_singular=smallest == 0,
                linear_solve="pseudoinverse" if gamma == 0 else "inverse",
            )
            if gamma == 0:
                info["pseudoinverse_eigenvalue_cutoff"] = self._kfac.pseudoinverse_cutoff()
        elif self.solver == "dual":
            if self._gram_spectrum_bounds is None:
                # The dual inverse is (J J^T + m gamma I)^-1. Compute its
                # spectral bounds once and reuse them for each gamma trial.
                eigenvalues = torch.linalg.eigvalsh(self.build_gram())
                self._gram_spectrum_bounds = (float(eigenvalues[0]), float(eigenvalues[-1]))
                del eigenvalues
            smallest, largest = self._gram_spectrum_bounds
            smallest += self.m * gamma
            largest += self.m * gamma
            info.update(
                regularized_eigenvalue_min=smallest,
                regularized_eigenvalue_max=largest,
                regularized_condition_number=largest / smallest if smallest > 0 else None,
                regularized_matrix_singular=smallest <= 0,
                linear_solve="inverse",
                condition_number_matrix="J_JT_plus_m_gamma_I",
            )
        return info


def fit_closed_form(
    operator: MaskedJacobian,
    target: torch.Tensor,
    *,
    gamma: float = 1.0,
    solver: str = "auto",
    gram_max_memory_gb: float = 16.0,
    compute_dtype: str | torch.dtype = "float32",
    symmetrize: bool = True,
    kfac_probes: int | None = None,
    kfac_seed: int = 0,
    kfac_variant: str = "ggn",
    gram_workers: int = 1,
) -> ClosedFormResult:
    """One-shot :class:`ClosedFormDistiller` for a single ``gamma``."""
    distiller = ClosedFormDistiller(
        operator,
        target,
        solver=solver,
        gram_max_memory_gb=gram_max_memory_gb,
        compute_dtype=compute_dtype,
        symmetrize=symmetrize,
        kfac_probes=kfac_probes,
        kfac_seed=kfac_seed,
        kfac_variant=kfac_variant,
        gram_workers=gram_workers,
    )
    return distiller.solve(gamma)


# --------------------------------------------------------------------------
# Task vector: save / load / merge
# --------------------------------------------------------------------------


def save_task_vector(
    delta: Mapping[str, torch.Tensor], path: str | Path, *, key_prefix: str = "", metadata: Mapping[str, Any] | None = None
) -> Path:
    """Write ``delta`` (name -> tensor, original parameter shapes) separately from the receiver checkpoint.

    ``key_prefix`` is prepended to every name (e.g. ``'visual.'`` to get open_clip full-model state-dict keys, so
    that the file merges straight into a CLIP checkpoint with :func:`merge_task_vector`).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "task_vector": {f"{key_prefix}{n}": t.detach().cpu().clone() for n, t in delta.items()},
        "metadata": dict(metadata or {}),
    }
    torch.save(payload, path)
    return path


def load_task_vector(path: str | Path) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    return dict(payload["task_vector"]), dict(payload.get("metadata", {}))


def merge_task_vector(
    state_dict: Mapping[str, torch.Tensor], task_vector: Mapping[str, torch.Tensor], *, alpha: float = 1.0
) -> dict[str, torch.Tensor]:
    """``theta* = theta0 + alpha * S delta*`` on a state dict; unselected entries are returned untouched (same
    tensor objects), the input mapping is not modified."""
    unknown = [k for k in task_vector if k not in state_dict]
    if unknown:
        raise KeyError(f"task vector keys not in the checkpoint: {unknown[:5]} (check key_prefix)")
    merged = dict(state_dict)
    for name, delta in task_vector.items():
        base = state_dict[name]
        if base.shape != delta.shape:
            raise ValueError(f"task vector {name!r} has shape {tuple(delta.shape)}, checkpoint has {tuple(base.shape)}")
        merged[name] = base + float(alpha) * delta.to(device=base.device, dtype=base.dtype)
    return merged


@contextmanager
def applied_task_vector(module: nn.Module, delta: Mapping[str, torch.Tensor], *, alpha: float = 1.0):
    """Temporarily set ``theta = theta0 + alpha * S delta`` in place; ``theta0`` is restored bit-exactly on exit.

    Inside the block the receiver is the ordinary nonlinear model: no JVP/VJP/steering predictor is involved.
    """
    params = dict(module.named_parameters())
    unknown = [n for n in delta if n not in params]
    if unknown:
        raise ValueError(f"task vector parameters not found on {type(module).__name__}: {unknown[:5]}")
    originals = {n: params[n].detach().clone() for n in delta}
    try:
        with torch.no_grad():
            for n, d in delta.items():
                if params[n].shape != d.shape:
                    raise ValueError(f"task vector {n!r} has shape {tuple(d.shape)}, parameter has {tuple(params[n].shape)}")
                params[n].add_(float(alpha) * d.to(device=params[n].device, dtype=params[n].dtype))
        yield
    finally:
        with torch.no_grad():
            for n, original in originals.items():
                params[n].copy_(original)
