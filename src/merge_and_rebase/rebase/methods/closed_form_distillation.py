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
solved with a per-layer Kronecker-factored (K-FAC "expand") approximation of ``J^T J`` instead of the exact Gram
(see :func:`kfac_curvature`). ``J^T Y`` stays exact.

After fitting, ``delta*`` is an ordinary task vector (:func:`applied_task_vector`, :func:`merge_task_vector`):
inference is the plain nonlinear receiver forward of ``theta0 + S delta*``.
"""
from __future__ import annotations

import logging
import re
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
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


def _linear_modules(op: MaskedJacobian) -> dict[str, nn.Linear]:
    params = dict(op.module.named_parameters())
    modules: dict[str, nn.Linear] = {}
    for name in op.layout.names:
        owner = name.rsplit(".", 1)[0] if "." in name else ""
        sub = op.module.get_submodule(owner)
        if not name.endswith("weight") or not isinstance(sub, nn.Linear) or sub.weight is not params[name]:
            raise ValueError(
                f"solver='kfac' supports only the weight of nn.Linear modules; {name!r} is not one "
                f"(got {type(sub).__name__}). Use solver='primal'/'dual' for other parameter masks."
            )
        if not torch.equal(params[name].detach(), op.base[name]):
            raise ValueError(f"solver='kfac': {name!r} changed since the MaskedJacobian was built (theta0 anchor lost)")
        modules[name] = sub
    return modules


KFAC_VARIANTS = ("expand", "reduce")


def _batch_tokens(t: torch.Tensor, batch: int, name: str) -> torch.Tensor:
    """View a layer input/output-gradient as ``[B, T, features]`` (batch-first, or ``[T, B, features]``)."""
    if t.ndim == 2:
        return t.reshape(t.shape[0], 1, t.shape[1])
    if t.shape[0] == batch:
        return t.reshape(batch, -1, t.shape[-1])
    if t.ndim == 3 and t.shape[1] == batch:
        return t.transpose(0, 1)
    raise ValueError(f"kfac: cannot find the batch axis (size {batch}) in the input of {name!r}, shape {tuple(t.shape)}")


def kfac_curvature(
    op: MaskedJacobian,
    *,
    probes: int | None = None,
    seed: int = 0,
    dtype: torch.dtype = torch.float32,
    variant: str = "expand",
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], int]:
    """Raw K-FAC statistics ``(A_l, G_l, R)`` of ``J^T J`` for every selected ``nn.Linear`` weight.

    For a layer ``y = W a`` applied to ``R = m T`` rows (``m`` examples, ``T`` tokens), with ``g_{k,j,t}`` the
    gradient of output coordinate ``j`` of ``f`` w.r.t. the layer output at row ``(k, t)``::

        A_l = sum_{k,t}   a a^T                      (in x in)
        G_l = sum_{k,j,t} g g^T                      (out x out), exact over all d coordinates j
        J^T J |_l  ~=  (G_l (x) A_l) / R             (row-major vec of the [out, in] weight)

    That is the ``variant="expand"`` form (default) (tokens treated as independent rows, cross-token terms dropped,
    ``R = m T``). ``variant="reduce"`` first aggregates the tokens of an example, since the weight
    gradient is ``sum_t g_t a_t^T ~ (sum_t g_t)(mean_t a_t)^T``::

        A_l = sum_k   abar_k abar_k^T,  abar_k = mean_t a_{k,t}
        G_l = sum_{k,j} gsum gsum^T,    gsum = sum_t g_{k,j,t}              (``R = m``)

    Both are block-diagonal over layers and exact for one layer, one token per example and ``m = 1``; they
    are approximations otherwise (``expand`` underestimates the curvature of coherent tokens by up to ``T``). ``probes=P`` replaces the ``d`` coordinate backward passes by ``P`` Gaussian
    cotangents (``E[g_u g_u^T] = sum_j g_j g_j^T``: unbiased, scaled by ``1 / P``), seeded by ``seed``.
    """
    modules = _linear_modules(op)
    d = op.output_dim
    if probes is not None and int(probes) < 1:
        raise ValueError("kfac probes must be a positive integer")
    if variant not in KFAC_VARIANTS:
        raise ValueError(f"kfac variant must be one of {KFAC_VARIANTS}")
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    a_gram = {n: torch.zeros(mod.in_features, mod.in_features, dtype=dtype, device=op.device) for n, mod in modules.items()}
    g_gram = {n: torch.zeros(mod.out_features, mod.out_features, dtype=dtype, device=op.device) for n, mod in modules.items()}
    rows = 0
    for sl in op._slices:
        x = op.inputs[sl]
        batch = x.shape[0]
        acts: dict[str, torch.Tensor] = {}
        outs: dict[str, torch.Tensor] = {}

        def make_hook(name: str, acts=acts, outs=outs):
            def hook(_mod: nn.Module, inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
                acts[name] = inp[0].detach()
                if not out.requires_grad:
                    out.requires_grad_(True)
                outs[name] = out

            return hook

        handles = [mod.register_forward_hook(make_hook(n)) for n, mod in modules.items()]
        try:
            with torch.enable_grad():
                f = op.module(x)
                if op.output_fn is not None:
                    f = op.output_fn(f)
        finally:
            for h in handles:
                h.remove()
        names = list(modules)
        chunk_rows = None
        for n in names:
            a = _batch_tokens(acts[n], batch, n).to(dtype)
            a = a.reshape(-1, a.shape[-1]) if variant == "expand" else a.mean(dim=1)
            a_gram[n] += a.T @ a
            chunk_rows = a.shape[0]
        rows += int(chunk_rows)
        if probes is None:
            cotangents = [(torch.nn.functional.one_hot(torch.full((batch,), j), d).to(f), 1.0) for j in range(d)]
        else:
            cotangents = [
                (torch.randn(batch, d, generator=gen, dtype=torch.float64).to(device=f.device, dtype=f.dtype), 1.0 / int(probes))
                for _ in range(int(probes))
            ]
        for i, (u, scale) in enumerate(cotangents):
            grads = torch.autograd.grad(
                f, [outs[n] for n in names], grad_outputs=u, retain_graph=i < len(cotangents) - 1, allow_unused=True
            )
            for n, g in zip(names, grads, strict=True):
                if g is None:
                    continue
                g = _batch_tokens(g, batch, n).to(dtype)
                g = g.reshape(-1, g.shape[-1]) if variant == "expand" else g.sum(dim=1)
                g_gram[n] += scale * (g.T @ g)
        del f, outs, acts
    return a_gram, g_gram, rows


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
        """``(blockdiag(G (x) A) / R + ridge I)^{-1} rhs`` per layer, via ``Q_G [ (Q_G^T V Q_A) / (l_G l_A / R + ridge) ] Q_A^T``."""
        out = {}
        for n, v in rhs.items():
            (la, qa), (lg, qg) = self.eig_a[n], self.eig_g[n]
            v = v.to(qa.dtype)
            tilde = qg.T @ v @ qa
            tilde = tilde / (lg[:, None] * la[None, :] / self.rows + ridge)
            out[n] = qg @ tilde @ qa.T
        return out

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
        kfac_variant: str = "expand",
    ) -> None:
        if kfac_variant not in KFAC_VARIANTS:
            raise ValueError(f"kfac_variant must be one of {KFAC_VARIANTS}")
        if solver not in {"auto", "primal", "dual", "kfac"}:
            raise ValueError("closed_form_distillation solver must be 'auto', 'primal', 'dual' or 'kfac'")
        if kfac_probes is not None and solver != "kfac":
            raise ValueError("kfac_probes is only supported with solver='kfac'")
        if gram_max_memory_gb <= 0:
            raise ValueError("gram_max_memory_gb must be positive")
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
        self.kfac_probes, self.kfac_seed, self.kfac_variant = kfac_probes, int(kfac_seed), kfac_variant
        if self.solver == "kfac":
            self.gram_size = 0  # no dense Gram: per-layer Kronecker factors instead
            self.gram_bytes = kfac_factor_bytes(operator.layout.shapes, self.dtype)
            self.peak_bytes = KFAC_PEAK_COPIES * self.gram_bytes
        else:
            self.gram_size = self.p if self.solver == "primal" else self.n
            self.gram_bytes = gram_memory_bytes(self.gram_size, self.dtype)
            self.peak_bytes = SOLVE_PEAK_GRAM_COPIES * self.gram_bytes
        self._kfac: KfacPreconditioner | None = None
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
        size, device = self.gram_size, self.op.device
        gram = torch.empty(size, size, dtype=self.dtype, device=device)
        basis = torch.zeros(size, dtype=self.dtype, device=device)
        for i in range(size):
            basis[i] = 1.0
            if self.solver == "primal":
                column = self.op.vjp_flat(self.op.jvp_flat(basis))  # K_p e_i = J^T (J e_i)
            else:
                column = self.op.jvp_flat(self.op.vjp_flat(basis))  # K_d e_i = J (J^T e_i)
            gram[:, i] = column.to(dtype=self.dtype)
            basis[i] = 0.0
        if self.symmetrize:
            gram = 0.5 * (gram + gram.T)
        self._gram = gram
        return gram

    def _jty_flat(self) -> torch.Tensor:
        if self._jty is None:
            self._jty = self.op.vjp_flat(self.target).to(dtype=self.dtype)
        return self._jty

    # -- solve ----------------------------------------------------------------
    def solve(self, gamma: float) -> ClosedFormResult:
        """Closed-form ``delta*`` for the ridge ``gamma`` (objective ``(1/m)||J delta - Y||^2 + gamma ||delta||^2``)."""
        if not gamma > 0:
            raise ValueError(
                "ridge gamma must be > 0: with an L2-normalized receiver output J has at least m zero singular "
                "values, so the unregularized system is singular"
            )
        if self.solver == "kfac":
            if self._kfac is None:
                a_gram, g_gram, rows = kfac_curvature(
                    self.op, probes=self.kfac_probes, seed=self.kfac_seed, dtype=self.dtype, variant=self.kfac_variant
                )
                self._kfac = KfacPreconditioner.from_curvature(a_gram, g_gram, rows)
                del a_gram, g_gram
            rhs = {n: t.to(dtype=self.dtype) for n, t in self.op.vjp(self.target).items()}  # exact J^T Y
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
        pred = self.op.jvp(delta).to(dtype=self.dtype)
        residual = pred - self.target
        y_norm_sq = float((self.target.double() ** 2).sum())
        flat = self.op.layout.flatten(delta).double()
        return {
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
            "peak_gib_estimate": self.peak_bytes / 2**30,
            "reconstruction_sq_error": float((residual.double() ** 2).sum()),
            "reconstruction_rel_error": float(((residual.double() ** 2).sum() / max(y_norm_sq, 1e-300)).sqrt()),
            "delta_norm": float(flat.norm()),
        }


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
    kfac_variant: str = "expand",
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
