from __future__ import annotations

from collections import OrderedDict

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from merge_and_rebase.finetune.regularizers import kfac_ggn
from merge_and_rebase.rebase.methods import closed_form_distillation as cfd


class _Block(nn.Module):
    """open_clip-shaped residual block: attn (MHA) + mlp = Sequential(c_fc, gelu, c_proj), two LayerNorms."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, 2, batch_first=True)
        self.ln_2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(OrderedDict(c_fc=nn.Linear(dim, 2 * dim), gelu=nn.GELU(), c_proj=nn.Linear(2 * dim, dim)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln_1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.mlp(self.ln_2(x))


class _Transformer(nn.Module):
    def __init__(self, dim: int, depth: int) -> None:
        super().__init__()
        self.resblocks = nn.ModuleList([_Block(dim) for _ in range(depth)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.resblocks:
            x = block(x)
        return x


class _Visual(nn.Module):
    def __init__(self, dim: int = 6, depth: int = 2, out_dim: int = 4, seq: int = 3) -> None:
        super().__init__()
        self.embed = nn.Linear(5, dim)
        self.pos = nn.Parameter(torch.randn(seq, dim) * 0.1)
        self.transformer = _Transformer(dim, depth)
        self.ln_post = nn.LayerNorm(dim)
        self.proj = nn.Parameter(torch.randn(dim, out_dim) * 0.3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embed(x) + self.pos
        h = self.transformer(h)
        return self.ln_post(h[:, 0]) @ self.proj


def _make(m: int = 3, depth: int = 2, dtype=torch.float64, seed: int = 0):
    torch.manual_seed(seed)
    model = _Visual(depth=depth).to(dtype).eval()
    x = torch.randn(m, 3, 5, dtype=dtype)
    return model, x


def _operator(model, x, **kw):
    names = cfd.select_parameters(model)
    return cfd.MaskedJacobian(model, x, names, output_fn=F.normalize, **kw)


def _dense_jacobian(op: cfd.MaskedJacobian) -> torch.Tensor:
    """TEST-ONLY oracle: materializes J column by column through the JVP operator. Never used by the module."""
    cols = []
    eye = torch.eye(op.num_parameters, dtype=op.base[op.layout.names[0]].dtype)
    for i in range(op.num_parameters):
        cols.append(op.jvp_flat(eye[i]))
    return torch.stack(cols, dim=1)


def _target(op, seed: int = 1):
    g = torch.Generator().manual_seed(seed)
    dtype = op.base[op.layout.names[0]].dtype
    return 0.1 * torch.randn(op.num_examples, op.output_dim, generator=g, dtype=dtype)


# ------------------------------- masking ---------------------------------


def test_default_mask_selects_only_mlp_c_proj_weight_of_every_block() -> None:
    model, _ = _make(depth=3)
    names = cfd.select_parameters(model)
    assert names == [f"transformer.resblocks.{i}.mlp.c_proj.weight" for i in range(3)]
    layout = cfd.ParameterLayout(tuple(names), tuple(dict(model.named_parameters())[n].shape for n in names))
    d = layout.describe()
    assert d["num_tensors"] == 3 and d["num_blocks"] == 3 and d["num_parameters"] == 3 * 12 * 6
    assert cfd.select_parameters(model, ["mlp.c_fc.weight"]) == [f"transformer.resblocks.{i}.mlp.c_fc.weight" for i in range(3)]
    assert cfd.select_parameters(model, lambda n: n == "proj") == ["proj"]


def test_mask_errors_are_informative() -> None:
    model, _ = _make()
    with pytest.raises(ValueError, match="unknown parameter_mask"):
        cfd.select_parameters(model, "nope")
    with pytest.raises(ValueError, match="selected no parameter"):
        cfd.select_parameters(model, ["does.not.exist"])
    with pytest.raises(ValueError, match="selected no parameter"):
        cfd.select_parameters(nn.Linear(2, 2))


# --------------------------- Test B: adjointness ---------------------------


def test_jvp_vjp_adjoint_identity() -> None:
    model, x = _make()
    op = _operator(model, x)
    g = torch.Generator().manual_seed(5)
    v = torch.randn(op.num_parameters, generator=g, dtype=torch.float64)
    u = torch.randn(op.num_examples, op.output_dim, generator=g, dtype=torch.float64)
    lhs = (op.jvp_flat(v) * u.reshape(-1)).sum()
    rhs = (v * op.vjp_flat(u)).sum()
    torch.testing.assert_close(lhs, rhs, rtol=1e-10, atol=1e-12)
    assert abs(float(lhs)) > 1e-6  # the identity is not trivially 0 == 0


def test_operators_match_dense_oracle_and_input_chunking_is_exact() -> None:
    model, x = _make(m=4)
    op = _operator(model, x)
    chunked = _operator(model, x, input_chunk=3)
    jac = _dense_jacobian(op)
    assert jac.shape == (op.num_outputs, op.num_parameters)
    g = torch.Generator().manual_seed(2)
    v = torch.randn(op.num_parameters, generator=g, dtype=torch.float64)
    u = torch.randn(op.num_outputs, generator=g, dtype=torch.float64)
    torch.testing.assert_close(op.jvp_flat(v), jac @ v, rtol=1e-9, atol=1e-11)
    torch.testing.assert_close(op.vjp_flat(u), jac.T @ u, rtol=1e-9, atol=1e-11)
    torch.testing.assert_close(chunked.jvp_flat(v), jac @ v, rtol=1e-9, atol=1e-11)
    torch.testing.assert_close(chunked.vjp_flat(u), jac.T @ u, rtol=1e-9, atol=1e-11)
    # normalized output: J is orthogonal to f_B(x_k) for every example (documented zero singular values)
    f = op.forward().detach()
    for k in range(op.num_examples):
        rows = jac[k * op.output_dim : (k + 1) * op.output_dim]
        assert float((f[k] @ rows).abs().max()) < 1e-10


# ----------------- Test A + C: primal/dual equivalence, solve -----------------


def _closed_form_oracle(jac: torch.Tensor, y: torch.Tensor, gamma: float, m: int) -> torch.Tensor:
    p = jac.shape[1]
    a = jac.T @ jac + m * gamma * torch.eye(p, dtype=jac.dtype)
    return torch.linalg.solve(a, jac.T @ y.reshape(-1))


@pytest.mark.parametrize("m,depth", [(2, 2), (6, 1)])  # n < p (dual regime) and n > p (primal regime)
def test_primal_dual_equivalence_and_oracle(m: int, depth: int) -> None:
    model, x = _make(m=m, depth=depth)
    op = _operator(model, x)
    y = _target(op)
    gamma = 0.05
    primal = cfd.fit_closed_form(op, y, gamma=gamma, solver="primal", compute_dtype="float64")
    dual = cfd.fit_closed_form(op, y, gamma=gamma, solver="dual", compute_dtype="float64")
    dp, dd = op.layout.flatten(primal.delta), op.layout.flatten(dual.delta)
    eps = float((dp - dd).norm() / (dp.norm() + 1e-12))
    assert eps < 1e-8, eps
    oracle = _closed_form_oracle(_dense_jacobian(op), y, gamma, op.num_examples)
    torch.testing.assert_close(dp, oracle, rtol=1e-7, atol=1e-10)
    # auto picks the smaller Gram
    auto = cfd.fit_closed_form(op, y, gamma=gamma, solver="auto", compute_dtype="float64")
    assert auto.info["solver"] == ("primal" if op.num_parameters < op.num_outputs else "dual")


def test_reconstruction_improves_as_gamma_shrinks_and_solution_is_minimiser() -> None:
    model, x = _make(m=2)
    op = _operator(model, x)
    y = _target(op)
    jac = _dense_jacobian(op)
    errs = []
    for gamma in (1.0, 1e-2, 1e-6):
        res = cfd.fit_closed_form(op, y, gamma=gamma, solver="dual", compute_dtype="float64")
        errs.append(res.info["reconstruction_sq_error"])
        delta = op.layout.flatten(res.delta)

        def obj(d_, gamma=gamma):
            return float(((jac @ d_ - y.reshape(-1)) ** 2).sum() / op.num_examples + gamma * (d_**2).sum())

        for _ in range(3):  # stationary point of the ridge objective
            perturb = 1e-3 * torch.randn_like(delta)
            assert obj(delta) <= obj(delta + perturb) + 1e-12
    assert errs[0] > errs[1] > errs[2]
    # n < p and J has rank n - m (normalized output): the tangential part of Y is interpolated as gamma -> 0
    radial = cfd.radial_fraction(op.forward().detach(), y)
    floor = radial * float((y ** 2).sum())
    assert errs[2] == pytest.approx(floor, rel=1e-3, abs=1e-9)


def test_gram_is_not_modified_across_gammas_and_matches_fresh_solves() -> None:
    model, x = _make(m=2)
    op = _operator(model, x)
    y = _target(op)
    distiller = cfd.ClosedFormDistiller(op, y, solver="dual", compute_dtype="float64")
    gram_before = distiller.build_gram().clone()
    first = distiller.solve(0.5)
    second = distiller.solve(1e-3)
    assert torch.equal(distiller.build_gram(), gram_before)
    assert torch.equal(distiller.build_gram(), distiller.build_gram().T)
    fresh = cfd.fit_closed_form(op, y, gamma=1e-3, solver="dual", compute_dtype="float64")
    torch.testing.assert_close(op.layout.flatten(second.delta), op.layout.flatten(fresh.delta))
    assert not torch.allclose(op.layout.flatten(first.delta), op.layout.flatten(second.delta))


def test_float32_default_runs_on_float32_model() -> None:
    model, x = _make(dtype=torch.float32, m=2)
    op = _operator(model, x)
    res = cfd.fit_closed_form(op, _target(op), gamma=0.1)  # float32 default
    assert res.info["compute_dtype"] == "float32"
    assert all(d.dtype == torch.float32 for d in res.delta.values())
    assert all(torch.isfinite(d).all() for d in res.delta.values())


def test_parallel_dual_gram_and_solution_match_serial() -> None:
    model, x = _make(m=3)
    op = _operator(model, x, input_chunk=2)
    y = _target(op)
    serial = cfd.ClosedFormDistiller(op, y, solver="dual", compute_dtype="float64")
    parallel = cfd.ClosedFormDistiller(op, y, solver="dual", compute_dtype="float64", gram_workers=2)
    # Workers must use the operator's private anchor even when the live receiver is updated.
    with torch.no_grad():
        dict(model.named_parameters())[op.layout.names[0]].add_(1)
    torch.testing.assert_close(parallel.build_gram(), serial.build_gram(), atol=1e-12, rtol=1e-12)
    parallel_result = parallel.solve(0.5)
    assert parallel_result.info["gram_workers"] == 2
    torch.testing.assert_close(
        op.layout.flatten(parallel_result.delta), op.layout.flatten(serial.solve(0.5).delta), atol=1e-12, rtol=1e-12
    )


# --------------------- guards: memory, gamma, shapes -------------------------


def test_memory_limit_raises_before_allocating_and_never_switches_solver() -> None:
    model, x = _make(m=2)
    op = _operator(model, x)
    y = _target(op)
    tiny_limit = 1e-9  # GiB
    with pytest.raises(cfd.GramMemoryError, match="No approximate solver"):
        cfd.ClosedFormDistiller(op, y, solver="auto", gram_max_memory_gb=tiny_limit)
    with pytest.raises(cfd.GramMemoryError):
        cfd.ClosedFormDistiller(op, y, solver="primal", gram_max_memory_gb=tiny_limit)
    # the documented ViT-L/14 figure: n = 128 * 768, FP32 -> ~36 GiB (38.7 GB) for the dual Gram
    n = 128 * 768
    assert cfd.gram_memory_bytes(n, torch.float32) == n * n * 4
    assert cfd.gram_memory_bytes(n, torch.float32) / 1e9 == pytest.approx(38.65, abs=0.05)
    assert cfd.choose_solver(n, 100_000_000) == "dual" and cfd.choose_solver(10, 5) == "primal"
    assert cfd.choose_solver(5, 5) == "dual"  # n <= p -> dual


def test_invalid_inputs() -> None:
    model, x = _make(m=2)
    op = _operator(model, x)
    y = _target(op)
    with pytest.raises(ValueError, match="gamma must be > 0"):
        cfd.fit_closed_form(op, y, gamma=0.0, compute_dtype="float64")
    with pytest.raises(ValueError, match=r"shape \[m, d\]"):
        cfd.ClosedFormDistiller(op, y[:, :-1])
    with pytest.raises(ValueError, match="solver"):
        cfd.ClosedFormDistiller(op, y, solver="cg")
    with pytest.raises(ValueError, match="compute_dtype"):
        cfd.ClosedFormDistiller(op, y, compute_dtype="bfloat16")
    with pytest.raises(ValueError, match="inputs are on"):
        cfd.MaskedJacobian(model, x.to("meta"), cfd.select_parameters(model))
    with pytest.raises(ValueError, match="not found"):
        cfd.MaskedJacobian(model, x, ["nope.weight"])


# ------------- Test D + E: nonlinear deployment and masking ------------------


def test_nonlinear_deployment_matches_linearization_and_masking(tmp_path) -> None:
    model, x = _make(m=3)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    op = _operator(model, x)
    y = _target(op)
    res = cfd.fit_closed_form(op, y, gamma=0.05, solver="dual", compute_dtype="float64")

    # fitting never wrote into the receiver, and op.base is an independent anchored copy
    assert all(torch.equal(p, before[n]) for n, p in model.named_parameters())
    assert all(op.base[n].data_ptr() != dict(model.named_parameters())[n].data_ptr() for n in op.base)

    f0 = op.forward().detach()
    linear = f0 + op.jvp(res.delta)
    with cfd.applied_task_vector(model, res.delta):
        merged = F.normalize(model(x), dim=-1).detach()
        changed = {n: p.detach().clone() for n, p in model.named_parameters()}
    nonlinear_rel = float((merged - linear).norm() / (merged - f0).norm())
    # The linearization error is second order: it shrinks linearly (relative) with the step size.
    with cfd.applied_task_vector(model, res.delta, alpha=0.1):
        merged_small = F.normalize(model(x), dim=-1).detach()
    linear_small = f0 + 0.1 * op.jvp(res.delta)
    small_rel = float((merged_small - linear_small).norm() / (merged_small - f0).norm())
    assert small_rel < 0.4 * nonlinear_rel and small_rel < 0.05, (nonlinear_rel, small_rel)

    # Test E: only mlp.c_proj.weight moved; everything else bit-identical; selected ones did move
    for n in before:
        if n in op.base:
            assert not torch.equal(changed[n], before[n]), n
            torch.testing.assert_close(changed[n] - before[n], res.delta[n], rtol=1e-9, atol=1e-12)
        else:
            assert torch.equal(changed[n], before[n]), n
    # restored bit-exactly after the context
    assert all(torch.equal(p, before[n]) for n, p in model.named_parameters())

    # task vector save / load / merge into a state dict, separately from the checkpoint
    path = cfd.save_task_vector(res.delta, tmp_path / "tv.pt", key_prefix="visual.", metadata={"gamma": 0.05})
    loaded, meta = cfd.load_task_vector(path)
    assert meta == {"gamma": 0.05} and all(k.startswith("visual.") for k in loaded)
    state = {f"visual.{n}": p.detach().clone() for n, p in model.named_parameters()}
    merged_sd = cfd.merge_task_vector(state, loaded)
    for k, v in state.items():
        if k.removeprefix("visual.") in res.delta:
            torch.testing.assert_close(merged_sd[k], v + res.delta[k.removeprefix("visual.")])
        else:
            assert merged_sd[k] is v
    with pytest.raises(KeyError, match="key_prefix"):
        cfd.merge_task_vector({"a": torch.zeros(1)}, loaded)
    # plain forward of the merged state dict reproduces the in-place merge
    clone = _Visual(depth=2).to(torch.float64).eval()
    clone.load_state_dict({k.removeprefix("visual."): v for k, v in merged_sd.items()})
    torch.testing.assert_close(F.normalize(clone(x), dim=-1).detach(), merged)


# ------------------------- K-FAC solver (approximate, opt-in) -------------------------


class _OneLayer(nn.Module):
    """One selected nn.Linear (`mlp.c_proj`), one token per example: the case where K-FAC is exact for m = 1."""

    def __init__(self) -> None:
        super().__init__()
        self.mlp = nn.Sequential(OrderedDict(c_fc=nn.Linear(5, 7), gelu=nn.GELU(), c_proj=nn.Linear(7, 4)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


def _one_layer(m: int, seed: int = 0):
    torch.manual_seed(seed)
    model = _OneLayer().double().eval()
    return model, torch.randn(m, 5, dtype=torch.float64)


def test_kfac_is_exact_for_one_layer_one_token_one_example() -> None:
    model, x = _one_layer(m=1)
    op = _operator(model, x)
    y = _target(op)
    exact = cfd.fit_closed_form(op, y, gamma=0.05, solver="primal", compute_dtype="float64")
    de = op.layout.flatten(exact.delta)
    for variant in cfd.KFAC_VARIANTS:  # the previous config spelling also uses the shared collector
        approx = cfd.fit_closed_form(op, y, gamma=0.05, solver="kfac", compute_dtype="float64", kfac_variant=variant)
        da = op.layout.flatten(approx.delta)
        assert float((de - da).norm() / de.norm()) < 1e-8, variant
    assert approx.info["solver"] == "kfac" and approx.info["approximate"] is True and exact.info["approximate"] is False


def test_kfac_curvature_blocks_match_dense_gram_when_exact() -> None:
    model, x = _one_layer(m=1)
    op = _operator(model, x)
    a, g, rows = cfd.kfac_ggn_factors(op, dtype=torch.float64)
    pre = cfd.KfacPreconditioner.from_curvature(a, g, rows)
    jac = _dense_jacobian(op)
    torch.testing.assert_close(pre.dense_layer(op.layout.names[0]), jac.T @ jac, rtol=1e-9, atol=1e-11)


@pytest.mark.parametrize("sequence_first", [False, True])
def test_tutorial_kfac_reduce_matches_dense_primal_for_mean_pooled_linear(sequence_first) -> None:
    class PooledLinear(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(5, 3, bias=False, dtype=torch.float64)

        def forward(self, x):
            if sequence_first:
                return self.proj(x.transpose(0, 1)).mean(dim=0)
            return self.proj(x).mean(dim=1)

    model = PooledLinear().eval()
    x = torch.randn(4, 3, 5, dtype=torch.float64)
    op = cfd.MaskedJacobian(model, x, ["proj.weight"], input_chunk=2)
    target = torch.randn(4, 3, dtype=x.dtype)
    exact = cfd.fit_closed_form(op, target, solver="primal", gamma=0.07, compute_dtype="float64")
    reduced = cfd.fit_closed_form(
        op, target, solver="kfac", kfac_variant="tutorial_reduce", gamma=0.07, compute_dtype="float64"
    )
    torch.testing.assert_close(reduced.delta["proj.weight"], exact.delta["proj.weight"], rtol=1e-10, atol=1e-12)
    assert reduced.info["kfac_variant"] == "tutorial_reduce"


def test_kfac_regularized_condition_number_matches_full_block_diagonal() -> None:
    def diagonal(*values):
        return torch.diag(torch.tensor(values, dtype=torch.float64))

    pre = cfd.KfacPreconditioner.from_curvature(
        {"low": diagonal(0.0, 0.1), "high": diagonal(5.0, 10.0)},
        {"low": diagonal(1.0, 2.0), "high": diagonal(7.0, 9.0)},
        rows=3,
    )
    curvature = torch.block_diag(pre.dense_layer("low"), pre.dense_layer("high"))
    rhs = {"low": torch.ones(2, 2, dtype=curvature.dtype), "high": torch.eye(2, dtype=curvature.dtype)}
    undamped = torch.cat([block.flatten() for block in pre.solve(rhs, 0.0).values()])
    expected = torch.linalg.pinv(curvature, atol=pre.pseudoinverse_cutoff(), rtol=0.0, hermitian=True) @ torch.cat(
        [block.flatten() for block in rhs.values()]
    )
    torch.testing.assert_close(undamped, expected)
    for gamma in (3.0, 10.0):
        ridge = 3 * gamma
        system = curvature + ridge * torch.eye(curvature.shape[0], dtype=curvature.dtype)
        smallest, largest = pre.regularized_spectrum_bounds(ridge)
        assert smallest == pytest.approx(ridge)
        assert largest / smallest == pytest.approx(float(torch.linalg.cond(system)))


def test_kfac_solve_matches_shared_regularizer_factors_for_sequence_batches() -> None:
    model, x = _make(m=4, depth=2)
    op = _operator(model, x, input_chunk=2)
    y = _target(op)
    plan = kfac_ggn.TrackedCurvaturePlan(
        matrix_blocks={
            name: kfac_ggn.MatrixBlock(name, name.removesuffix(".weight"), bias_key=None)
            for name in op.layout.names
        },
        full_blocks={},
        param_shapes=dict(zip(op.layout.names, op.layout.shapes, strict=True)),
        ignored_trainable=[],
        actual_param_names={name: name for name in op.layout.names},
    )
    stats = kfac_ggn.collect_curvature(
        model, list(x.split(2)), plan, kfac_ggn.KfacGgnConfig(precision="fp64", fisher_num_samples_expectation=0)
    )
    result = cfd.fit_closed_form(op, y, gamma=0.5, solver="kfac", compute_dtype="float64")
    assert result.info["kfac_variant"] == "ggn"
    num_examples = stats.num_examples_ggT
    for name, rhs in op.vjp(y).items():
        curvature = torch.kron(stats.ggT[name].contiguous(), stats.aaT[name].contiguous()) / num_examples**2
        system = curvature + 0.5 * torch.eye(rhs.numel(), dtype=rhs.dtype)
        expected = torch.linalg.solve(system, rhs.flatten() / num_examples).reshape_as(rhs)
        torch.testing.assert_close(result.delta[name], expected)


def test_kfac_probes_are_seeded_and_unbiased_in_expectation() -> None:
    model, x = _one_layer(m=3)
    op = _operator(model, x)
    exact_a, exact_g, _ = cfd.kfac_ggn_factors(op, dtype=torch.float64)
    name = op.layout.names[0]
    a1, g1, _ = cfd.kfac_ggn_factors(op, probes=4000, seed=3, dtype=torch.float64)
    a2, g2, _ = cfd.kfac_ggn_factors(op, probes=4000, seed=3, dtype=torch.float64)
    assert torch.equal(g1[name], g2[name])
    torch.testing.assert_close(a1[name], exact_a[name])
    assert float((g1[name] - exact_g[name]).norm() / exact_g[name].norm()) < 0.1
    with pytest.raises(ValueError, match="positive"):
        cfd.kfac_ggn_factors(op, probes=0)
    with pytest.raises(ValueError, match="variant"):
        cfd.ClosedFormDistiller(op, _target(op), solver="kfac", kfac_variant="reduce")


def test_kfac_guards() -> None:
    model, x = _make(m=2)
    non_linear = cfd.MaskedJacobian(model, x, ["pos"], output_fn=lambda z: F.normalize(z, dim=-1))
    with pytest.raises(ValueError, match="nn.Linear"):
        cfd.fit_closed_form(non_linear, _target(non_linear), solver="kfac")
    op = _operator(model, x)
    with pytest.raises(ValueError, match="only supported with solver='kfac'"):
        cfd.ClosedFormDistiller(op, _target(op), solver="dual", kfac_probes=3)
    with pytest.raises(cfd.GramMemoryError, match="kfac factors"):
        cfd.ClosedFormDistiller(op, _target(op), solver="kfac", gram_max_memory_gb=1e-12)
    # auto never selects the approximate solver
    assert cfd.choose_solver(10, 5) in {"primal", "dual"}
    # ViT-B/16 figure: 12 x (3072^2 + 768^2) fp32 ~ 0.47 GiB
    shapes = [torch.Size([768, 3072])] * 12
    assert cfd.kfac_factor_bytes(shapes, torch.float32) / 2**30 == pytest.approx(0.447, abs=0.01)
    # the weights of the model are never modified by the curvature pass
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    cfd.fit_closed_form(op, _target(op), solver="kfac", compute_dtype="float64", gamma=0.5)
    assert all(torch.equal(p, before[n]) for n, p in model.named_parameters())
