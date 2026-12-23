# Closed-form masked Jacobian distillation

`steer` accepts `stage_2_strategy="closed_form_distillation"`. It transfers REFRACT's functional steering
**into the receiver's weights** with one regularized least-squares problem in the receiver's tangent space,
solved in closed form (dense `torch.linalg.solve`; no CG, gradient descent, sketching or low-rank step).

## Formulation

* `Y = P_B R D_A` is the target of the existing `global_ridge` strategy. It is the `train_target` tensor of
  `SteerRebase.prepare` (same support rows `selected`, same order, same normalization), passed **unchanged** to the
  solver. Only the reconstruction mechanism differs: `global_ridge` regresses it on `f_B`, here it is reconstructed
  through the receiver's parameters.
* `S` keeps `parameter_mask` weights of `clf_target.model.visual` (default `mlp_output` = every
  `mlp.c_proj.weight`, `name.endswith("mlp.c_proj.weight")`). Masks: a named mask, a list of name suffixes, or a
  predicate (`closed_form_distillation.PARAMETER_MASKS` / `select_parameters`).
* `J_S in R^{(m d) x p}` is the Jacobian of `f_B(x_1..x_m; theta0 + S delta)` at `delta = 0`, with
  `f_B = l2_normalize(visual(x))` (the space in which `Y` lives), `m` support images, `d` the output width.
* `delta* = argmin (1/m)||J_S delta - Y||^2 + gamma ||delta||^2`:

```
primal:  delta = (J^T J + m gamma I_p)^-1 J^T Y        (p x p system, Gram K_p = J^T J)
dual:    delta = J^T (J J^T + m gamma I_n)^-1 Y        (n x n system, Gram K_d = J J^T, n = m d)
```

`J` is never built: `MaskedJacobian` exposes `jvp(v) = J v` (`torch.func.jvp`) and `vjp(u) = J^T u`
(`torch.func.vjp`) over a `functional_call` in which only the selected tensors are differentiable inputs and the
anchor `theta0` is a private clone. Primal Gram columns are `K_p e_i = J^T(J e_i)`; the dual Gram is assembled as
described below (column fallback: `K_d e_i = J(J^T e_i)`). The ridge is added to a **clone** (`K` is reusable across `gamma`). `solver="auto"` picks the smaller Gram: primal if
`p < n`, dual if `n <= p`.

After the solve, `delta*` is a plain task vector: `theta* = theta0 + S delta*` (`merge_task_vector`,
`applied_task_vector`, `save_task_vector`; saved with `visual.` keys so it merges into a CLIP checkpoint). Inference
is the ordinary nonlinear forward of `theta*`; during evaluation `steer_correction_context` adds `alpha * delta*` in
place and restores `theta0` bit-exactly.

## Configuration (`method_params` of `method: steer`)

| key | default | meaning |
| --- | --- | --- |
| `stage_2_strategy` | - | `"closed_form_distillation"` |
| `cfd_parameter_mask` | `"mlp_output"` | named mask, suffix list or predicate |
| `cfd_solver` | `"auto"` | `primal`, `dual`, `auto` (exact), `dual_projected` (opt-in, see below), or `kfac` (**approximate**, opt-in, never chosen by `auto`) |
| `cfd_gamma` | `1.0` | positive ridge; K-FAC/GGN also supports zero via a spectral pseudoinverse |
| `cfd_gamma_grid` | none | distinct gamma values fitted on the same support using one set of curvature factors |
| `cfd_gram_max_memory_gb` | `16` | dense Gram limit; exceeding it raises `GramMemoryError` (no fallback) |
| `cfd_compute_dtype` | `"float32"` | Gram/solve dtype, `float64` for validation |
| `cfd_input_chunk` | all | examples per functional pass (memory only, exact) |
| `cfd_kfac_probes` | exact | `kfac` only: `P` Gaussian output cotangents instead of the `d` coordinate backward passes (unbiased, seeded by the run seed) |
| `cfd_kfac_variant` | `"ggn"` | shared fine-tuning K-FAC/GGN collector; existing `"expand"` configs select the same backend |
| `cfd_gram_method` | `"auto"` | dual Gram assembly: `tokens` (per-token factors, `nn.Linear` only), `columns` (JVP/VJP), `auto` = `tokens` when it applies with one worker |
| `cfd_projection_dim` / `_type` / `_seed` | - / `"gaussian_orthogonal"` / run seed | `dual_projected` only, see below |
| `cfd_gram_workers` | `1` | dense solvers: processes building disjoint Gram column ranges; one visible GPU per worker for CUDA |
| `cfd_task_vector_dir` | none | if set, saves `<task>_<target>_closed_form_task_vector.pt` |

Requires `correction_space="feature"` and `stage1_mode="delta_projection"`. `cfd_*` keys raise with any other
strategy; `cfd_kfac_*` keys raise unless `cfd_solver="kfac"`. Example (ViT-B-16 datacomp -> laion2b, `few_shot=1`):

```bash
python -m merge_and_rebase.eval.vision_rebase --config configs/vision8_steer_closed_form_distillation.json
```

Logged: selected parameter names (logger `closed_form_distillation`), number of tensors / parameters / blocks, solver,
`n`, `p`, Gram size, linearized reconstruction residual and the radial fraction of `Y`. Diagnostics are in
`prepared["diagnostics"]` (`cfd_*`); `stage2_test_acc` is the live accuracy of the merged model.

The optional gamma grid reports linearized and nonlinear relative reconstruction errors on the support,
the predicted update's norm relative to the target, cosine with the target, best nonnegative scale along that
direction, ridge objective relative to a zero update, and live validation accuracy at alpha 1. The selected
gamma maximizes validation accuracy, with ties resolved by lower linearized residual and then larger gamma.
The test accuracy and task vector correspond to the selected gamma. The run summary records every trial.
For K-FAC/GGN, each trial also reports the spectral condition number of the full regularized
block-diagonal matrix used in the solve. The ratio uses the smallest and largest eigenvalues across
all blocks, including the `m gamma` damping, computed from the existing factor spectra.
At gamma zero, K-FAC/GGN uses the spectral pseudoinverse and drops eigenvalues at or below
`machine epsilon × largest eigenvalue`. A zero minimum eigenvalue is reported as `inf` in the
log and as a null condition number with the singularity flag set in the JSON summary.

## Approximate solver: `cfd_solver="kfac"` (opt-in)

The approximate primal solver calls `finetune.regularizers.kfac_ggn.collect_curvature` on the receiver's support
batches. It tracks only the `nn.Linear` weights selected by the distillation mask and differentiates the same
output transform as the masked Jacobian. In vision this is the normalized embedding. The collector supplies
activation and gradient factors with its usual sequence normalization and accumulation. Random probes, when
requested, are averaged to estimate the full output-coordinate sum.

For a layer with `T` tokens per example the collector returns both factors divided by `T`:
`A_c = (1/T) Σ a aᵀ` and `G_c = (1/T) Σ g gᵀ`, summed over examples, tokens and (for `G`) output coordinates.
The summed curvature `J^T J` needed by distillation is approximated (K-FAC "expand") by
`(G_c ⊗ (T A_c)) / m`, so only the distillation path multiplies `A_c` by `T`; the fine-tuning regularizer keeps
its own convention. The solve uses `(G_c ⊗ T A_c) / m + m gamma I` and the exact `J^T Y` from the existing VJP.
Without the factor `T` (197 for ViT-B/16) the curvature is underestimated `T` times. The approximation is exact
when one linear layer acts on every token independently and the token outputs are concatenated.
The block solve uses eigendecompositions of the two factors, and caches them across values of `gamma`.

The factors for the 12 ViT-B/16 `c_proj` weights occupy about 0.45 GiB in FP32. Collection uses 512 backward
passes per batch with exhaustive output coordinates, or one backward pass per random probe. The block
approximation can yield a worse reconstruction than a zero update. Compare `cfd_reconstruction_rel_error`
against `1.0` and report validation accuracy alongside it.

## Per-block targets: `cfd_target="per_block"`

The analogue of `block_ridge` (mode `independent`): every residual block `l` of B solves its own ridge

`min (1/m) ||J_l delta_l - P_B R D_{A,l}||^2 + gamma ||delta_l||^2`,

where `J_l` is the Jacobian of B's **final** output with respect to the selected parameters of block `l`, `R` is the
Stage 1 map and `D_{A,l}` is the cached per-block delta of A. A source output block (`ln_post`/`proj`) is added to the
last block, so that the targets sum to `P_B R D_A`. No block has to explain the whole target, so the 12 updates do
not add up to a multiple of it as they do when independent blocks share the global target.

Requires `cfd_solver="kfac"`, `feature_regime="linear"` or `"integrated"` and `block_granularity="residual"`. The
K-FAC factors are collected once; `gamma` (or the grid) is shared by all blocks. Diagnostics report
`cfd_block_reconstruction_rel_errors` and `cfd_block_target_sum_gap`. Default: `cfd_target="global"` (unchanged).

## Dual Gram from per-token factors

For a linear layer called once per forward, `J_i = sum_t g_it (x) a_it`, where `a_it` is the layer input of token `t`
of image `i` and `g_it = d f_i / d z_it` (`d x out`) the Jacobian of the final feature with respect to the layer output.
Hence

```
K_ij = sum_layers sum_{t,s} (a_it . a_js) g_it g_js^T          (+1 inside the parenthesis if the bias is selected)
```

This is exact: no token is pooled and no term is dropped. It needs `d` backward passes per input chunk and layer
group, instead of `m d` VJP + JVP pairs. Every assembly is checked with one operator product,
`||K v - J J^T v|| / ||J J^T v||` (info key `cfd_gram_check_rel_error`, limit `1e-2`). Inputs, gradients and products
are computed in the model precision and accumulated in `cfd_compute_dtype`.

The factors live in host memory, `m d T out` numbers per layer (ViT-B/16, `m = 50`, FP32: 15.5 GiB); the number of
layers per sweep follows the available memory. The Gram is kept on the host and solved with one device copy
(Cholesky, LU if it fails). The Gram spectrum (condition number, diagnostic only) is reported as
`None` when the device cannot hold it (ViT-B/16, `m = 50`, FP64 on 16 GB). `auto` falls back to the column method when a selected parameter is not an `nn.Linear`
weight or bias, a layer is not called exactly once, one layer does not fit in memory, or the check fails;
`tokens` raises `TokenGramUnsupported` instead.

## Projected dual: `cfd_solver="dual_projected"` (opt-in)

Each image `i` gets `k = cfd_projection_dim` output directions `S_i` (`d x k`, `S_i^T S_i = (d/k) I`), either Haar
orthonormal (`gaussian_orthogonal`, default) or `k` random output coordinates (`coordinate`), drawn from
`cfd_projection_seed` (default: run seed). With `S = blockdiag(S_i)`:

```
K_r = S^T J J^T S      (mk x mk, per-token factors, k backward passes per chunk and layer group)
(K_r + m gamma I) alpha_r = S^T y          (Cholesky)
delta = J^T S alpha_r                      (one VJP)
```

`K_r` is built once and reused for every `gamma`. `k = d` gives the exact dual solution; `k < d` minimizes the
projected residual `||S^T (J delta - Y)||` and is **approximate** (info keys `cfd_approximate`,
`cfd_projected_reconstruction_rel_error`; `cfd_reconstruction_rel_error` still uses the full `J` and `Y`). Only
`nn.Linear` weights/biases are supported: there is no column fallback, which would build the full `md x md` Gram.
A failing Cholesky raises (use `float64` or a larger `gamma`). `auto` never selects this solver.

## Radial floor

`f_B` is L2-normalized, so `J_S` is orthogonal to `f_B(x_k)` for every `k`: the component of `Y_k` along `f_B(x_k)`
cannot be reconstructed whatever `gamma`. `cfd_radial_fraction` is its share of `||Y||^2`; the relative residual
cannot go below its square root.

## Complexity and memory limits

Avoiding the Jacobian does **not** avoid the dense Gram. With `m` images, output width `d`, `p` selected parameters,
`n = m d`, one functional pass costing `F`:

* dual, `tokens`: see above; dual, `columns`: `n` columns, each = 1 VJP (one example thanks to zero-cotangent chunk skipping) + 1 JVP over all `m`
  examples; memory `n^2` entries; solve `O(n^3)`.
* primal: `p` columns, each = 1 JVP + 1 VJP over all examples; memory `p^2`; solve `O(p^3)`.
* peak ~ 3 Gram-sized buffers (`K`, clone `K + m gamma I`, LU factors); only the Gram itself is checked against
  `cfd_gram_max_memory_gb`.

ViT-L/14, 128 support images, `d = 768`: `n = 98 304`, dual Gram `98 304^2` entries = **38.7 GB in FP32** (before LU
workspace). The primal Gram is generally larger (`p > 100M` for the `c_proj` weights). ViT-B/16: `p ~ 28M`, always
dual. EuroSAT with 10 shots/class: `n = 51 200` (10.5 GB per Gram copy). The exact dense solver is therefore a
*reference implementation* for small configurations (few shots / few classes); no approximation is substituted,
a too large request raises. Each worker computes its columns sequentially. With multiple workers, temporary
shards use one Gram's worth of disk space. The main process assembles the shards on the receiver device and
solves the same dense system. Parallel jobs require a single node with enough visible GPUs.

## Tests

`tests/test_closed_form_distillation.py` (synthetic open_clip-shaped transformer, FP64): JVP/VJP adjoint identity,
operators vs a test-only dense Jacobian, primal = dual = dense oracle, reconstruction/radial floor, Gram untouched
across `gamma`, memory error, nonlinear deployment vs linearization (second-order), parameter masking and
checkpoint integrity, task-vector save/merge, and the K-FAC solver (exact at one layer/token/example, dense-block
match, probes, guards). `tests/test_steer_rebase.py::test_closed_form_distillation_*`: exact
identity with the `global_ridge` target, live eval = merged receiver, validation errors.
