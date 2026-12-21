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
anchor `theta0` is a private clone. Gram columns are `K_p e_i = J^T(J e_i)` and `K_d e_i = J(J^T e_i)`; the ridge
is added to a **clone** (`K` is reusable across `gamma`). `solver="auto"` picks the smaller Gram: primal if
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
| `cfd_solver` | `"auto"` | `primal`, `dual`, `auto` (exact), or `kfac` (**approximate**, opt-in, never chosen by `auto`) |
| `cfd_gamma` | `1.0` | ridge `gamma > 0` (required: normalized output => `J` has >= m zero singular values) |
| `cfd_gram_max_memory_gb` | `16` | dense Gram limit; exceeding it raises `GramMemoryError` (no fallback) |
| `cfd_compute_dtype` | `"float32"` | Gram/solve dtype, `float64` for validation |
| `cfd_input_chunk` | all | examples per functional pass (memory only, exact) |
| `cfd_kfac_probes` | exact | `kfac` only: `P` Gaussian output cotangents instead of the `d` coordinate backward passes (unbiased, seeded by the run seed) |
| `cfd_kfac_variant` | `"expand"` | `kfac` only: `expand` or `reduce` (token treatment) |
| `cfd_task_vector_dir` | none | if set, saves `<task>_<target>_closed_form_task_vector.pt` |

Requires `correction_space="feature"` and `stage1_mode="delta_projection"`. `cfd_*` keys raise with any other
strategy; `cfd_kfac_*` keys raise unless `cfd_solver="kfac"`. Example (ViT-B-16 datacomp -> laion2b, `few_shot=1`):

```bash
python -m merge_and_rebase.eval.vision_rebase --config configs/vision8_steer_closed_form_distillation.json
```

Logged: selected parameter names (logger `closed_form_distillation`), number of tensors / parameters / blocks, solver,
`n`, `p`, Gram size, linearized reconstruction residual and the radial fraction of `Y`. Diagnostics are in
`prepared["diagnostics"]` (`cfd_*`); `stage2_test_acc` is the live accuracy of the merged model.

## Approximate solver: `cfd_solver="kfac"` (opt-in)

For configurations whose dense Gram does not fit (ViT-B/16: `p ~ 28M`, so the primal Gram is ~3 PB), the primal system
can be solved with a per-layer Kronecker approximation of `J^T J` instead of the exact Gram. **This is not the
closed-form solution of the stated problem**; it is never selected by `auto`, `info["approximate"]` is `True`, and
the log says `(APPROXIMATE)`.

For every selected `nn.Linear` weight `W_l [out, in]`, with `a` the layer input and `g_j` the gradient of output
coordinate `j` of `f_B` w.r.t. the layer output (`d` backward passes per chunk, or `P` random probes):

```
expand:  A = sum_{k,t} a a^T,           G = sum_{k,j,t} g g^T,                  J^T J|_l ~ (G (x) A) / (m T)
reduce:  A = sum_k abar abar^T,          G = sum_{k,j} (sum_t g)(sum_t g)^T,    J^T J|_l ~ (G (x) A) / m
```

`(blockdiag + m gamma I)^-1 v` is applied through `eigh(A)`, `eigh(G)` (`KfacPreconditioner`); `J^T Y` stays exact
(one VJP). Both variants are exact for one layer, one token per example and `m = 1` (tested against the dense
Gram); otherwise they ignore cross-layer and cross-token correlations.

* Memory: `sum_l (in^2 + out^2)` entries, independent of `m`: ViT-B/16, 12 `c_proj` layers, FP32: ~0.45 GiB (x2 peak).
  Cost: `d` (or `P`) backward passes per chunk + one `eigh` of 3072x3072 and 768x768 per layer.
* Requires the selected parameters to be `nn.Linear` weights; the hooks assume batch-first `[B, T, features]`
  (or `[T, B, features]`) activations.
* **Quality warning.** The exact solver minimizes the objective; K-FAC does not. On a random-init open_clip ViT
  (`width=64`, 2 blocks, 5 tokens, `d=16`), relative linearized residual vs exact dual:

  | m | gamma | exact | kfac expand | kfac reduce |
  | --- | --- | --- | --- | --- |
  | 1 | 0.1 | 0.10 | 7.99 | 39.6 |
  | 3 | 0.1 | 0.51 | 3.58 | 12.5 |
  | 48 | 0.1 | 0.95 | 1.29 | 3.61 |
  | 3 | 10 | 0.92 | 0.91 | 0.91 |

  For small `gamma` the approximation underestimates the curvature and **overshoots** (residual > 1, worse than
  `delta = 0`); for large `gamma` (ridge-dominated) it is harmless but so is the update. Check
  `cfd_reconstruction_rel_error` against `1.0` (and against the exact dual at small `m`) before trusting a K-FAC
  run. These numbers are from a toy random-init model, not from pretrained CLIP.

## Radial floor

`f_B` is L2-normalized, so `J_S` is orthogonal to `f_B(x_k)` for every `k`: the component of `Y_k` along `f_B(x_k)`
cannot be reconstructed whatever `gamma`. `cfd_radial_fraction` is its share of `||Y||^2`; the relative residual
cannot go below its square root.

## Complexity and memory limits

Avoiding the Jacobian does **not** avoid the dense Gram. With `m` images, output width `d`, `p` selected parameters,
`n = m d`, one functional pass costing `F`:

* dual: `n` columns, each = 1 VJP (one example thanks to zero-cotangent chunk skipping) + 1 JVP over all `m`
  examples; memory `n^2` entries; solve `O(n^3)`.
* primal: `p` columns, each = 1 JVP + 1 VJP over all examples; memory `p^2`; solve `O(p^3)`.
* peak ~ 3 Gram-sized buffers (`K`, clone `K + m gamma I`, LU factors); only the Gram itself is checked against
  `cfd_gram_max_memory_gb`.

ViT-L/14, 128 support images, `d = 768`: `n = 98 304`, dual Gram `98 304^2` entries = **38.7 GB in FP32** (before LU
workspace). The primal Gram is generally larger (`p > 100M` for the `c_proj` weights). ViT-B/16: `p ~ 28M`, always
dual. EuroSAT with 10 shots/class: `n = 51 200` (10.5 GB per Gram copy). The exact dense solver is therefore a
*reference implementation* for small configurations (few shots / few classes); no approximation is substituted,
a too large request raises. Per-column operator products are executed sequentially (no `vmap`), trading speed for
memory and exactness.

## Tests

`tests/test_closed_form_distillation.py` (synthetic open_clip-shaped transformer, FP64): JVP/VJP adjoint identity,
operators vs a test-only dense Jacobian, primal = dual = dense oracle, reconstruction/radial floor, Gram untouched
across `gamma`, memory error, nonlinear deployment vs linearization (second-order), parameter masking and
checkpoint integrity, task-vector save/merge, and the K-FAC solver (exact at one layer/token/example, dense-block
match, probes, guards). `tests/test_steer_rebase.py::test_closed_form_distillation_*`: exact
identity with the `global_ridge` target, live eval = merged receiver, validation errors.
