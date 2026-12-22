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
| `cfd_gamma` | `1.0` | positive ridge; K-FAC/GGN also supports zero via a spectral pseudoinverse |
| `cfd_gamma_grid` | none | distinct gamma values fitted on the same support using one set of curvature factors |
| `cfd_gram_max_memory_gb` | `16` | dense Gram limit; exceeding it raises `GramMemoryError` (no fallback) |
| `cfd_compute_dtype` | `"float32"` | Gram/solve dtype, `float64` for validation |
| `cfd_input_chunk` | all | examples per functional pass (memory only, exact) |
| `cfd_kfac_probes` | exact | `kfac` only: `P` Gaussian output cotangents instead of the `d` coordinate backward passes (unbiased, seeded by the run seed) |
| `cfd_kfac_variant` | `"ggn"` | shared fine-tuning K-FAC/GGN collector; existing `"expand"` configs select the same backend |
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

Let `A_sum` and `G_sum` be the collected factors for a layer before averaging over the `m` examples. The
regularizer's average curvature block is `(G_sum / m) ⊗ (A_sum / m)`. Distillation solves the corresponding
summed normal equations using `(G_sum ⊗ A_sum) / m + m gamma I` and the exact `J^T Y` from the existing VJP.
The block solve uses eigendecompositions of the two factors, and caches them across values of `gamma`.

The factors for the 12 ViT-B/16 `c_proj` weights occupy about 0.45 GiB in FP32. Collection uses 512 backward
passes per batch with exhaustive output coordinates, or one backward pass per random probe. The block
approximation can yield a worse reconstruction than a zero update. Compare `cfd_reconstruction_rel_error`
against `1.0` and report validation accuracy alongside it.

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
