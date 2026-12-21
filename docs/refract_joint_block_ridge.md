# Joint ridge with per-block residual outputs

Select `method="steer"` for vision or `method="steer_text"` for text and set:

```json
{
  "feature_regime": "linear",
  "stage_2_strategy": "joint_block_ridge",
  "stage1_lambda": 1.0,
  "ridge_lambda": 1.0
}
```

Supply the existing support-size/seed/cache parameters as usual. For cached text
attention features, retain `block_source="attention"`,
`target_block_pooling="segments"` and `external_feature_pair_dir` pointing to the
requested model-pair directory. That cache must also contain `delta_A_blocks.pt`
for both train and test. Missing per-block targets fail explicitly; they are
never replaced with repeated global targets. Input caches are read-only.

For N support examples, concatenate every target block's pooled feature and its
final feature into X. The same per-block RMS scaling as `concat_ridge` is used.
Stage 1 is shared with the existing implementation: each source block delta is
mapped by the global Stage-1 logit map and the pseudoinverse of the target head,
producing T with shape [N, K, D_B]. K includes the trailing source output component.

One multi-output ridge fits `X @ W` to `T.reshape(N, K * D_B)`. Output columns use
source-block-major order, followed by the coordinates of the target feature.
The prediction is reshaped to [N, K, D_B] and **summed across K**, without division
by K. Inference adds `alpha * sum(predicted_residuals)` to the target's original
final feature before its fixed classification head.

The number of input blocks follows the target model; K follows the source model.
No depth matching, grouping, independent ridge fits or chained residual updates
are performed. Block input scaling and, in vision, `block_ridge_lambda_scaling`
retain the existing concat-ridge semantics.

`prepare()` exposes:

- `correction_fn(activations)`: aggregate [N, D_B], cast to the final feature dtype/device;
- `block_correction_fn(activations)`: separate [N, K, D_B] predictions in solve precision;
- `joint_block_info`: input/output dimensions, number of output blocks, input scales,
  effective lambda and `aggregation="sum"`.

The activations mapping has `global` and the existing contiguous integer-keyed
`blocks` mapping, including the final target feature. Predictions retain the
separate outputs rather than folding all coefficients into one aggregate map.

With a shared input matrix and regularization, ordinary linear ridge is linear
in its targets. Consequently, the sum of these predictions equals a ridge fit
to the sum of the block targets (up to numerical precision). If source block
deltas sum to the global delta, this aggregate can coincide with `concat_ridge`;
the new strategy makes the individual residual predictions available explicitly.

Existing configs, sbatch files and jobs are unchanged. To try this strategy,
pass `stage_2_strategy="joint_block_ridge"` in method parameters for a separate run.
