# REFRACT-joint transfer

Joint predictor: `method=steer` (vision), `method=steer_text` (text),
`stage_2_strategy=concat_ridge`. One ridge fits the Stage 1 global feature
correction from all target residual-block pooled activations plus its final
feature. Each input block is scaled by its RMS norm, as in the existing vision
implementation. This is distinct from `global_ridge` (final feature only) and
`block_ridge` (separate block targets).

Defaults: linear/NTK source, ridge_lambda=stage1_lambda=1, alpha=1 fixed.
Vision: all vision8 tasks, K=1,2,5,10,20 per class, seeds 33,54,89 (120 runs/pair).
Text: snli,mnli,sick,qnli,rte,scitail, K=200,300,500 per class, seeds 33,54,89 (54 runs/pair).
Text uses converted T5-base encoder checkpoints from
`/work/intesasanpaolo_phd/merge-and-rebase/checkpoints_t5_converted/t5base_6text_noreg_ntk`.
Both target heads are built from nearest class means on training examples before
Stage 1. Text evaluation retains the existing cap of 2000 evaluation examples
and 4000 training candidates. The support-size/seed grids follow the requested sweep. Text feature caches
are separated by seed to keep each cached split paired with its data loader.

Submit from `/homes/bcalderara/merge-and-rebase`:

```bash
sbatch scripts/run_refract_joint_vitb16_laion2b.sbatch
sbatch scripts/run_refract_joint_vitl14_datacomp.sbatch
sbatch scripts/run_refract_joint_t5_large.sbatch
sbatch scripts/run_refract_joint_roberta_base.sbatch
```

The runner resolves each array index, writes its exact runtime config under
`results/refract_joint/<pair>_<task>_K<K>_seed<S>/config.json`, builds its text
head, then evaluates. Dry run: `.venv/bin/python scripts/run_refract_joint.py
roberta_base 0 --dry-run`. The base text configs are templates; use the runner
to resolve the task-specific head path. Slurm logs live in `logs/refract_joint_*`.
The scripts use this checkout and its existing `.venv`, not another user's
checkout or a frozen code snapshot.

Existing vision generators: `configs/vision8_steer_concat/make_configs.py`;
existing launchers: `scripts/slurm/{submit_vision_concatridge,vision_concatridge}.sh`.
Those launchers refer to `/homes/fbozzoli` and an old snapshot, so these new
sbatch files replace them for this run. Text concat_ridge and encoder support
were added to this checkout for these experiments (encoder wrapper ported from
local branch `t5-enc`).

Text joint now uses `target_block_pooling=segments`, ported from the existing
`origin/steer-unified` implementation: each residual block contributes
[premise mean; hypothesis mean; global mean], followed by the original final
head feature. T5 splits at one EOS; RoBERTa at the double EOS separator and
excludes BOS from the premise mean. Segment feature caches use `__segpool`
so they cannot reuse global-only block features. The nearest-mean target
head and Stage 1 feature space retain their original dimensions.

Vision reads the two requested `features/linear_feature/<pair>` caches.
For ViT-B -> ViT-L on SVHN only, the runner switches the cache root to
`features/steer_svhn96_source_only`, applies resize96/pad with no augmentation
to the source loader, and keeps the target loader on CLIP preprocessing.
Explicit cache tags preserve the existing directory names without SVHN suffixes.
All eight tasks have the required train/test tensors in these selected caches.

The four sbatch files follow `run_vitb16_laion2b_full_fewshot.sbatch`: account
`bcalde_phd`, environment-selected `PYTHON`, inherited HF cache, backup SLURM
logs and per-task/per-shot logs with seed and job IDs. Exact runtime JSON configs
are saved alongside the logs under `.log/refract_joint_<pair>/<task>/<K>_shots/`.
The previous `scripts/slurm/` entrypoints are compatibility symlinks.

Corrected relaunch: all text runs read `features_B_blocks_src-attention_pool-mean_segpool.pt`
from the supplied ntk_segment_pooling cache, validate live attention inputs against the
cached values, and use the matching encoder mean-pooling wrapper for RoBERTa.
No source/target features are recomputed or written to the input cache.
Outputs, heads, SLURM logs, runtime configs and relative runtime caches now live under
`/work/intesasanpaolo_phd/merge-and-rebase/results/refract_joint_attention_segments_20261116/`.
The previous home-based runs are preserved separately.

Automatic recovery is scheduled as dispatcher job 207972, depending on completion
of arrays 207800/207803/207805/207806 and success of home-cache preparation job
207956. It scans all 348 configurations after those dependencies finish and submits
one GPU array (max 4 concurrent tasks) for failed/missing results only. The manifest
and submitted array ID are saved under the result root as recovery_manifest_*.json
and recovery_submission_*.json. Successful summaries are checked again before each
retry. Recovery uses the home HF cache with dataset-specific preparation locks.

2026-11-17: Dataset caches now live under
`/work/horizon_nextarc/bcalderara/hf_cache` (`datasets`, `hub`, `xet`, `modules`).
The home dataset-cache path redirects there. Shared source caches are preserved;
the three previously corrupted vision dataset caches are rebuilt independently.
`submit_failed_joint_blocks.py` preserves successful joint_block_ridge results and
submits only missing/failed configurations, dependent on sequential validation of
all 14 datasets by `prepare_joint_block_dataset_cache.sbatch`. Feature cache
locations remain the ones specified for vision, attention segments and SVHN.
