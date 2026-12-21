# NTK residual analysis on DataComp XL Vision8

The analysis evaluates each full-data fine-tuned checkpoint only on its own test dataset. It supports ViT-B/16 and ViT-L/14, test-set-wide statistics and nested evaluation subsets of 1, 2, 5, 10 and 20 examples per class (seed 42). These subsets do not represent few-shot training.

## Checkpoints and completion

ViT-B uses `/work/intesasanpaolo_phd/merge-and-rebase/checkpoints/ViT-B-16/datacomp_xl_s13b_b90k/<task>/full__linearized_ntk_best_ep.pt`.

ViT-L uses `/work/horizon_nextarc/bcalderara/ntk_vitl14_datacomp_vision8/ViT-L-14/datacomp_xl_s13b_b90k/<task>/full__linearized_ntk_best_ep.pt`. Cars and SVHN must use the `retry_20261130` subtree. A final task summary whose completed epoch equals its configured epochs is required. No partial-checkpoint fallback is allowed.

The retries 231683_0 and 231683_7 failed with disk quota errors; their analyses remain blocked until completed training checkpoints become available. All other 14 pairs can run independently.

## Definitions

The parameter partition is imported directly from `rebase.methods.steer._parameter_blocks_for_visual(visual, 'residual')`. Stem parameters are assigned to group 0, along with the first residual block. Each remaining transformer block has its own group, followed by the output group (`ln_post`, `proj`). This gives 13 groups for ViT-B/16 and 25 for ViT-L/14. Group names and membership rules are not reimplemented in the analysis.

Let `F(theta,x) = normalize(visual(theta,x))`. STEER's residual is `J_F(theta0,x) (theta_ft-theta0)`, partitioned into parameter groups using the existing `LinearizedModule`. The code checks that the group contributions reconstruct the full residual. Primary group logits are `scale * delta_group @ text_head.T`, which retain additivity. A pilot compares the resulting features and group norms against `_collect_linear_split` itself.

The checkpoint may renormalize the Taylor output before classification. `global.effective_feature` and `global.effective_logits` measure those actual differences. `contribution.effective_logits_tangent` is a separate first-order readout decomposition; `global.readout_linearization_error` measures its difference from the actual logit residual. No exact additivity claim is made for separately normalized group contributions.

Intermediate hidden states are Taylor-linearized with differentiable hooks. For each transformer block the analysis records mean-token and CLS L2 norms, all-token Frobenius norms, relative norms and RMS per coordinate. The default mean-token pooling follows the repository. The fixed pretrained logit lens uses CLS -> pretrained ln_post -> pretrained proj -> normalization -> task text head -> CLIP scale. It is a diagnostic lens, not a new trained classifier. Hook captures are not detached inside the JVP.

All norms are computed per example before aggregation. Norms are measured in FP32; summary reductions use FP64. Statistics include mean, population standard deviation, median, P10/P90, RMS, per-class mean and macro mean. Group cosines and cancellation ratios expose destructive interference. A large norm is evidence of change, not a standalone measure of knowledge.

## Test identity and preprocessing

The full-data configs use seed 42 for splitting validation/test, with validation fraction 0.1. Evaluation uses the standard OpenCLIP preprocessing (also for SVHN), matching the submitted full-data configurations. Class names must equal the checkpoint order. The report verifies full-test top-1 accuracy against both the pretrained and fine-tuned recorded metrics and fails if preprocessing/split fidelity is not reproduced. The test fingerprint, labels and nested subset indices must match between models.

## Run and resume

From the repository root:

```bash
mkdir -p .log/ntk_residual_analysis
.venv/bin/python scripts/submit_ntk_residual_analysis.py
.venv/bin/python scripts/submit_ntk_residual_analysis.py --submit
```

The launcher defaults to dry run. Submission first checks output writability, then schedules two GPU pilots (ViT-B Cars and ViT-L EuroSAT), 32 shards for each completed model/task pair with at most 8 analysis jobs concurrently, and an `afterany` report job. Analysis is gated by successful completion of the pilot array. The worker starts at batch 4 and halves it on CUDA OOM, preserving the same fixed 16-example output chunks. Jobs use `all_usr_prod`, 4 CPU cores and a 1-hour walltime limit. ViT-B requests 8 GB host RAM and permits 11/16/24 GB GPUs; ViT-L requests 16 GB host RAM and permits 16/24 GB GPUs. Both allow A40/L40S 45 GB as optional fallbacks recommended by the cluster. The 96 GB requirement has been removed. The generic sbatch defaults to the safe ViT-L profile; the submission helper specializes pending array tasks by architecture.

To attach to an already submitted pilot use `--pilot-job JOBID`. To change storage use `--output DIRECTORY`. Rerunning the launcher reuses valid chunks and adds pairs whose training has completed; it does not repair or restart failed training. Avoid duplicate submission while an analysis array is active.

Default output: `/work/horizon_nextarc/bcalderara/ntk_residual_analysis_vision8`.

- `pilots/<arch>/<task>/`: isolated pilot manifests and measurements.
- `measurements/<arch>/<task>/manifest.json`: checkpoint size/mtime, source-code digest, data identity, mode parameters and expected metrics.
- `measurements/<arch>/<task>/shard_*/chunk_*.pt`: atomically saved per-example norms, labels, predictions and test indices. Existing chunks are checked against their manifest and indices before reuse.
- `measurements/<arch>/<task>/summary.json`: full and K-per-class summaries, only after full test coverage.
- `statistics.csv`, `status.json`, `report.html`, PNG/PDF plots and heatmaps: aggregate artifacts.

A manifest change requires a fresh output directory. Checkpoints and existing training artifacts are never modified. Report generation is also available independently:

```bash
.venv/bin/python scripts/report_ntk_residuals.py --output DIRECTORY
```

Incomplete shards are reported as incomplete, never as full-test results. The report can be regenerated after additional completed pairs or recovered shards arrive.

## Validation

```bash
.venv/bin/python -m pytest -q tests/test_ntk_residuals.py tests/test_ntk_residual_report.py
```

Tests compare against production STEER extraction on a tiny ViT, verify zero-direction behavior, intermediate JVPs against finite differences, hook cleanup, per-example norms, nested balanced subsets, reconstruction, shard ordering and partial-test exclusion. The GPU pilots additionally verify effective logits against the official bound NTK classifier.

## Recovery on 2026-12-03

The Cars/SVHN ViT-L restarts 233553_0/233553_7 completed 35/35 and 4/4 epochs; their summaries and best/last checkpoints now exist in `retry_20261130`. All 16 pairs are ready.

The first ViT-B pilot failed because the same elementwise absolute tolerance was applied before and after the scaled CLIP readout. Independent FP32 group JVP discrepancies can pass STEER's feature check and become larger than that absolute tolerance in logit coordinates. The feature check remains unchanged. The diagnostic now projects group contributions in FP64, separately checks readout distributivity, verifies that the observed logit reconstruction discrepancy equals the head-projected feature discrepancy, and saves both errors. A regression test reproduces an amplified near-zero error and verifies that a genuine feature reconstruction failure still raises.

The replacement workflow writes into `ntk_residual_analysis_vision8/rerun_20261203` to preserve the original pilot artifacts and avoid mixing code fingerprints. Successful replacement GPU pilots are still required before full-test work starts.

## Incremental standalone HTML and unattended updates

`rerun_20261203/index.html` is the live, standalone report. It includes training metrics, 16-pair progress, scientific per-block plots, deterministic full-test/K-per-class subset coverage, per-block tables, reconstruction checks and provenance. All chart PNGs are embedded, so a downloaded HTML copy works offline. That copy is a snapshot; future server updates require downloading/reopening the updated file.

The report distinguishes available-image estimates from complete test results. K-per-class indices are selected once from the full test labels, never resampled from whichever shards arrived first. Each view shows available/expected examples and represented/expected classes. Cached summaries are invalidated when chunks or completion markers change. Mixed identities, duplicate indices and label mismatches are rejected; complete-test accuracy is checked against checkpoint metadata. Errors remain visible in the report rather than being presented as valid results.

To refresh once:

```bash
.venv/bin/python scripts/update_ntk_progress_report.py \
  --output /work/horizon_nextarc/bcalderara/ntk_residual_analysis_vision8/rerun_20261203 \
  --analysis-job 242068
```

To activate unattended refresh, add `--reschedule`. Each refresh schedules a short CPU Slurm job with `--begin=now+10minutes`, which schedules its successor while the analysis array is active. The actual interval can be longer due to CPU scheduling. No process depends on the laptop or an SSH connection; tmux is unnecessary. After the array terminates, the updater writes a final snapshot and stops scheduling successors. Slurm query failures are shown as unknown and retried. To stop the chain manually, create `STOP_AUTOUPDATE` in the output directory; the next scheduled updater stops after its snapshot.

`progress_monitor.json` records the most recent refresh and the next CPU job ID. `progress_snapshot.json` and `progress_statistics.csv` export all currently available statistics with coverage labels. The original comprehensive `report.html` job remains scheduled after the full analysis array finishes. Future calls to `submit_ntk_residual_analysis.py --submit` also schedule the incremental HTML updater.

The reference was subsequently supplied as `results/index (1).html`. The report now follows its ReFract explorer structure: dark header, horizontal model/dataset/subset/metric/statistic filters, shared/local color scales, optional cell values, heatmap cards, tooltips and expandable numerical tables. The scientific axes remain specific to this analysis: datasets versus parameter groups or intermediate transformer outputs, not ridge source/student blocks. The detailed matplotlib figures and progress/training sections are retained below the explorer.

On 2026-12-04 the pending analysis array 242068 was updated in place with `scontrol update JobId=242068 TimeLimit=01:00:00`. The sbatch default was also reduced to one hour. Completed chunks and report scheduling were preserved. `slurmscope` was not available in the environment; the update used the native Slurm command.


## Resource optimization on 2026-12-04

Measured peaks: ViT-B production shards about 2.0 GB allocated VRAM and 3.4 GB host RAM; ViT-L pilot about 8.45 GB allocated VRAM and 7 GB host RAM. Average CPU consumption in observed jobs was less than one core, so pending jobs were reduced from 8 to 4 requested CPUs, with `NumCPUs`, `CPUsPerTask`, `MinCPUsNode` and `TresPerTask` updated consistently.

`scripts/resize_ntk_analysis_resources.py --job 242068 --apply` updated only pending tasks, preserving the array ID, priority age, dependencies, completed chunks and manifest identities. The actual change is recorded in `rerun_20261203/resource_update_20261204.json`. No numerical analysis code was changed. Running/completed tasks are never resized by this helper. It is also called automatically for future submissions. ViT-L immediately started on node gervasoni (RTX5000 16 GB); ViT-B tasks started on germano/pippobaudo (11 GB).

## Supervised recovery on 2026-12-05

After the resource migration, 180/512 shards completed, 331 failed with `No CUDA GPUs are available` on rezzonico, and one ViT-L SVHN shard timed out on gervasoni. This was not a model-memory error. The controller excludes the RTX5000 16 GB *feature family* from new requests: the site's job-submit policy refuses `--exclude`, so naming an excluded node is not a supported submission mechanism. ViT-B permits 11/24 GB and A40/L40S 45 GB fallbacks; ViT-L permits 24 GB and A40/L40S 45 GB fallbacks. SVHN ViT-L starts with a two-hour limit.

`scripts/supervise_ntk_recovery.py` runs in tmux session `ntk-recovery`, logs to `.log/ntk_residual_analysis/supervision_20261205.log`, and persists its state/history under `rerun_20261203/supervision/state.json`. It checks only missing markers, so the 180 completed shards and valid chunks of timed-out shards are reused with the original manifest identities. Existing numerical analysis code remains unchanged.

The first submission is an isolated full shard for each of ViT-B, ViT-L and ViT-L SVHN. Each family must pass its canary before parallel use. At most eight tasks are pending/running at once. A GPU preflight in the sbatch validates CUDA visibility and a real GPU matrix multiplication before loading the checkpoint or data.

The controller checks outcomes every minute. Recognized node/CUDA failures disable the failing GPU feature family for future submissions. CUDA OOM promotes the GPU-memory profile; host OOM increases RAM; timeouts increase the time limit up to four hours, reusing existing chunks. Every shard is limited to three recovery attempts. Quota/disk exhaustion pauses submission; unknown/numerical errors are blocked for inspection rather than retried blindly. These safeguards cannot guarantee hardware will never fail; they bound retries and keep the cause visible.

Join the controller with `tmux attach -t ntk-recovery`; detach with Ctrl-b, then d. The supervisor survives closing SSH or the laptop. To stop further submissions without cancelling running jobs, create `supervision/STOP` in the output directory. Restarting the controller reuses its persisted state and checks actual Slurm outcomes before submitting anything else.

HTML refresh jobs use the current recovery batch IDs from the persisted state. Multiple IDs are passed in the environment rather than a comma-delimited `--export` value, preserving all monitored arrays. Final scientific reports are scheduled after automatic recovery finishes; unresolved items remain explicitly incomplete.

## Readable HTML without JavaScript

The initial downloaded explorer depended on JavaScript to populate every numerical table, leaving an empty shell in viewers that disable scripts. `scripts/render_ntk_static.py` now renders a literal numerical overview and detailed per-block/full-test/K-per-class tables. The live explorer also includes the literal overview and links to `results_readable.html` for the full no-JavaScript version. The standalone export embeds full-test PNG figures but no executable script or external dependency.

`scripts/export_ntk_readable.py --output ROOT --destination FILE.html` refreshes all available summaries from the validated chunk identities and writes the readable file. It also repairs the previously supplied local copy. Accuracy mismatches do not disappear: the descriptive norms remain available with `CALCOLATO · DA VERIFICARE` and the measured/reference prediction-count discrepancy. These are not accepted as final results. Corrupt identities, labels or duplicate indices still prevent display of the affected pair.

The original strict final-report accuracy checks remain in place. The readable export makes provisional data inspectable instead of presenting blank tables. It does not waive validation or modify checkpoints or numerical residuals.

## A/B distribution-profile similarity

The HTML now compares A=ViT-B/16 with B=ViT-L/14 on each task and evaluation subset. The proxy is the distribution of mean STEER contribution norms, not a direct measure of knowledge. For feature/logit space separately, normalize each model's per-group `mean L2` vector by its sum. Rebin transformer-group mass to 12 relative-depth intervals using overlap weights (the 24 ViT-L groups are paired); retain the output group as its own bin. The stem stays with the first transformer group, following the original repository partition.

The score is `S = 1 - sqrt(JS(p,q))`, using base-2 logarithms: 1 for identical distributions and 0 for disjoint support. This compares the shape of the norm-mass profile, discarding overall magnitude. Norm shares are not additive knowledge/energy attributions, and the alignment is by depth rather than learned neuron correspondence.

Comparisons require the same test fingerprint and identical selected example IDs. Cases with checkpoint-validation failures are shown as provisional/hatching, never validated. The current incorrect standard-preprocessing SVHN ViT-B measurement is excluded using the separate preprocessing diagnostic. Zero-mass profiles have no defined score.

`profile_similarity/` contains scores in CSV/JSON and PNG/PDF overview/per-dataset figures. The HTML embeds them without JavaScript and includes K-per-class score tables. `scripts/add_ntk_profile_comparison.py --output ROOT` updates existing HTML while verifying that prior cells and figures remain intact. Both regular generators include this section for future updates.

The A/B section additionally shows visible, side-by-side distribution tables per dataset, including native parameter-group IDs (ViT-B block i versus ViT-L blocks 2i–2i+1), feature/logit shares in percent, and B-minus-A differences in percentage points. The stem stays in the first group and output stays separate. Each complete profile sums to 100%; these are shares of summed contribution norms, not additive knowledge attributions.

Two static heatmaps display paired A/B shares and signed differences on the full test comparisons. Missing or excluded comparisons are gray, not zero. Full-test tables use the same numerical scale limits as the heatmaps; K-per-class tables use local color limits and remain available in native HTML details. The full aligned values are exported to `profile_similarity/block_distributions.csv`, with `_pct` and `_delta_pp` column units. Existing scientific result cells outside the comparison section are checked unchanged by the HTML updater.
