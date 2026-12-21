#!/bin/bash
#SBATCH --job-name=vitl14_datacomp_ntk_restart
#SBATCH --chdir=/homes/bcalderara/merge-and-rebase
#SBATCH --output=.log/vitl14_datacomp_ntk_vision8/restart_20261201/job_%A_%a.out
#SBATCH --error=.log/vitl14_datacomp_ntk_vision8/restart_20261201/job_%A_%a.err
#SBATCH --array=0,7
#SBATCH --time=24:00:00
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --constraint="gpu_RTXPro6000B_96G"
#SBATCH --account=bcalde_phd
#SBATCH --partition=boost_usr_prod

set -euo pipefail
PROJECT_ROOT=/homes/bcalderara/merge-and-rebase
cd "$PROJECT_ROOT"
PYTHON="${PYTHON:-${PROJECT_ROOT}/.venv/bin/python}"
export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export HF_HOME=/work/horizon_nextarc/bcalderara/hf_cache
export HF_HUB_CACHE="${HF_HOME}/hub"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export HF_HUB_DISABLE_PROGRESS_BARS=1
export OMP_NUM_THREADS=8
export MR_SERIALIZE_HF_DATASET_PREPARE=1
# Use standard dataset preprocessing, including for SVHN.
export MR_SVHN_PREPROCESS=0

TASKS=(Cars EuroSAT DTD MNIST RESISC45 GTSRB SUN397 SVHN)
INDEX=${SLURM_ARRAY_TASK_ID:?Submit as a Slurm array}
if (( INDEX < 0 || INDEX >= ${#TASKS[@]} )); then
    echo "Invalid array index: $INDEX" >&2
    exit 1
fi
TASK=${TASKS[$INDEX]}
CONFIG=src/merge_and_rebase/finetune/configs/vision-ntk-vitl14-datacomp-vision8-retry.yaml
RUN_CONFIG=".log/vitl14_datacomp_ntk_vision8/restart_20261201/config_${SLURM_ARRAY_JOB_ID}_${INDEX}.yaml"
# Keep the NTK anchor at the original pretraining; restart the complete schedule.
# Give each task a unique metric log path and preserve any previous partial files.
"$PYTHON" - "$CONFIG" "$RUN_CONFIG" "$TASK" "$SLURM_ARRAY_JOB_ID" <<'CONFIG_PY'
import json
import os
from pathlib import Path
import sys
import tempfile
import yaml
source, destination, task, job = sys.argv[1:]
cfg = yaml.safe_load(Path(source).read_text())
common = cfg['common']
assert common['strategy']['forward_mode'] == 'linearized_ntk'
assert common['train']['early_stopping'] is False
assert common['data']['batch_size'] * common['train']['accumulate_grad_batches'] == 128
assert cfg['datasets'][task]['train']['epochs'] == {'Cars': 35, 'SVHN': 4}[task]
root = Path(common['output']['out_dir'])
root.mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryFile(dir=root) as probe:
    for _ in range(8):
        probe.write(bytes(1024 * 1024))
    probe.flush()
    os.fsync(probe.fileno())
common['logging']['local_log_dir'] = str(root / 'logs' / task / f'job_{job}')
common['logging']['run_name'] = f'{task}_job_{job}'
common['logging']['log_every_n_steps'] = 500
cfg['datasets_order'] = [task]
Path(destination).write_text(yaml.safe_dump(cfg, sort_keys=False))
task_dir = root / 'ViT-L-14' / 'datacomp_xl_s13b_b90k' / task
for name in ('full__linearized_ntk_best_ep.pt', 'full__linearized_ntk_last_ep.pt', 'full__linearized_ntk.json'):
    previous = task_dir / name
    if previous.exists():
        backup = task_dir / 'previous_attempts' / f'before_job_{job}'
        backup.mkdir(parents=True, exist_ok=True)
        previous.rename(backup / name)
print(f'Validated config: {task}, {cfg["datasets"][task]["train"]["epochs"]} epochs, output {root}', flush=True)
CONFIG_PY
echo "Task: $TASK; ViT-L-14/datacomp_xl_s13b_b90k; linearized NTK; seed 42"
echo "Config: $RUN_CONFIG; node: $(hostname)"
"$PYTHON" -m merge_and_rebase.finetune.train_vision \
    --vision-config "$RUN_CONFIG" --datasets "$TASK" --device cuda

# A successful process exit alone is insufficient: verify all epochs and outputs.
"$PYTHON" - "$RUN_CONFIG" "$TASK" <<'VERIFY_PY'
import json
from pathlib import Path
import sys
import yaml
config, task = sys.argv[1:]
cfg = yaml.safe_load(Path(config).read_text())
expected = cfg['datasets'][task]['train']['epochs']
root = Path(cfg['common']['output']['out_dir']) / 'ViT-L-14' / 'datacomp_xl_s13b_b90k' / task
summary = json.loads((root / 'full__linearized_ntk.json').read_text())
if summary['last_epoch'] != expected or summary['hparams']['epochs'] != expected:
    raise RuntimeError(f'Incomplete training: expected {expected} epochs, got {summary["last_epoch"]}')
for suffix in ('best_ep', 'last_ep'):
    checkpoint = root / f'full__linearized_ntk_{suffix}.pt'
    if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
        raise RuntimeError(f'Missing checkpoint: {checkpoint}')
print(f'COMPLETED AND VERIFIED: {task}, {expected}/{expected} epochs; metrics={summary["metrics"]}', flush=True)
VERIFY_PY
