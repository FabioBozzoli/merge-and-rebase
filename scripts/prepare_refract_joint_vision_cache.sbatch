#!/bin/bash
#SBATCH --job-name=refract_prepare_hf
#SBATCH --chdir=/homes/bcalderara/merge-and-rebase
#SBATCH --output=/work/intesasanpaolo_phd/merge-and-rebase/results/refract_joint_attention_segments_20261116/prepare_hf_%j.out
#SBATCH --error=/work/intesasanpaolo_phd/merge-and-rebase/results/refract_joint_attention_segments_20261116/prepare_hf_%j.err
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --account=bcalde_phd
#SBATCH --partition=all_usr_prod

set -euo pipefail
PROJECT_ROOT=/homes/bcalderara/merge-and-rebase
PYTHON="${PYTHON:-${PROJECT_ROOT}/.venv/bin/python}"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export HF_HOME="${HF_HOME:-/work/horizon_nextarc/bcalderara/hf_cache}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
mkdir -p "$HF_DATASETS_CACHE"
# Only one preparation process may populate these dataset caches at a time.
exec 9>"${HF_DATASETS_CACHE}/refract_vision_prepare.lock"
flock -x 9
"$PYTHON" - <<'PY'
from datasets import load_dataset
for name in ('tanganke/gtsrb', 'tanganke/sun397', 'tanganke/resisc45'):
    print(f'Preparing {name}', flush=True)
    ds = load_dataset(name)
    for split, rows in ds.items():
        # Force image decoding as well as Arrow/Parquet reading.
        if len(rows):
            for index in {0, len(rows) // 2, len(rows) - 1}:
                example = rows[index]
                for value in example.values():
                    if hasattr(value, 'load'):
                        value.load()
        print(f'Validated {name}/{split}: {len(rows)} rows', flush=True)
print('All three dataset caches prepared successfully.', flush=True)
PY
