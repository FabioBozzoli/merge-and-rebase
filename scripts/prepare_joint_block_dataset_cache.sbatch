#!/bin/bash
#SBATCH --job-name=joint_blocks_prepare_cache
#SBATCH --chdir=/homes/bcalderara/merge-and-rebase
#SBATCH --output=/work/intesasanpaolo_phd/merge-and-rebase/results/refract_joint_block_ridge_20261116/prepare_horizon_%j.out
#SBATCH --error=/work/intesasanpaolo_phd/merge-and-rebase/results/refract_joint_block_ridge_20261116/prepare_horizon_%j.err
#SBATCH --time=08:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --account=bcalde_phd
#SBATCH --partition=all_usr_prod
set -euo pipefail
export HF_HOME=/work/horizon_nextarc/bcalderara/hf_cache
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HF_XET_CACHE="$HF_HOME/xet"
export HF_MODULES_CACHE="$HF_HOME/modules"
export PYTHONPATH=/homes/bcalderara/merge-and-rebase/src:/homes/bcalderara/merge-and-rebase
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export MR_SERIALIZE_HF_DATASET_PREPARE=1
export OMP_NUM_THREADS=4
cd /work/horizon_nextarc/bcalderara
/homes/bcalderara/merge-and-rebase/.venv/bin/python - <<'PY'
from merge_and_rebase.data.vision_loaders import load_hf_splits
from merge_and_rebase.data.text_loaders import build_nli_task_data
for path in ('tanganke/gtsrb','tanganke/sun397','tanganke/resisc45',
             'tanganke/stanford_cars','tanganke/dtd','tanganke/eurosat','ylecun/mnist','ufldl-stanford/svhn'):
    config='cropped_digits' if 'svhn' in path else None
    print('Preparing',path,flush=True)
    ds=load_hf_splits(path,config=config,requested_splits=('train','test'))
    for split,data in ds.items():
        for idx in {0,len(data)//2,len(data)-1}:
            for value in data[idx].values():
                if hasattr(value,'load'):value.load()
        print('Validated',path,split,len(data),flush=True)
for task in ('snli','mnli','sick','qnli','rte','scitail'):
    for split in ('train','test'):
        data=build_nli_task_data(task=task,split=split)
        print('Validated',task,split,len(data.examples),flush=True)
print('All 14 datasets validated',flush=True)
PY
