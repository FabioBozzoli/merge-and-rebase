"""Run one REFRACT-joint array element, building a target NLI head first."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
VISION_TASKS = ['Cars', 'DTD', 'EuroSAT', 'GTSRB', 'MNIST', 'RESISC45', 'SUN397', 'SVHN']
TEXT_TASKS = ['snli', 'mnli', 'sick', 'qnli', 'rte', 'scitail']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('pair', choices=['vitb16_laion2b', 'vitl14_datacomp', 't5_large', 'roberta_base'])
    p.add_argument('index', type=int)
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--strategy', choices=['concat_ridge', 'joint_block_ridge'], default='concat_ridge')
    p.add_argument('--config-output', type=Path)
    p.add_argument('--output-dir', type=Path)
    args = p.parse_args()
    vision = args.pair.startswith('vit')
    if not 0 <= args.index < (120 if vision else 54):
        p.error('array index out of range')
    if vision:
        task = VISION_TASKS[args.index // 15]
        shots = [1, 2, 5, 10, 20][(args.index // 3) % 5]
        seed = [33, 54, 89][args.index % 3]
    else:
        task = TEXT_TASKS[args.index // 9]
        shots = [200, 300, 500][(args.index // 3) % 3]
        seed = [33, 54, 89][args.index % 3]
    suite = 'vision8' if vision else 'nli6'
    cfg = json.loads((ROOT / f'configs/refract_joint/{suite}_{args.pair}.json').read_text())
    cfg.update(tasks=task, seed=seed)
    cfg['method_params']['stage_2_strategy'] = args.strategy
    cfg['method_params'].update(few_shot=shots, seed=seed)
    if vision:
        cfg['steer_source_cache_tag'] = f"{cfg['source_clip_model']}_{cfg['source_clip_pretrained']}"
        cfg['steer_target_cache_tag'] = f"{cfg['target_clip_model']}_{cfg['target_clip_pretrained']}"
        if args.pair == 'vitl14_datacomp' and task == 'SVHN':
            cfg['method_params']['feature_cache_dir'] = '/work/intesasanpaolo_phd/merge-and-rebase/features/steer_svhn96_source_only'
            cfg['svhn_source_custom_preprocess'] = True
            cfg['svhn_target_custom_preprocess'] = False

    name = f'{args.pair}_{task}_K{shots}_seed{seed}'
    output = args.output_dir or ROOT / 'results/refract_joint' / name
    output = output.resolve()
    head = output / f'{name}_target_head.pt'
    commands = []
    run_env = dict(os.environ)
    run_env["PYTHONPATH"] = f"{ROOT / 'src'}:{ROOT}:" + run_env.get("PYTHONPATH", "")
    if vision and args.pair == "vitl14_datacomp" and task == "SVHN":
        run_env.update(MR_SVHN_TARGET_SIZE="96", MR_SVHN_AUGMENTATION="none")
    if not vision:
        checkpoint = Path(cfg['tuned_ckpts'][task]) / 'model.safetensors'
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        cfg['target_task_heads'] = str(head)
        if not head.is_file():
            commands.append([sys.executable, '-m', 'scripts.build_nearest_mean_head',
                '--model-name-or-path', cfg['target_model_name_or_path'],
                '--model-arch', cfg['target_model_arch'], '--model-kind', cfg['target_model_kind'],
                '--task', task, '--num-labels', '3', '--few-shot', str(shots), '--seed', str(seed),
                '--max-candidates', '4000', '--batch-size', '8', '--device', 'cuda', '--dtype', 'fp32',
                '--output', str(head)])
    runtime_cfg = (args.config_output or output / 'config.json').resolve()
    commands.append([sys.executable, '-m', f'merge_and_rebase.eval.{"vision" if vision else "text"}_rebase',
                     '--config', str(runtime_cfg), '--run-name', name, '--local-log-dir', str(output)])
    if args.dry_run:
        print(json.dumps({'config': cfg, 'commands': commands}, indent=2))
        return
    output.mkdir(parents=True, exist_ok=True)
    runtime_cfg.parent.mkdir(parents=True, exist_ok=True)
    runtime_cfg.write_text(json.dumps(cfg, indent=2) + '\n')
    for command in commands:
        subprocess.run(command, cwd=output, check=True, env=run_env)


if __name__ == '__main__':
    main()
