"""Restartable full-test diagnostics. No cross-dataset evaluation or checkpoint mutation."""
from __future__ import annotations
import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
TASKS = ['Cars', 'EuroSAT', 'DTD', 'MNIST', 'RESISC45', 'GTSRB', 'SUN397', 'SVHN']
DEFAULT_OUTPUT = '/work/horizon_nextarc/bcalderara/ntk_residual_analysis_vision8'


def checkpoint_for(arch, task):
    if arch == 'vitb16':
        root = Path('/work/intesasanpaolo_phd/merge-and-rebase/checkpoints/ViT-B-16/datacomp_xl_s13b_b90k')
    else:
        root = Path('/work/horizon_nextarc/bcalderara/ntk_vitl14_datacomp_vision8')
        if task in ('Cars', 'SVHN'):
            root = root / 'retry_20261130'
        root = root / 'ViT-L-14/datacomp_xl_s13b_b90k'
    return root / task / 'full__linearized_ntk_best_ep.pt'


def atomic_json(path, value):
    tmp = path.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True))
    tmp.replace(path)


def run(args):
    import torch
    from torch.utils.data import DataLoader, Subset
    from merge_and_rebase.data.templates import get_templates
    from merge_and_rebase.data.vision_loaders import build_vision_loaders, load_hf_splits
    from merge_and_rebase.eval.datasets.vision8_14_20 import SUITES
    from merge_and_rebase.eval.kd_rebase import _load_finetuned_source_vision
    from merge_and_rebase.eval.ntk_residuals import ResidualAnalyzer, check_close
    from merge_and_rebase.models.openclip_classifier import OpenClipBuildConfig, OpenClipClassifier
    from merge_and_rebase.models.forward_modes import get_forward_mode
    from merge_and_rebase.rebase.methods.steer import _collect_linear_split

    torch.set_num_threads(8)
    torch.manual_seed(42)
    if not 0 <= args.shard < args.shards:
        raise ValueError('Invalid shard')
    ckpt = checkpoint_for(args.arch, args.task)
    summary_path = ckpt.parent / 'full__linearized_ntk.json'
    if not summary_path.is_file():
        raise RuntimeError(f'Training not verified complete; missing {summary_path}')
    summary = json.loads(summary_path.read_text())
    if summary['last_epoch'] != summary['hparams']['epochs']:
        raise RuntimeError('Incomplete training')
    raw = torch.load(ckpt, map_location='cpu', weights_only=False)
    if raw['forward_mode'] != 'linearized_ntk' or raw['task'] != args.task:
        raise ValueError('Checkpoint mode/task mismatch')
    if raw.get('tuned_text_features') is not None:
        raise ValueError('This diagnostic requires a fixed zero-shot head')
    cfg = OpenClipBuildConfig(model_name='ViT-B-16' if args.arch == 'vitb16' else 'ViT-L-14',
                              pretrained='datacomp_xl_s13b_b90k', device=args.device, dtype='fp32')
    base = OpenClipClassifier.build(cfg).eval()
    path, hf_config, split_map = SUITES['vision8'].resolver(args.task)
    hf = load_hf_splits(path, config=hf_config, requested_splits=tuple(dict.fromkeys(split_map.values())))
    # The full-data configs use seed=42, no data.val_split_seed override, standard SVHN.
    loaders = build_vision_loaders(hf_ds=hf, hf_path=path, preprocess=base.preprocess,
                                  ft_epochs=1, split_map=split_map, batch_size=4,
                                  num_workers=0, val_fraction=0.1, seed=42,
                                  svhn_custom_preprocess=False)
    classnames = list(loaders.classnames)
    if classnames != raw['classnames']:
        raise ValueError('Class order differs from checkpoint')
    base.build_zeroshot_text_features(classnames, replace(cfg, prompt_templates=get_templates(args.task)))
    tuned = _load_finetuned_source_vision(base, str(ckpt), args.task).eval()
    analyzer = ResidualAnalyzer(base.model.visual, dict(tuned.model.visual.named_parameters()),
                                base._zs_text_features, base.logit_scale, raw.get('forward_mode_params'))
    assert analyzer.n_groups == (13 if args.arch == 'vitb16' else 25)
    ds = loaders.test.dataset
    labels = torch.tensor([ds._map_label(y) for y in ds.split[ds.label_key]])
    data_fingerprint = hashlib.sha256((ds.split._fingerprint + str(labels.tolist())).encode()).hexdigest()
    code_hash = hashlib.sha256()
    for name in ['scripts/analyze_ntk_residuals.py', 'src/merge_and_rebase/eval/ntk_residuals.py',
                 'src/merge_and_rebase/rebase/methods/steer.py', 'src/merge_and_rebase/utils/linearization.py']:
        code_hash.update((ROOT / name).read_bytes())
    manifest = dict(arch=args.arch, task=args.task, checkpoint=str(ckpt),
                    checkpoint_size=ckpt.stat().st_size, checkpoint_mtime_ns=ckpt.stat().st_mtime_ns,
                    code_sha256=code_hash.hexdigest(), test_fingerprint=data_fingerprint,
                    test_size=len(ds), labels=labels.tolist(), classnames=classnames,
                    groups=analyzer.group_names, shards=args.shards, chunk_size=args.chunk_size,
                    split_seed=42, subset_seed=42, val_fraction=0.1, svhn_custom_preprocess=False,
                    expected_metrics=summary['metrics'], expected_zero_shot=summary['zero_shot_metrics'],
                    forward_mode_params=raw.get('forward_mode_params'),
                    definitions={'linear_feature': 'STEER JVP of normalized visual output before post normalization',
                                 'effective_feature': 'NTK output with checkpoint post normalization',
                                 'linear_logits': 'fixed pretrained CLIP head times STEER feature residual',
                                 'effective_logits_tangent': 'first derivative of actual readout at pretrained feature',
                                 'lens_logits': 'fixed pretrained ln_post/proj, CLS, normalization, text head, scale',
                                 'activation': 'Taylor-linearized hidden states, not nonlinear tuned forward'})
    identity = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    out = Path(args.output) / ('pilots' if args.pilot else 'measurements') / args.arch / args.task
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / 'manifest.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise RuntimeError('Manifest changed: use a fresh output directory')
    atomic_json(manifest_path, manifest)
    directory = out / ('pilot' if args.pilot else f'shard_{args.shard:02d}')
    directory.mkdir(exist_ok=True)
    indices = list(range(args.shard, len(ds), args.shards))
    if args.pilot:
        indices = indices[:4]
    batch_size = args.batch_size
    start = time.monotonic()
    for offset in range(0, len(indices), args.chunk_size):
        ids = indices[offset:offset + args.chunk_size]
        target = directory / f'chunk_{offset // args.chunk_size:05d}.pt'
        if target.exists():
            saved = torch.load(target, map_location='cpu', weights_only=True)
            if saved['identity'] != identity or saved['indices'].tolist() != ids:
                raise RuntimeError('Shard identity/index mismatch')
            continue
        while True:
            try:
                pieces = []
                for images, y in DataLoader(Subset(ds, ids), batch_size=batch_size, num_workers=0):
                    images = images.to(args.device)
                    result = analyzer.analyze(images)
                    if args.pilot:
                        # Compare against the original extraction, without changing its semantics.
                        data = _collect_linear_split(source_pretrained_visual=base.model.visual,
                            source_finetuned_params=analyzer.tuned, target_visual=base.model.visual,
                            source_loader=[(images, y)], target_loader=[(images, y)], device=torch.device(args.device))
                        check_close(result['_linear_features'].cpu(), data['features_A'] + data['delta_A'], 'STEER pilot')
                        check_close(result['contribution.feature.l2'], data['delta_A_blocks'].norm(dim=-1), 'STEER block pilot')
                        # Bind the official classifier NTK forward and verify effective logits/features.
                        base_sd = {f'visual.{n}': v for n, v in base.model.visual.state_dict().items()}
                        get_forward_mode('linearized_ntk').bind(clf=tuned, base_sd=base_sd,
                            strict_load=True, params=raw.get('forward_mode_params'))
                        with torch.no_grad():
                            official = tuned(images)
                        check_close(result['_effective_logits'], official, 'official NTK logits')
                        for obj in (tuned, tuned.model):
                            for attr in ('_linearized_module',):
                                if hasattr(obj, attr):
                                    delattr(obj, attr)
                    result = {k: v.cpu() for k, v in result.items() if not k.startswith('_')}
                    result['labels'] = y.cpu()
                    pieces.append(result)
                metrics = {k: torch.cat([p[k] for p in pieces]) for k in pieces[0]}
                break
            except torch.cuda.OutOfMemoryError:
                if batch_size == 1:
                    raise
                batch_size //= 2
                pieces = []
                import gc
                gc.collect()
                torch.cuda.empty_cache()
                print(f'OOM: retrying batch_size={batch_size}', flush=True)
        payload = dict(identity=identity, indices=torch.tensor(ids), metrics=metrics)
        tmp = target.with_suffix(f'.{os.getpid()}.tmp')
        torch.save(payload, tmp)
        tmp.replace(target)
        print(f'{args.arch}/{args.task} shard {args.shard}: {offset+len(ids)}/{len(indices)} examples', flush=True)
    atomic_json(directory / 'complete.json', dict(identity=identity, n_examples=len(indices),
        seconds=time.monotonic()-start, batch_size=batch_size,
        peak_allocated_bytes=torch.cuda.max_memory_allocated() if args.device.startswith('cuda') else 0))


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--arch', choices=['vitb16', 'vitl14'], required=True)
    p.add_argument('--task', choices=TASKS, required=True)
    p.add_argument('--output', default=DEFAULT_OUTPUT)
    p.add_argument('--device', default='cuda')
    p.add_argument('--shards', type=int, default=32)
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--chunk-size', type=int, default=16)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--pilot', action='store_true')
    run(p.parse_args())

if __name__ == '__main__':
    main()
