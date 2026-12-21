"""Cache-only linear ReFract, top four source fine-tuning residual groups."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import torch
from merge_and_rebase.rebase.methods import steer

TASKS = ['Cars', 'DTD', 'EuroSAT', 'GTSRB', 'MNIST', 'RESISC45', 'SUN397', 'SVHN']
PAIRS = {'vitb16_laion2b': ('ViT-B-16', 'laion2b_s34b_b88k'),
         'vitl14_datacomp': ('ViT-L-14', 'datacomp_xl_s13b_b90k')}
SHOTS = [1, 2, 5, 10, 20]
SEEDS = [33, 54, 89]
MODES = ['independent', 'smoothed_residual']
CACHE = Path('/work/intesasanpaolo_phd/merge-and-rebase/features')


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def load(path):
    return torch.load(path, weights_only=True, map_location='cpu', mmap=True)


def cache_paths(pair, task, cache_root=CACHE):
    model, pretrained = PAIRS[pair]
    tag = f'ViT-B-16_datacomp_xl_s13b_b90k_to_{model}_{pretrained}'
    # SVHN ViT-B -> ViT-B uses the user-confirmed original pair cache.
    # Keep the source-only preprocessing cache only for the ViT-L transfer.
    custom_source = task == 'SVHN' and pair == 'vitl14_datacomp'
    base = cache_root / ('steer_svhn96_source_only' if custom_source else 'linear_feature') / tag / task / 'linear'
    train = base / ('train_50perclass' if task in ['MNIST', 'SVHN'] else 'train')
    heads = cache_root / 'linear_feature' / tag / task / 'linear/train'
    return train, base / 'test', heads


def load_pair(pair, task, cache_root=CACHE):
    train, test, heads = cache_paths(pair, task, cache_root)
    fields = ['features_A', 'delta_A', 'delta_A_blocks', 'features_B', 'features_B_blocks', 'y_A']
    paths = [train / f'{f}.pt' for f in fields]
    # Test source residuals are deliberately not required or read for selection/fit.
    test_fields = ['features_B', 'features_B_blocks', 'y_A']
    paths += [test / f'{f}.pt' for f in test_fields]
    paths += [heads / f'head_{side}.pt' for side in ['A', 'B']]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f'Missing read-only caches: {missing}')
    a = {f: load(train / f'{f}.pt') for f in fields}
    b = {f: load(test / f'{f}.pt') for f in test_fields}
    w = []
    for side in ['A', 'B']:
        value = load(heads / f'head_{side}.pt')
        w.append((value['weight'] if isinstance(value, dict) else value).double())
    expected = 13 if pair == 'vitb16_laion2b' else 25
    for split in [a, b]:
        n = len(split['y_A'])
        if sorted(split['features_B_blocks']) != list(range(expected)):
            raise ValueError('Unexpected target block layout')
        matrices = [split['features_B'], *split['features_B_blocks'].values()]
        if split is a:
            matrices += [a['features_A'], a['delta_A'], a['delta_A_blocks']]
            if a['delta_A_blocks'].shape != (n, 13, w[0].shape[1]):
                raise ValueError('Expected thirteen source fine-tuning residual groups')
        for value in matrices:
            if value.shape[0] != n:
                raise ValueError('Cache row count mismatch')
            for chunk in value.split(2048):
                if not torch.isfinite(chunk).all():
                    raise ValueError('Nonfinite cache features')
        labels = split['y_A']
        if labels.dtype != torch.long or not torch.equal(torch.unique(labels), torch.arange(w[1].shape[0])):
            raise ValueError('Cache label/head mismatch')
        if split['features_B'].shape[1] != w[1].shape[1]:
            raise ValueError('Target feature/head width mismatch')
    if a['features_A'].shape != a['delta_A'].shape or a['features_A'].shape[1] != w[0].shape[1]:
        raise ValueError('Source feature/head width mismatch')
    if w[0].shape[0] != w[1].shape[0] or not all(torch.isfinite(v).all() for v in w):
        raise ValueError('Incompatible cached heads')
    for chunk in range(0, len(a['delta_A']), 2048):
        if not torch.allclose(a['delta_A_blocks'][chunk:chunk+2048].sum(1),
                              a['delta_A'][chunk:chunk+2048], rtol=1e-3, atol=1e-4):
            raise ValueError('Cached source decomposition does not reconstruct full linear residual')
    identity = [{'path': str(p), 'size': p.stat().st_size, 'mtime_ns': p.stat().st_mtime_ns} for p in paths]
    return a, b, w, identity


def score(test, head, coefficients=None, source_ids=None, site_groups=None, batch_size=512):
    correct = 0
    for start in range(0, len(test['y_A']), batch_size):
        rows = slice(start, start + batch_size)
        features = test['features_B'][rows].double()
        if coefficients is not None:
            needed = {b for s in source_ids for b in site_groups[s]}
            inputs = steer._selected_residual_inputs(
                {b: test['features_B_blocks'][b][rows].double() for b in needed}, source_ids, site_groups)
            features = features + steer._predict_block_ridge(coefficients, inputs)
        logits = torch.nn.functional.normalize(features, dim=-1) @ head.T
        correct += int(logits.argmax(-1).eq(test['y_A'][rows]).sum())
    return {'correct': correct, 'total': len(test['y_A']), 'accuracy': correct / len(test['y_A'])}


def fit_support(train, heads, shots, seed):
    selected = steer._few_shot(train['y_A'], shots, seed)
    # Upcast support rows only. Stage 1 is exactly the original full-delta map.
    f_a, delta, f_b = [train[name][selected].double() for name in ['features_A', 'delta_A', 'features_B']]
    local = torch.arange(len(selected))
    logit_map, kept, rank = steer._stage1_projection(
        f_a=f_a, delta_a=delta, w_a=heads[0], f_b=f_b, w_b=heads[1], selected=local,
        regularization=1., regularization_mode='transported', energy_threshold=.99)
    source = train['delta_A_blocks'][selected].double()
    selection = steer._select_source_blocks(source, 4)
    ids = selection['selected_source_ids']
    groups = steer._residual_site_groups(source.shape[1], len(train['features_B_blocks']))
    selection['target_site_groups'] = groups
    inputs = steer._selected_residual_inputs(
        {b: train['features_B_blocks'][b][selected].double() for s in ids for b in groups[s]}, ids, groups)
    targets = source[:, ids] @ logit_map.T @ torch.linalg.pinv(heads[1]).T
    selection.update(support_indices=selected.tolist(), support_count=len(selected),
                     stage1_rank=rank, stage1_kept_rank=kept)
    return inputs, targets, selection


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--index', type=int, required=True, choices=range(16))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--cache-root', type=Path, default=CACHE)
    p.add_argument('--shots', nargs='+', type=int, default=SHOTS, choices=SHOTS)
    p.add_argument('--seeds', nargs='+', type=int, default=SEEDS, choices=SEEDS)
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--preflight', action='store_true')
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    pair, task = list(PAIRS)[args.index // 8], TASKS[args.index % 8]
    started = time.monotonic()
    train, test, heads, identity = load_pair(pair, task, args.cache_root)
    config = dict(pair=pair, task=task, feature_regime='linear', block_granularity='residual',
                  source_block_top_k=4, ranking_split='support', token_pooling='mean', alpha=1., rho=.9,
                  stage1_lambda=1., ridge_lambda=1., stage1_regularization_mode='transported',
                  stage1_energy_threshold=.99, block_ridge_lambda_scaling='none', cache_files=identity,
                  code_hash=hashlib.sha256(Path(__file__).read_bytes() + Path(steer.__file__).read_bytes()).hexdigest())
    print(json.dumps(config), flush=True)
    if args.preflight:
        print('PREFLIGHT OK', pair, task, flush=True)
        return
    base = args.output / pair / task
    baseline = score(test, heads[1])
    failures = []
    for seed in args.seeds:
        for shots in args.shots:
            run_config = dict(config, shots=shots, seed=seed)
            signature = hashlib.sha256(json.dumps(run_config, sort_keys=True).encode()).hexdigest()
            pending = []
            for mode in MODES:
                dest = base / f'K{shots}_seed{seed}' / mode
                old = json.loads((dest / 'result.json').read_text()) if (dest / 'result.json').is_file() else {}
                if old.get('status') == 'success' and old.get('signature') == signature and (dest / 'coefficients.pt').is_file():
                    print('SKIP', dest, flush=True)
                else:
                    pending.append((mode, dest))
            if not pending:
                continue
            support_started = time.monotonic()
            inputs, targets, selection = fit_support(train, heads, shots, seed)
            print(f'{pair}/{task} K={shots} seed={seed} source residual norms={selection["norms"]} '
                  f'ranking={selection["ranking"]} KEEP={selection["selected_source_ids"]} '
                  f'targets={[selection["target_site_groups"][s] for s in selection["selected_source_ids"]]}', flush=True)
            shared_seconds = time.monotonic() - support_started
            for mode, dest in pending:
                run_started = time.monotonic()
                try:
                    coefs = steer._fit_block_ridge(inputs, targets, selected=torch.arange(len(targets)),
                        regularization=1., mode=mode, rho=.9, regularization_scaling='none')
                    result = score(test, heads[1], coefs, selection['selected_source_ids'], selection['target_site_groups'])
                    dest.mkdir(parents=True, exist_ok=True)
                    state = dict(coefficients=coefs, selection=selection, config=dict(run_config, mode=mode), signature=signature)
                    tmp = dest / f'.coefficients.{os.getpid()}.pt'
                    torch.save(state, tmp)
                    tmp.replace(dest / 'coefficients.pt')
                    atomic_json(dest / 'config.json', dict(run_config, mode=mode))
                    atomic_json(dest / 'result.json', dict(status='success', signature=signature, mode=mode,
                        pair=pair, task=task, shots=shots, seed=seed, selection=selection,
                        baseline=baseline, refract=result, delta_accuracy_pp=100*(result['accuracy']-baseline['accuracy']),
                        support_seconds=shared_seconds, fit_eval_save_seconds=time.monotonic()-run_started))
                    print('RESULT', mode, shots, seed, result, flush=True)
                except Exception as exc:
                    failures.append(str(dest))
                    atomic_json(dest / 'result.json', dict(status='failed', signature=signature, error=repr(exc)))
                    print('FAILED', dest, repr(exc), flush=True)
    atomic_json(base / 'job_status.json', dict(pair=pair, task=task, failed=failures,
        seconds=time.monotonic()-started, max_rss_kb=__import__('resource').getrusage(__import__('resource').RUSAGE_SELF).ru_maxrss))
    if failures:
        raise SystemExit(f'Failed runs: {failures}')


if __name__ == '__main__':
    main()
