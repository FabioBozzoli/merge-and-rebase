"""Aggregate persisted per-example diagnostics; missing shards are never reported as full test."""
from __future__ import annotations
import argparse
import csv
import html
import hashlib
import json
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from merge_and_rebase.eval.ntk_validation import top1_matches
from merge_and_rebase.eval.ntk_residuals import nested_indices


def statistics(x):
    x = x.double()
    quantiles = x.quantile(x.new_tensor([.1, .5, .9]), dim=0)
    return dict(n=len(x), mean=x.mean(0).tolist(), std=x.std(0, unbiased=False).tolist(),
                median=quantiles[1].tolist(), p10=quantiles[0].tolist(),
                p90=quantiles[2].tolist(), rms=x.square().mean(0).sqrt().tolist())


def aggregate(pair):
    manifest = json.loads((pair / 'manifest.json').read_text())
    paths = sorted(pair.glob('shard_*/chunk_*.pt'))
    if not paths:
        return None, 'no shards'
    chunks = [torch.load(p, map_location='cpu', weights_only=True) for p in paths]
    ids = torch.cat([c['indices'] for c in chunks])
    if len(ids) != manifest['test_size'] or not torch.equal(ids.sort().values, torch.arange(manifest['test_size'])):
        return None, f'{len(ids)}/{manifest["test_size"]} examples'
    expected_identity = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    if any(c['identity'] != expected_identity for c in chunks):
        raise RuntimeError('Mixed identities')
    order = ids.argsort()
    metrics = {k: torch.cat([c['metrics'][k] for c in chunks])[order] for k in chunks[0]['metrics']}
    labels = metrics['labels']
    if labels.tolist() != manifest['labels']:
        raise RuntimeError('Saved labels differ from manifest')
    subsets = {'full': list(range(len(ids))), **nested_indices(labels)}
    result = dict(manifest=manifest, subsets={}, accuracy={})
    for model in ('base', 'ntk'):
        accuracy = metrics[f'{model}_prediction'].eq(labels).double().mean().item()
        expected = manifest['expected_zero_shot' if model == 'base' else 'expected_metrics']['test_top1']
        if not top1_matches(accuracy, expected, len(labels)):
            raise RuntimeError(f'{pair}: {model} accuracy {accuracy} != checkpoint {expected}; check split/preprocessing')
        result['accuracy'][model] = accuracy
    for name, indices in subsets.items():
        index = torch.tensor(indices)
        counts = torch.bincount(labels[index], minlength=len(manifest['classnames']))
        entry = dict(indices=indices, class_counts=counts.tolist(), metrics={})
        for key, value in metrics.items():
            if key in ('labels', 'base_prediction', 'ntk_prediction'):
                continue
            selected = value[index].double()
            stats = statistics(selected)
            class_means = [selected[labels[index] == c].mean(0) for c in labels.unique() if (labels[index] == c).any()]
            stats['macro_mean'] = torch.stack(class_means).mean(0).tolist()
            stats['per_class_mean'] = {str(int(c)): selected[labels[index] == c].mean(0).tolist()
                                       for c in labels.unique() if (labels[index] == c).any()}
            entry['metrics'][key] = stats
        result['subsets'][name] = entry
    return result, 'complete'


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--output', default='/work/horizon_nextarc/bcalderara/ntk_residual_analysis_vision8')
    args = p.parse_args()
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    results, status, rows = {}, {}, []
    tasks = ['Cars', 'EuroSAT', 'DTD', 'MNIST', 'RESISC45', 'GTSRB', 'SUN397', 'SVHN']
    for arch in ('vitb16', 'vitl14'):
        for task in tasks:
            pair = root / 'measurements' / arch / task
            key = f'{arch}/{task}'
            if not (pair / 'manifest.json').exists():
                status[key] = 'not started'
                continue
            result, status[key] = aggregate(pair)
            if result is None:
                continue
            results[key] = result
            (pair / 'summary.json').write_text(json.dumps(result, indent=2))
            for subset, data in result['subsets'].items():
                for metric, stats in data['metrics'].items():
                    if metric.endswith('pair_cosine'):
                        continue
                    values = stats['mean'] if isinstance(stats['mean'], list) else [stats['mean']]
                    for block, mean in enumerate(values):
                        row = dict(arch=arch, task=task, subset=subset, metric=metric, block=block, mean=mean, n=stats['n'])
                        for stat in ('std', 'median', 'p10', 'p90', 'rms', 'macro_mean'):
                            row[stat] = stats[stat][block] if isinstance(stats[stat], list) else stats[stat]
                        rows.append(row)
    # Matching test identities and nested subsets are required before cross-model comparisons.
    for task in tasks:
        a, b = results.get(f'vitb16/{task}'), results.get(f'vitl14/{task}')
        if a and b:
            if a['manifest']['test_fingerprint'] != b['manifest']['test_fingerprint']:
                raise RuntimeError(f'{task}: test identity mismatch')
            for subset in a['subsets']:
                if a['subsets'][subset]['indices'] != b['subsets'][subset]['indices']:
                    raise RuntimeError(f'{task}: subset mismatch')
    if rows:
        with (root / 'statistics.csv').open('w') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    images = []
    for subset in ('full', '1', '2', '5', '10', '20'):
        for metric in ('contribution.feature.l2', 'contribution.feature.relative', 'contribution.feature.rms',
                       'contribution.logits.l2', 'contribution.logits.rms', 'activation.mean.l2',
                       'activation.mean.relative', 'activation.tokens.rms', 'activation.lens_logits.l2'):
            fig, axes = plt.subplots(2, 4, figsize=(16, 7), squeeze=False)
            found = False
            for ax, task in zip(axes.flat, tasks):
                for arch in ('vitb16', 'vitl14'):
                    result = results.get(f'{arch}/{task}')
                    if result:
                        stats = result['subsets'][subset]['metrics'][metric]
                        values = stats['mean']
                        x = torch.linspace(0, 1, len(values)).tolist()
                        ax.plot(x, values, label=arch)
                        ax.fill_between(x, stats['p10'], stats['p90'], alpha=.12)
                        found = True
                ax.set_title(task)
                ax.set_xlabel('Relative depth (output group at 1)')
                if ax.lines:
                    ax.legend()
            if found:
                fig.suptitle(f'{metric}; subset={subset}; mean, shaded P10–P90')
                fig.tight_layout()
                name = f'{subset}_{metric}'
                for ext in ('png', 'pdf'):
                    fig.savefig(root / f'{name}.{ext}')
                images.append(f'{name}.png')
            plt.close(fig)
        for arch in ('vitb16', 'vitl14'):
            available = [t for t in tasks if f'{arch}/{t}' in results]
            if not available:
                continue
            for metric in ('contribution.feature.rms', 'contribution.logits.rms'):
                matrix = [results[f'{arch}/{t}']['subsets'][subset]['metrics'][metric]['mean'] for t in available]
                fig, ax = plt.subplots(figsize=(12, 5))
                plot = ax.imshow(matrix, aspect='auto')
                ax.set_yticks(range(len(available)), available)
                ax.set_xlabel('STEER parameter group')
                ax.set_title(f'{arch} {metric}; subset={subset}')
                fig.colorbar(plot, ax=ax)
                name = f'heatmap_{arch}_{subset}_{metric}'
                fig.tight_layout()
                for ext in ('png', 'pdf'):
                    fig.savefig(root / f'{name}.{ext}')
                images.append(f'{name}.png')
                plt.close(fig)
    (root / 'status.json').write_text(json.dumps(status, indent=2))
    text = '<!doctype html><meta charset="utf-8"><title>NTK residual analysis</title><h1>NTK residual analysis</h1>'
    text += '<p>Per-example norms on each checkpoint’s own test dataset. Large norms measure change, not knowledge. '
    text += 'STEER additive contributions precede post-normalization; effective logits and lens diagnostics are separate. '
    text += 'K-shot subsets evaluate the same full-data checkpoints. Missing pairs remain excluded.</p>'
    text += '<table><tr><th>Model/dataset</th><th>Status</th></tr>'
    text += ''.join(f'<tr><td>{html.escape(k)}</td><td>{html.escape(v)}</td></tr>' for k, v in status.items()) + '</table>'
    text += '<p><a href="statistics.csv">Statistics CSV</a> | <a href="status.json">Status JSON</a></p>'
    text += ''.join(f'<figure><img style="max-width:100%" src="{name}"><figcaption>{name}</figcaption></figure>' for name in images)
    (root / 'report.html').write_text(text)
    print(json.dumps(status, indent=2))

if __name__ == '__main__':
    main()
