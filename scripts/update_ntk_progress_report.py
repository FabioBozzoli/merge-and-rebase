"""Atomic, self-contained incremental HTML report; optionally rescheduled by Slurm."""
from __future__ import annotations
import argparse
import base64
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import torch
from analyze_ntk_residuals import TASKS, checkpoint_for
from merge_and_rebase.eval.ntk_validation import top1_matches
from merge_and_rebase.eval.ntk_residuals import nested_indices
from report_ntk_residuals import statistics
from ntk_profile_similarity import make_comparisons, insert_section

DEFAULT_ROOT = '/work/horizon_nextarc/bcalderara/ntk_residual_analysis_vision8/rerun_20261203'


def atomic_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f'.{os.getpid()}.tmp')
    tmp.write_text(text)
    tmp.replace(path)


def fingerprint(pair, paths):
    h = hashlib.sha256((pair / 'manifest.json').read_bytes())
    for p in paths:
        info = p.stat()
        h.update(f'{p.relative_to(pair)}:{info.st_size}:{info.st_mtime_ns}'.encode())
    return h.hexdigest()


def collect_pair(pair, cache_root):
    """Use deterministic subsets of the *full* test labels even during partial coverage."""
    manifest_path = pair / 'manifest.json'
    if not manifest_path.exists():
        return {'state': 'not_started', 'n': 0, 'expected': None, 'views': {}}
    manifest = json.loads(manifest_path.read_text())
    paths = sorted(pair.glob('shard_*/chunk_*.pt'))
    signature = fingerprint(pair, paths + sorted(pair.glob('shard_*/complete.json')))
    cache = cache_root / f'{pair.parent.name}_{pair.name}.json'
    if cache.exists():
        saved = json.loads(cache.read_text())
        if saved.get('signature') == signature:
            return saved
    result = dict(state='not_started', signature=signature, n=0, expected=manifest['test_size'],
                  groups=manifest['groups'], views={}, source=str(manifest_path),
                  test_fingerprint=manifest['test_fingerprint'], complete_shards=0)
    result['complete_shards'] = len(list(pair.glob('shard_*/complete.json')))
    if not paths:
        return result
    identity = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    chunks = [torch.load(p, map_location='cpu', weights_only=True) for p in paths]
    if any(c['identity'] != identity for c in chunks):
        raise ValueError('Chunk identity does not match manifest')
    ids = torch.cat([c['indices'] for c in chunks])
    if len(ids.unique()) != len(ids) or ids.min() < 0 or ids.max() >= manifest['test_size']:
        raise ValueError('Duplicate or invalid test indices')
    order = ids.argsort()
    ids = ids[order]
    metrics = {k: torch.cat([c['metrics'][k] for c in chunks])[order] for k in chunks[0]['metrics']}
    labels = torch.tensor(manifest['labels'])
    if not torch.equal(metrics['labels'], labels[ids]):
        raise ValueError('Saved labels differ from test identity')
    for key, value in metrics.items():
        if value.shape[0] != len(ids) or not torch.isfinite(value).all():
            raise ValueError(f'Invalid metric: {key}')
    n = len(ids)
    result.update(n=n, state='complete' if n == len(labels) else 'partial')
    positions = {int(index): i for i, index in enumerate(ids.tolist())}
    fixed = nested_indices(labels)
    views = {'full': list(range(len(labels))), **fixed}
    for name, target in views.items():
        present = [positions[i] for i in target if i in positions]
        if not present:
            continue
        index = torch.tensor(present)
        stats = {}
        for key, values in metrics.items():
            if key in ('labels', 'base_prediction', 'ntk_prediction') or key.endswith('pair_cosine'):
                continue
            stats[key] = statistics(values[index])
        selected_labels = metrics['labels'][index]
        counts = torch.bincount(selected_labels, minlength=len(manifest['classnames']))
        view = dict(n=len(index), expected=len(target), complete=len(index) == len(target),
                    class_counts=counts.tolist(), classes_seen=int((counts > 0).sum()),
                    classes_expected=len(manifest['classnames']), metrics=stats,
                    test_indices=[int(ids[i]) for i in present], accuracy={})
        for model in ('base', 'ntk'):
            view['accuracy'][model] = metrics[f'{model}_prediction'][index].eq(selected_labels).double().mean().item()
        result['views'][name] = view
    if result['state'] == 'complete':
        errors = []
        result['accuracy_checks'] = {}
        for model in ('base', 'ntk'):
            expected = manifest['expected_zero_shot' if model == 'base' else 'expected_metrics']['test_top1']
            measured = result['views']['full']['accuracy'][model]
            difference = abs(round(measured*n)-round(expected*n))
            result['accuracy_checks'][model] = dict(measured=measured, expected=expected,
                prediction_difference=difference, accepted=top1_matches(measured,expected,n))
            if not top1_matches(measured, expected, n):
                errors.append(f'{model}: accuracy riprodotta {measured:.8f}, checkpoint {expected:.8f}; differenza {difference} predizioni')
        if errors:
            result['state'] = 'validation_failed'
            result['error'] = '; '.join(errors)
            # Keep raw norms visible for inspection, but never mark them validated.
            result['validation_scope'] = 'Accuracy mismatch; descriptive norms remain provisional'
    atomic_text(cache, json.dumps(result))
    return result


def training_results():
    rows = []
    for arch in ('vitb16', 'vitl14'):
        for task in TASKS:
            path = checkpoint_for(arch, task).parent / 'full__linearized_ntk.json'
            if not path.exists():
                continue
            d = json.loads(path.read_text())
            rows.append(dict(arch=arch, task=task, zero_shot=d['zero_shot_metrics']['test_top1'],
                validation=d['metrics']['val_top1'], test=d['metrics']['test_top1'], best_epoch=d['best_epoch'],
                completed_epochs=d['last_epoch'], epochs=d['hparams']['epochs'], seconds=d['seconds'], source=str(path)))
    return rows


def queue_state(job):
    """Unknown state keeps updates alive; terminal jobs get one final snapshot."""
    if not job:
        return dict(active=False, state='not_monitored', detail='No Slurm job supplied')
    try:
        response = subprocess.run(['squeue', '-h', '-j', str(job), '-o', '%i|%T|%R'],
                                  capture_output=True, text=True, timeout=30)
        if response.returncode == 0 and response.stdout.strip():
            return dict(active=True, state='active', detail=response.stdout.strip())
        accounting = subprocess.run(['sacct', '-n', '-X', '-j', str(job), '-o', 'JobIDRaw,State,ExitCode', '-P'],
                                    capture_output=True, text=True, timeout=30)
        if accounting.returncode == 0 and accounting.stdout.strip():
            text = accounting.stdout.strip()
            active = any(word in text for word in ('PENDING', 'RUNNING', 'CONFIGURING', 'COMPLETING', 'SUSPENDED', 'REQUEUED'))
            return dict(active=active, state='active' if active else 'finished', detail=text)
        return dict(active=True, state='unknown', detail=(response.stderr+accounting.stderr)[-2000:])
    except (OSError, subprocess.TimeoutExpired) as exc:
        return dict(active=True, state='unknown', detail=str(exc))


def make_charts(result, root, key):
    """Scientific plots are made with matplotlib; PNGs are also embedded in the HTML."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    signature = result.get('signature')
    directory = root / 'progress_assets'
    directory.mkdir(exist_ok=True)
    for name, view in result.get('views', {}).items():
        path = directory / f'{key.replace("/", "_")}_{name}.png'
        stamp = path.with_suffix('.signature')
        if not path.exists() or not stamp.exists() or stamp.read_text() != signature:
            fig, axes = plt.subplots(2, 2, figsize=(11, 6), squeeze=False)
            specs = [('contribution.feature.rms', 'Contributi alle feature · RMS'),
                     ('contribution.logits.rms', 'Contributi ai logits · RMS'),
                     ('activation.mean.relative', 'Attivazioni medie · norma relativa'),
                     ('activation.lens_logits.rms', 'Logit lens intermedia · RMS')]
            for ax, (metric, title) in zip(axes.flat, specs):
                stats = view['metrics'].get(metric)
                if not stats:
                    ax.text(.5, .5, 'Nessun dato', ha='center', transform=ax.transAxes)
                    continue
                values = stats['mean']
                x = range(len(values))
                ax.plot(x, values, color='#245c71', linewidth=1.8)
                ax.fill_between(x, stats['p10'], stats['p90'], color='#245c71', alpha=.14)
                ax.set_title(title, fontsize=10)
                ax.set_xlabel('Gruppo STEER' if metric.startswith('contribution') else 'Blocco transformer (indice da 0)', fontsize=8)
                ax.tick_params(labelsize=8)
                ax.grid(alpha=.15)
            state = 'DA VERIFICARE' if result.get('state') == 'validation_failed' else 'completo' if view['complete'] else 'PARZIALE'
            fig.suptitle(f'{key} · {name} · {state}: {view["n"]}/{view["expected"]} immagini; media e P10–P90', fontsize=11)
            fig.tight_layout()
            memory = io.BytesIO()
            fig.savefig(memory, format='png', dpi=130)
            temp = path.with_suffix(f'.{os.getpid()}.tmp')
            temp.write_bytes(memory.getvalue())
            temp.replace(path)
            if view['complete']:
                fig.savefig(path.with_suffix('.pdf'))
            plt.close(fig)
            atomic_text(stamp, signature)
        view['chart'] = 'data:image/png;base64,' + base64.b64encode(path.read_bytes()).decode()


def snapshot(root, job=None):
    root.mkdir(parents=True, exist_ok=True)
    data = dict(updated=datetime.now(timezone.utc).isoformat(), job=job, queue=queue_state(job),
                pairs={}, training=training_results(),
                reference_available=(ROOT / 'results/index (1).html').is_file(),
                reference_source=str(ROOT / 'results/index (1).html'))
    supervision_path = root / 'supervision/state.json'
    if supervision_path.exists():
        supervision = json.loads(supervision_path.read_text())
        data['supervision'] = {key: supervision.get(key) for key in (
            'updated','complete_shards','active_indices','excluded_nodes','blocked',
            'paused_reason','controller_error','outcome')}
    cache = root / 'progress_cache'
    for arch in ('vitb16', 'vitl14'):
        for task in TASKS:
            key = f'{arch}/{task}'
            try:
                result = collect_pair(root / 'measurements' / arch / task, cache)
                if result.get('views'):
                    make_charts(result, root, key)
                data['pairs'][key] = result
            except Exception as exc:
                data['pairs'][key] = dict(state='validation_failed', n=0, expected=None,
                                           views={}, error=f'{type(exc).__name__}: {exc}')
    # Model comparisons must refer to the same test examples.
    for task in TASKS:
        a, b = [data['pairs'][f'{arch}/{task}'] for arch in ('vitb16', 'vitl14')]
        if a.get('test_fingerprint') and b.get('test_fingerprint') and a['test_fingerprint'] != b['test_fingerprint']:
            a['state'] = b['state'] = 'validation_failed'
            a['error'] = b['error'] = 'Test identity differs between architectures'
            a['views'] = {}; b['views'] = {}
    data['profile_comparison'] = make_comparisons(data['pairs'],root)
    rows = []
    for key, pair in data['pairs'].items():
        for subset, view in pair.get('views', {}).items():
            for metric, stats in view['metrics'].items():
                means = stats['mean'] if isinstance(stats['mean'], list) else [stats['mean']]
                for coordinate, mean in enumerate(means):
                    row = dict(pair=key, subset=subset, state='validation_failed' if pair['state']=='validation_failed' else 'complete' if view['complete'] else 'partial',
                               n=view['n'], expected=view['expected'], metric=metric, coordinate=coordinate, mean=mean)
                    for stat in ('std','median','p10','p90','rms'):
                        value = stats[stat]
                        row[stat] = value[coordinate] if isinstance(value, list) else value
                    rows.append(row)
    stream = io.StringIO()
    fields = ['pair','subset','state','n','expected','metric','coordinate','mean','std','median','p10','p90','rms']
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader(); writer.writerows(rows)
    atomic_text(root / 'progress_statistics.csv', stream.getvalue())
    # Keep JSON small: images live in HTML and progress_assets, not in this export.
    plain = json.loads(json.dumps(data))
    plain.get('profile_comparison',{}).pop('charts',None)
    for pair in plain['pairs'].values():
        for view in pair.get('views', {}).values():
            view.pop('chart', None)
    atomic_text(root / 'progress_snapshot.json', json.dumps(plain, indent=2))
    template = (ROOT / 'scripts/templates/ntk_progress.html').read_text()
    encoded = json.dumps(data).replace('<', '\\u003c').replace('>', '\\u003e').replace('&', '\\u0026')
    from render_ntk_static import overview, standalone, insert_metric_guide
    page = template.replace('/*REPORT_DATA*/{}', encoded)
    page = page.replace('<!--STATIC_OVERVIEW-->', overview(data).replace('href="#static-details"', 'href="results_readable.html#static-details"'))
    atomic_text(root / 'results_readable.html', standalone(data))
    atomic_text(root / 'index.html', insert_section(insert_metric_guide(page),data['profile_comparison']))
    return plain


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--output', default=DEFAULT_ROOT)
    p.add_argument('--analysis-job')
    p.add_argument('--reschedule', action='store_true')
    p.add_argument('--interval-minutes', type=int, default=10)
    args = p.parse_args()
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    # Prevent a final update and a periodic update from writing concurrently.
    with (root / '.progress_report.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        monitor_path = root / 'progress_monitor.json'
        previous = json.loads(monitor_path.read_text()) if monitor_path.exists() else {}
        supervision_path = root / 'supervision/state.json'
        if supervision_path.exists():
            supervision = json.loads(supervision_path.read_text())
            active = set(supervision.get('active_indices', []))
            jobs = sorted({b['job'] for b in supervision.get('batches', [])
                           if any(i in active and i not in b['handled'] for i in b['indices'])})
            if jobs:
                args.analysis_job = ','.join(jobs)
        error = None
        try:
            data = snapshot(root, args.analysis_job)
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
            data = {'queue': queue_state(args.analysis_job)}
            print(error, file=sys.stderr, flush=True)
        state = dict(updated=datetime.now(timezone.utc).isoformat(), analysis_job=args.analysis_job,
                     error=error, queue=data['queue'], next_job=None)
        stop = (root / 'STOP_AUTOUPDATE').exists()
        if not args.reschedule:
            state['next_job'] = previous.get('next_job')
        if args.reschedule and data['queue']['active'] and not stop:
            pending = previous.get('next_job')
            if pending and str(pending) != os.environ.get('SLURM_JOB_ID') and queue_state(pending)['active']:
                state['next_job'] = pending
            else:
                environment = dict(os.environ, OUTPUT_ROOT=str(root), ANALYSIS_JOB=str(args.analysis_job),
                                   INTERVAL_MINUTES=str(args.interval_minutes))
                output = subprocess.check_output(['sbatch','--parsable',f'--begin=now+{args.interval_minutes}minutes',
                    '--export=ALL','scripts/refresh_ntk_progress_report.sbatch'], cwd=ROOT, text=True, env=environment).strip()
                state['next_job'] = output.split(';')[0]
        state['stopped'] = stop or not data['queue']['active']
        atomic_text(monitor_path, json.dumps(state, indent=2))
        print(json.dumps(state), flush=True)
        if error:
            raise RuntimeError(error)

if __name__ == '__main__':
    main()
