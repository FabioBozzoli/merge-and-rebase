import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import torch
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
spec = importlib.util.spec_from_file_location('ntk_progress', ROOT/'scripts/update_ntk_progress_report.py')
progress = importlib.util.module_from_spec(spec)
spec.loader.exec_module(progress)


def make_pair(root):
    pair=root/'measurements/vitb16/Cars'
    pair.mkdir(parents=True)
    manifest=dict(test_size=6, labels=[0,1,0,1,0,1], classnames=['a','b'],
        groups=['stem+resblock.0','ln_post+proj'],test_fingerprint='shared-test',
        expected_zero_shot=dict(test_top1=1.),expected_metrics=dict(test_top1=1.))
    (pair/'manifest.json').write_text(json.dumps(manifest))
    return pair,manifest


def save(pair,manifest,shard,ids):
    directory=pair/f'shard_{shard:02d}'
    directory.mkdir()
    labels=torch.tensor(manifest['labels'])[ids]
    identity=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    torch.save(dict(identity=identity,indices=torch.tensor(ids),metrics={
        'labels':labels,'base_prediction':labels,'ntk_prediction':labels,
        'global.linear_feature.l2':torch.tensor(ids,dtype=torch.float32),
        'contribution.feature.l2':torch.ones(len(ids),2)}),directory/'chunk_00000.pt')


def test_partial_subsets_use_full_test_selection_and_cache_invalidates(tmp_path):
    pair,manifest=make_pair(tmp_path)
    fixed=progress.nested_indices(torch.tensor(manifest['labels']))
    # Choose examples excluded from the fixed one-per-class subset.
    partial=[i for i in range(6) if i not in fixed['1']]
    save(pair,manifest,0,partial)
    result=progress.collect_pair(pair,tmp_path/'cache')
    assert result['state']=='partial'
    assert '1' not in result['views']
    assert result['views']['full']['n']==4
    assert not result['views']['full']['complete']
    save(pair,manifest,1,fixed['1'])
    result=progress.collect_pair(pair,tmp_path/'cache')
    assert result['state']=='complete'
    assert result['views']['1']['test_indices']==fixed['1']
    assert result['views']['20']['class_counts']==[3,3]
    assert result['views']['full']['metrics']['global.linear_feature.l2']['mean']==2.5


def test_duplicate_indices_rejected(tmp_path):
    pair,manifest=make_pair(tmp_path)
    save(pair,manifest,0,[0,1]);save(pair,manifest,1,[1,2])
    with pytest.raises(ValueError,match='Duplicate'):
        progress.collect_pair(pair,tmp_path/'cache')


def test_offline_snapshot_is_self_contained_and_marks_partial(tmp_path,monkeypatch):
    pair,manifest=make_pair(tmp_path)
    save(pair,manifest,0,[0,1])
    monkeypatch.setattr(progress,'training_results',lambda:[])
    monkeypatch.setattr(progress,'queue_state',lambda job:dict(active=False,state='finished',detail='COMPLETED'))
    monkeypatch.setattr(progress,'make_charts',lambda *args:None)
    result=progress.snapshot(tmp_path,'11')
    assert result['pairs']['vitb16/Cars']['state']=='partial'
    html=(tmp_path/'index.html').read_text()
    assert '<!doctype html>' in html
    assert '/*REPORT_DATA*/' not in html
    assert '"state": "partial"' in html
    assert 'cdn.' not in html and '<script src=' not in html
    assert (tmp_path/'progress_statistics.csv').exists()
    assert (tmp_path/'progress_snapshot.json').exists()


def test_finished_job_does_not_reschedule(tmp_path,monkeypatch):
    monkeypatch.setattr(progress,'snapshot',lambda *args:dict(queue=dict(active=False,state='finished')))
    monkeypatch.setattr(sys,'argv',['progress','--output',str(tmp_path),'--analysis-job','11','--reschedule'])
    monkeypatch.setattr(progress.subprocess,'check_output',lambda *args,**kwargs:pytest.fail('Unexpected successor'))
    progress.main()
    assert json.loads((tmp_path/'progress_monitor.json').read_text())['stopped']


def test_active_job_schedules_successor(tmp_path,monkeypatch):
    monkeypatch.setattr(progress,'snapshot',lambda *args:dict(queue=dict(active=True,state='active')))
    calls=[]
    def submit(command,**kwargs):
        calls.append(command);return '22\n'
    monkeypatch.setattr(progress.subprocess,'check_output',submit)
    monkeypatch.setattr(sys,'argv',['progress','--output',str(tmp_path),'--analysis-job','11','--reschedule'])
    progress.main()
    assert '--begin=now+10minutes' in calls[0]
    state=json.loads((tmp_path/'progress_monitor.json').read_text())
    assert state['next_job']=='22' and not state['stopped']


def test_reference_style_heatmap_data_preserves_missing_values_and_block_counts(tmp_path):
    import shutil
    import subprocess
    if not shutil.which('node'):
        pytest.skip('Node unavailable')
    template=(ROOT/'scripts/templates/ntk_progress.html').read_text()
    helpers='function heatmapData'+template.split('function heatmapData',1)[1].split('function svgNode',1)[0]
    script=helpers+'''\n
const report={pairs:{'vitb16/Cars':{expected:100,views:{full:{n:20,expected:100,complete:false,metrics:{'contribution.feature.rms':{mean:[0.1,0.2]},'global.linear_feature.l2':{mean:0.7}}}}}}};
const cards=heatmapData(report,['vitb16','vitl14'],['Cars'],['full'],'contribution.feature.rms','mean');
if(cards[0].groups!==13||cards[1].groups!==25)throw Error('partition counts');
if(cards[0].rows[0].values[0]!==0.1||cards[0].rows[0].complete)throw Error('partial result');
if(cards[0].rows[0].values[2]!==null||cards[1].rows[0].values[0]!==null)throw Error('missing data filled');
if(extent(cards)[0]!==0.1||extent(cards)[1]!==0.2)throw Error('shared range');
if(heatColor(null,0,1)!=='#e5e9ed')throw Error('missing color');
const hidden=heatmapData(report,['vitl14'],['Cars'],['full'],'activation.mean.rms','mean');
if(hidden[0].groups!==24)throw Error('hidden block count');
const global=heatmapData(report,['vitb16'],['Cars'],['full'],'global.linear_feature.l2','mean');
if(global[0].groups!==1||global[0].rows[0].values[0]!==0.7)throw Error('scalar metric');
'''
    path=tmp_path/'check.js';path.write_text(script)
    subprocess.run(['node',str(path)],check=True)


def test_manual_refresh_preserves_scheduled_successor(tmp_path,monkeypatch):
    (tmp_path/'progress_monitor.json').write_text(json.dumps(dict(next_job='22')))
    monkeypatch.setattr(progress,'snapshot',lambda *args:dict(queue=dict(active=True,state='active')))
    monkeypatch.setattr(sys,'argv',['progress','--output',str(tmp_path),'--analysis-job','11'])
    progress.main()
    assert json.loads((tmp_path/'progress_monitor.json').read_text())['next_job']=='22'


def test_accuracy_mismatch_retains_provisional_norms(tmp_path):
    pair,manifest=make_pair(tmp_path)
    manifest['expected_metrics']['test_top1']=.5
    (pair/'manifest.json').write_text(json.dumps(manifest))
    save(pair,manifest,0,[0,1,2,3,4,5])
    result=progress.collect_pair(pair,tmp_path/'cache')
    assert result['state']=='validation_failed'
    assert result['n']==6
    assert result['views']['full']['metrics']['contribution.feature.l2']['mean']==[1.,1.]
    assert result['accuracy_checks']['ntk']['prediction_difference']==3
    assert 'differenza 3 predizioni' in result['error']
