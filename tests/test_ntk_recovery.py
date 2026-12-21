import importlib.util
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('recovery',ROOT/'scripts/supervise_ntk_recovery.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def state():
    return dict(excluded_nodes=['rezzonico'],attempts={},overrides={},blocked={},gates={},batches=[],events=[],finished=False)


def test_failure_classification():
    assert m.classify('RuntimeError: No CUDA GPUs are available','FAILED')=='cuda_node'
    assert m.classify('torch.OutOfMemoryError: CUDA out of memory','FAILED')=='gpu_memory'
    assert m.classify('','TIMEOUT')=='timeout'
    assert m.classify('Disk quota exceeded','FAILED')=='storage'
    assert m.classify('STEER feature decomposition mismatch','FAILED')=='unknown'


def test_timeout_and_node_failures_adapt_without_scientific_changes():
    s=state();batch=dict(job='10',family='vitl14_svhn',spec=dict(hours=2,ram_gb=16))
    m.recover_failure(483,batch,'TIMEOUT','gervasoni','',s)
    assert s['overrides']['483']['hours']==4
    original=m.command
    m.command=lambda *args,**kwargs:'gpu_RTX5000_16G'
    try:
        m.recover_failure(21,batch,'FAILED','other-bad-node','No CUDA GPUs are available',s)
    finally:
        m.command=original
    assert s['excluded_nodes']==['other-bad-node','rezzonico']
    assert not s['blocked']
    m.recover_failure(22,batch,'FAILED','node','feature reconstruction mismatch',s)
    assert '22' in s['blocked']
    m.recover_failure(23,batch,'FAILED','node','Disk quota exceeded',s)
    assert s['paused_reason']


def test_canary_gates_prevent_mass_resubmission(tmp_path,monkeypatch):
    (tmp_path/'supervision').mkdir()
    missing={21,22,257,258,480,481}
    monkeypatch.setattr(m,'completed',lambda root,i:i not in missing)
    monkeypatch.setattr(m,'accounting',lambda jobs:{})
    submitted=[]
    def fake_submit(indices,spec,s,root,canary):
        submitted.append((indices,canary))
        batch=dict(job=str(100+len(submitted)),indices=indices,handled=[],family=m.family(indices[0]),canary=canary,spec=spec)
        s['batches'].append(batch)
        return batch
    monkeypatch.setattr(m,'submit',fake_submit)
    monkeypatch.setattr(m,'command',lambda *args,**kwargs:'999')
    s=state();m.tick(s,tmp_path,8)
    assert submitted==[([21],True),([257],True),([480],True)]
    m.tick(s,tmp_path,8)
    assert len(submitted)==3 # No further submission before each canary completes.
    assert len(s['active_indices'])==3


def test_resource_limits_and_retry_cap(monkeypatch):
    monkeypatch.setattr(m,'command',lambda *args,**kwargs:'gpu_RTX5000_16G')
    assert m.resource_spec(480,{})['hours']==2
    assert m.resource_spec(21,{})['ram_gb']==8
    assert 'gpu_RTX5000_16G' not in m.resource_spec(257,{'gpu_min':24})['features']
    s=state();s['attempts']['21']=3
    m.recover_failure(21,dict(job='1',family='vitb16',spec=dict(hours=1,ram_gb=8)),
                      'FAILED','node','No CUDA GPUs are available',s)
    assert '21' in s['blocked']


def test_avoids_bad_gpu_family_without_forbidden_node_exclusion():
    p=m.resource_spec(257,{},['gpu_RTX5000_16G'])
    assert 'gpu_RTX5000_16G' not in p['features']
    assert 'gpu_RTX_A5000_24G' in p['features']


def test_submission_uses_allowed_constraints_and_keeps_retry_state(tmp_path,monkeypatch):
    calls=[]
    def fake(args,**kwargs):
        calls.append(args);return '123'
    monkeypatch.setattr(m,'command',fake)
    s=state();s['disabled_gpu_features']=['gpu_RTX5000_16G']
    spec=m.resource_spec(21,{},s['disabled_gpu_features'])
    result=m.submit([21],spec,s,tmp_path,True)
    assert result['job']=='123' and s['attempts']['21']==1
    assert not any(arg.startswith('--exclude') for arg in calls[0])
    constraint=next(arg for arg in calls[0] if arg.startswith('--constraint='))
    assert 'gpu_RTX5000_16G' not in constraint
