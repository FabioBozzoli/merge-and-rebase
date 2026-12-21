import json
from scripts.recover_refract_joint import configurations, succeeded


def test_recovery_grid_covers_requested_sweeps():
    rows = list(configurations())
    assert len(rows) == 348
    assert len({r['summary'] for r in rows}) == 348
    for pair in ('vitb16_laion2b','vitl14_datacomp','t5_large','roberta_base'):
        selected = [r for r in rows if r['pair'] == pair]
        assert [r['index'] for r in selected] == list(range(120 if pair.startswith('vit') else 54))
        assert {r['seed'] for r in selected} == {33,54,89}
        assert {r['shots'] for r in selected} == ({1,2,5,10,20} if pair.startswith('vit') else {200,300,500})


def test_recovery_only_skips_complete_success(tmp_path):
    summary = tmp_path/'summary.json'
    item = {'summary':str(summary)}
    assert not succeeded(item)
    summary.write_text('{')
    assert not succeeded(item)
    summary.write_text(json.dumps({'run_logging':{'status':'failed'},'test_results':{'score':0.8}}))
    assert not succeeded(item)
    summary.write_text(json.dumps({'run_logging':{'status':'success'},'test_results':{'score':0.8}}))
    assert succeeded(item)
