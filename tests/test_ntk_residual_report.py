import importlib.util
import json
import hashlib
from pathlib import Path
import torch

spec = importlib.util.spec_from_file_location('residual_report', Path(__file__).resolve().parents[1] / 'scripts/report_ntk_residuals.py')
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


def test_aggregate_reorders_shards_balances_subsets_and_rejects_partial_test(tmp_path):
    manifest = dict(test_size=6, labels=[0,1,0,1,0,1], classnames=['a','b'],
                    expected_zero_shot=dict(test_top1=1.), expected_metrics=dict(test_top1=1.))
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    def save(shard, ids):
        directory=tmp_path/f'shard_{shard:02d}'
        directory.mkdir()
        labels=torch.tensor(manifest['labels'])[ids]
        torch.save(dict(identity=hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest(),indices=torch.tensor(ids),metrics={
            'labels':labels,'base_prediction':labels,'ntk_prediction':labels,
            'contribution.feature.l2':torch.tensor(ids, dtype=torch.float32)[:,None]}),directory/'chunk_00000.pt')
    save(0,[0,2,4])
    result, status=report.aggregate(tmp_path)
    assert result is None and status=='3/6 examples'
    save(1,[1,3,5])
    result,status=report.aggregate(tmp_path)
    assert status=='complete'
    assert result['subsets']['full']['metrics']['contribution.feature.l2']['mean']==[2.5]
    assert result['subsets']['1']['class_counts']==[1,1]
    assert result['subsets']['20']['class_counts']==[3,3]
