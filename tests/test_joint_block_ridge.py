"""Multi-output joint ridge, including both domain integrations."""
from types import SimpleNamespace

import pytest
import torch

from merge_and_rebase.rebase.methods import steer as math
from merge_and_rebase.rebase.text import steer_text_correction_context
from merge_and_rebase.rebase.text.steer_text import _head_as_identity, _pooled_features, _TextBlockCapture


@pytest.mark.parametrize('scaling', ['none', 'trace'])
def test_joint_matches_flat_ridge_and_sum_target(scaling):
    torch.manual_seed(10)
    blocks = {0:torch.randn(11,4,dtype=torch.float64), 1:torch.randn(11,7,dtype=torch.float64),
              2:torch.randn(11,2,dtype=torch.float64)}
    targets = torch.randn(11,5,3,dtype=torch.float64)
    coef, info = math._fit_joint_block_ridge(blocks,targets,regularization=0.8,regularization_scaling=scaling)
    scales = info['block_scales']
    x = torch.cat([v/s for v,s in zip(blocks.values(),scales)],dim=1)
    reference = math._ridge(x,targets.flatten(1),info['effective_lambda'])
    pred = math._predict_joint_block_ridge(coef,blocks,num_output_blocks=5,output_block_dim=3)
    torch.testing.assert_close(pred.flatten(1),x@reference)
    summed, _ = math._fit_concat_ridge(blocks,targets.sum(1),regularization=0.8,regularization_scaling=scaling)
    torch.testing.assert_close(pred.sum(1),math._predict_block_ridge(summed,blocks))
    assert info['output_dim'] == 15 and info['aggregation'] == 'sum'


@pytest.mark.parametrize('targets', [torch.zeros(3,4),torch.zeros(3,0,4)])
def test_joint_rejects_invalid_target_shape(targets):
    with pytest.raises(ValueError,match='nonempty targets'):
        math._fit_joint_block_ridge({0:torch.zeros(3,2)},targets,regularization=1.)


@pytest.mark.parametrize("target_depth", [2, 6])
def test_vision_live_different_depths(tmp_path, target_depth):
    from test_steer_rebase import _tiny_steer_models, _prepare_tiny_steer, steer_correction_context
    clfs = _tiny_steer_models(target_depth=target_depth)
    prepared = _prepare_tiny_steer(tmp_path,clfs,task='joint',feature_regime='linear',
                                   stage_2_strategy='joint_block_ridge')
    info = prepared['joint_block_info']
    assert info['aggregation'] == 'sum'
    assert info['num_output_blocks'] == prepared['num_source_blocks']
    assert info['num_output_blocks'] == 4  # three source transformer blocks + final component
    x=torch.randn(4,3,16,16)
    visual = clfs[2].model.visual
    capture, final_ids, expected_blocks = math._activation_capture_for_visual(visual, "residual", "mean")
    with torch.no_grad(), capture:
        pooled = math._l2_normalize(clfs[2].model.encode_image(x))
    blocks = math._complete_captured_activations(capture, final_output=pooled,
                                               final_ids=final_ids, expected_blocks=expected_blocks)
    assert len(blocks) == target_depth + 1
    activations = {'global':pooled, 'blocks':blocks}
    separated = prepared['block_correction_fn'](activations)
    assert separated.shape == (4, 4, pooled.shape[1])
    torch.testing.assert_close(prepared['correction_fn'](activations), separated.sum(1).to(pooled))
    with steer_correction_context(clfs[2],prepared):
        actual=clfs[2](x)
    assert torch.isfinite(actual).all()
    with pytest.raises(ValueError,match="joint_block_ridge requires"):
        _prepare_tiny_steer(tmp_path,clfs,task='bad',feature_regime='standard',stage_2_strategy='joint_block_ridge')


def test_text_joint_attention_cache_and_live(tmp_path, monkeypatch):
    import test_text_rebase as helpers
    original=helpers._text_loaders
    def pairs(*args,**kwargs):
        loaders=original(*args,**kwargs)
        for split in ('train','test'):getattr(loaders,split).dataset.input_ids[:,2]=1
        return loaders
    monkeypatch.setattr(helpers,'_text_loaders',pairs)
    _,target=helpers._steer_prepare(tmp_path,stage_2_strategy='concat_ridge',feature_regime='linear')
    external=tmp_path/'external'
    loaders=pairs()
    for split in ('train','test'):
        directory=external/'rte/linear'/split;directory.mkdir(parents=True)
        old=tmp_path/'cache/src_to_tgt/rte/linear'/split
        for name in ('features_A','features_B','delta_A','delta_A_blocks','y_A'):
            torch.save(torch.load(old/f'{name}.pt',weights_only=True),directory/f'{name}.pt')
        chunks={}
        for batch in getattr(loaders,split):
            with torch.no_grad(),_head_as_identity(target),_TextBlockCapture(target,'segments','attention') as capture:
                capture.attention_mask=batch['attention_mask'];capture.input_ids=batch['input_ids']
                _pooled_features(target,batch,torch.device('cpu'))
            for b,v in capture.activations.items():chunks.setdefault(b,[]).append(v)
        torch.save({b:torch.cat(v) for b,v in chunks.items()},directory/'features_B_blocks_src-attention_pool-mean_segpool.pt')
    params=dict(stage_2_strategy='joint_block_ridge',feature_regime='linear',target_block_pooling='segments',
                block_source='attention',external_feature_pair_dir=str(external))
    prepared,target=helpers._steer_prepare(tmp_path,**params)
    batch=next(iter(loaders.test))
    with torch.no_grad(),_head_as_identity(target) as head,_TextBlockCapture(target,'segments','attention') as capture:
        capture.attention_mask=batch['attention_mask'];capture.input_ids=batch['input_ids']
        pooled=_pooled_features(target,batch,torch.device('cpu'))
    blocks=dict(capture.activations);blocks[len(blocks)]=pooled
    activations={'global':pooled,'blocks':blocks}
    separated=prepared['block_correction_fn'](activations)
    assert separated.shape[1:] == (prepared['num_source_blocks'],pooled.shape[1])
    torch.testing.assert_close(prepared['correction_fn'](activations),separated.sum(1).to(pooled))
    expected=(pooled+separated.sum(1).to(pooled))@head.weight.T+head.bias
    with torch.no_grad(),steer_text_correction_context(SimpleNamespace(model=target),prepared):
        actual=target(input_ids=batch['input_ids'],attention_mask=batch['attention_mask']).logits
    torch.testing.assert_close(actual,expected,atol=1e-5,rtol=1e-5)
    (external/'rte/linear/train/delta_A_blocks.pt').unlink()
    with pytest.raises(FileNotFoundError,match='per-block source deltas'):
        helpers._steer_prepare(tmp_path,**params)
    with pytest.raises(ValueError,match='joint_block_ridge requires'):
        helpers._steer_prepare(tmp_path,stage_2_strategy='joint_block_ridge',feature_regime='standard')
