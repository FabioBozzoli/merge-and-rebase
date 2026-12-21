from types import SimpleNamespace

import pytest
import torch

from test_text_rebase import _steer_prepare, _text_loaders
from merge_and_rebase.rebase.text import steer_text_correction_context
from merge_and_rebase.rebase.text.steer_text import _head_as_identity, _pooled_features, _TextBlockCapture


@pytest.mark.parametrize('regime', ['standard', 'linear'])
def test_concat_ridge_live_matches_cached_blocks(tmp_path, regime):
    prepared, target = _steer_prepare(tmp_path, stage_2_strategy='concat_ridge', feature_regime=regime)
    batch = next(iter(_text_loaders().test))
    with torch.no_grad(), _head_as_identity(target) as head, _TextBlockCapture(target) as capture:
        capture.attention_mask = batch['attention_mask']
        pooled = _pooled_features(target, batch, torch.device('cpu'))
    blocks = dict(capture.activations)
    blocks[len(blocks)] = pooled
    correction = prepared['correction_fn']({'global': pooled, 'blocks': blocks})
    expected = pooled @ head.weight.T + head.bias + correction @ head.weight.T
    with torch.no_grad(), steer_text_correction_context(SimpleNamespace(model=target), prepared, alpha=1.0):
        actual = target(input_ids=batch['input_ids'], attention_mask=batch['attention_mask']).logits
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    assert torch.isfinite(actual).all()

@pytest.mark.parametrize('regime', ['standard', 'linear'])
def test_joint_segments_fit_and_live_match(tmp_path, monkeypatch, regime):
    import test_text_rebase as helpers
    original = helpers._text_loaders

    def pair_loaders(*args, **kwargs):
        loaders = original(*args, **kwargs)
        for split in ('train', 'test'):
            getattr(loaders, split).dataset.input_ids[:, 2] = 1
        return loaders

    monkeypatch.setattr(helpers, '_text_loaders', pair_loaders)
    prepared, target = helpers._steer_prepare(tmp_path, stage_2_strategy='concat_ridge',
                                            feature_regime=regime, target_block_pooling='segments')
    batch = next(iter(pair_loaders().test))
    with torch.no_grad(), _head_as_identity(target) as head, _TextBlockCapture(target, 'segments') as capture:
        capture.attention_mask = batch['attention_mask']
        capture.input_ids = batch['input_ids']
        pooled = _pooled_features(target, batch, torch.device('cpu'))
    blocks = dict(capture.activations)
    assert all(v.shape[-1] == 3 * target.config.d_model for v in blocks.values())
    blocks[len(blocks)] = pooled
    correction = prepared['correction_fn']({'global': pooled, 'blocks': blocks})
    expected = (pooled + correction) @ head.weight.T + head.bias
    with torch.no_grad(), steer_text_correction_context(SimpleNamespace(model=target), prepared):
        actual = target(input_ids=batch['input_ids'], attention_mask=batch['attention_mask']).logits
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_roberta_segments_exclude_double_separator_and_bos():
    from transformers import RobertaConfig
    from merge_and_rebase.rebase.text.encoder_classifier import pool_features
    ids = torch.tensor([[0, 4, 5, 2, 2, 6, 7, 2, 1]])
    mask = (ids != 1).long()
    hidden = torch.arange(9, dtype=torch.float32).view(1, 9, 1)
    pooled = pool_features(hidden, mask, ids, RobertaConfig(), 'segments')
    torch.testing.assert_close(pooled, torch.tensor([[1.5, 5.5, 3.5]]))


def test_external_attention_cache_matches_live(tmp_path, monkeypatch):
    import test_text_rebase as helpers
    original = helpers._text_loaders
    def pairs(*args, **kwargs):
        loaders = original(*args, **kwargs)
        for split in ('train', 'test'):
            getattr(loaders, split).dataset.input_ids[:, 2] = 1
        return loaders
    monkeypatch.setattr(helpers, '_text_loaders', pairs)
    _, target = helpers._steer_prepare(tmp_path, stage_2_strategy='concat_ridge', feature_regime='linear')
    cache = tmp_path / 'external'
    loaders = pairs()
    for split in ('train','test'):
        old = tmp_path / 'cache/src_to_tgt/rte/linear' / split
        dest = cache / 'rte/linear' / split
        dest.mkdir(parents=True)
        for key in ('features_A','delta_A','features_B','y_A'):
            torch.save(torch.load(old / f'{key}.pt', weights_only=True), dest / f'{key}.pt')
        chunks = {}
        for batch in getattr(loaders, split):
            with torch.no_grad(), _head_as_identity(target), _TextBlockCapture(target, 'segments', 'attention') as capture:
                capture.attention_mask = batch['attention_mask']
                capture.input_ids = batch['input_ids']
                _pooled_features(target, batch, torch.device('cpu'))
            for b,v in capture.activations.items(): chunks.setdefault(b,[]).append(v)
        torch.save({b:torch.cat(v) for b,v in chunks.items()},dest/'features_B_blocks_src-attention_pool-mean_segpool.pt')
    prepared,target = helpers._steer_prepare(tmp_path,stage_2_strategy='concat_ridge',feature_regime='linear',
                                            target_block_pooling='segments',block_source='attention',
                                            external_feature_pair_dir=str(cache))
    batch = next(iter(loaders.test))
    with torch.no_grad(), _head_as_identity(target) as head, _TextBlockCapture(target,'segments','attention') as capture:
        capture.attention_mask=batch['attention_mask'];capture.input_ids=batch['input_ids']
        pooled=_pooled_features(target,batch,torch.device('cpu'))
    blocks=dict(capture.activations);blocks[len(blocks)]=pooled
    expected=(pooled+prepared['correction_fn']({'global':pooled,'blocks':blocks}))@head.weight.T+head.bias
    with torch.no_grad(),steer_text_correction_context(SimpleNamespace(model=target),prepared):
        actual=target(input_ids=batch['input_ids'],attention_mask=batch['attention_mask']).logits
    torch.testing.assert_close(actual,expected,atol=1e-5,rtol=1e-5)
