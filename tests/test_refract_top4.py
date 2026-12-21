import importlib.util
from pathlib import Path
import pytest
import torch
from merge_and_rebase.rebase.methods import steer
from test_steer_rebase import _prepare_tiny_logit


def test_selection_is_mean_of_residual_norms_and_includes_output():
    d = torch.zeros(2, 13, 2, dtype=torch.float64)
    d[:, :, 0] = torch.arange(13)
    d[1, 0, 0] = -100  # mean(norm), not norm(mean)
    selected = steer._select_source_blocks(d, 4)
    assert selected['selected_source_ids'] == [0, 10, 11, 12]
    assert selected['norms'][0] == 50
    assert selected['ranking'][:4] == [0, 12, 11, 10]
    assert steer._select_source_blocks(torch.ones(3, 13, 2), 4)['selected_source_ids'] == [0, 1, 2, 3]
    with pytest.raises(ValueError):
        steer._select_source_blocks(d * float('nan'), 4)


@pytest.mark.parametrize('count', [13, 25])
@pytest.mark.parametrize('mode', ['independent', 'smoothed_residual'])
def test_pairing_preserves_depth_and_discarded_inputs_do_not_contribute(count, mode):
    torch.manual_seed(1)
    groups = steer._residual_site_groups(13, count)
    ids = [1, 4, 10, 12]
    ratio = (count - 1) // 12
    assert groups[4] == list(range(4 * ratio, 5 * ratio))
    assert groups[12] == [count - 1]
    blocks = {b: torch.randn(10, 3, dtype=torch.float64) for b in range(count)}
    local = steer._selected_residual_inputs(blocks, ids, groups)
    if count == 25:
        original = steer._group_blocks_concat({b: blocks[b] for b in range(24)}, 12)
        original[12] = blocks[24]
        assert all(torch.equal(local[j], original[s]) for j, s in enumerate(ids))
    targets = torch.randn(10, 4, 2, dtype=torch.float64)
    coefs = steer._fit_block_ridge(local, targets, selected=torch.arange(10), regularization=1., mode=mode)
    before = steer._predict_block_ridge(coefs, local)
    keep = {b for s in ids for b in groups[s]}
    changed = {b: value if b in keep else value + 1e6 for b, value in blocks.items()}
    assert torch.equal(before, steer._predict_block_ridge(coefs, steer._selected_residual_inputs(changed, ids, groups)))
    # Verify carry traverses selected targets in depth order without skipped targets.
    state = torch.zeros_like(targets[:, 0])
    for j in range(4):
        carry = .9 * state if mode == 'smoothed_residual' else torch.zeros_like(state)
        expected = steer._ridge(local[j], targets[:, j] + carry, 1.)
        assert torch.equal(coefs[j], expected)
        state = carry + targets[:, j] - local[j] @ expected


@pytest.mark.parametrize('mode', ['independent', 'smoothed_residual'])
def test_prepare_matches_manual_cache_fit_and_diagnostics(tmp_path, mode):
    prepared, _, _ = _prepare_tiny_logit(tmp_path, strategy='block_ridge', regime='linear',
        source_block_top_k=2, block_ridge_mode=mode, block_ridge_diagnostics=True)
    selection = prepared['diagnostics']['source_block_selection']
    train = tmp_path / 'features/source_to_target/tiny_logit_block_ridge_linear/linear/train'
    load = lambda name: torch.load(train / f'{name}.pt', weights_only=True)
    y = load('y_A'); support = steer._few_shot(y, 2, 42)
    d = load('delta_A_blocks')[support].double()
    assert selection['norms'] == steer._select_source_blocks(d, 2)['norms']
    ids = selection['selected_source_ids']
    wa = load('head_A').double(); wb = load('head_B').double()
    logmap, _, _ = steer._stage1_projection(f_a=load('features_A').double(), delta_a=load('delta_A').double(),
        f_b=load('features_B').double(), w_a=wa, w_b=wb, selected=support, regularization=1.)
    inputs = steer._selected_residual_inputs({b: v[support].double() for b, v in load('features_B_blocks').items()},
        ids, selection['target_site_groups'])
    targets = d[:, ids] @ logmap.T @ torch.linalg.pinv(wb).T
    manual = steer._fit_block_ridge(inputs, targets, selected=torch.arange(len(support)), regularization=1., mode=mode)
    actual = prepared['correction_fn'].__kwdefaults__['_coefficients']
    assert all(torch.allclose(a, b, atol=1e-10) for a, b in zip(actual, manual))
    testdir = train.parent / 'test'
    blocks = torch.load(testdir / 'features_B_blocks.pt', weights_only=True)
    f = torch.load(testdir / 'features_B.pt', weights_only=True)
    expected = steer._predict_block_ridge(manual, steer._selected_residual_inputs(
        {b: v.double() for b, v in blocks.items()}, ids, selection['target_site_groups']))
    assert torch.allclose(prepared['correction_fn']({'global': f.double(), 'blocks': blocks}), expected, atol=1e-10)
    assert len(prepared['diagnostics']['block_error_profile']['test']['local']) == 2


def test_cache_runner_scoring_matches_repository_accuracy():
    spec = importlib.util.spec_from_file_location('runner', Path(__file__).resolve().parents[1] / 'scripts/run_refract_top4.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    train_b, test_b, heads_b = module.cache_paths('vitb16_laion2b', 'SVHN')
    assert '/linear_feature/ViT-B-16_datacomp_xl_s13b_b90k_to_ViT-B-16_laion2b_s34b_b88k/SVHN/linear/' in str(train_b)
    assert train_b.name == 'train_50perclass' and test_b.name == 'test' and heads_b.name == 'train'
    assert '/steer_svhn96_source_only/' in str(module.cache_paths('vitl14_datacomp', 'SVHN')[0])
    torch.manual_seed(6)
    data = {'features_B': torch.randn(19, 3).double(), 'y_A': torch.randint(0, 2, (19,)),
            'features_B_blocks': {b: torch.randn(19, 3).double() for b in range(13)}}
    w = torch.randn(2, 3).double(); ids = [0, 4, 8, 12]; groups = steer._residual_site_groups(13, 13)
    coefs = [torch.randn(3, 3).double() for _ in ids]
    corrected = data['features_B'] + steer._predict_block_ridge(coefs, steer._selected_residual_inputs(data['features_B_blocks'], ids, groups))
    actual = module.score(data, w, coefs, ids, groups, batch_size=4)
    assert actual['accuracy'] == pytest.approx(steer._accuracy(corrected, w, data['y_A']))


def test_selecting_all_tiny_groups_matches_unmodified_method(tmp_path):
    original, _, _ = _prepare_tiny_logit(tmp_path/'original', strategy='block_ridge', regime='linear',
                                       block_ridge_mode='smoothed_residual')
    selected, _, _ = _prepare_tiny_logit(tmp_path/'selected', strategy='block_ridge', regime='linear',
                                       block_ridge_mode='smoothed_residual', source_block_top_k=4)
    assert 'source_block_selection' not in original['diagnostics']
    assert selected['diagnostics']['source_block_selection']['selected_source_ids'] == [0, 1, 2, 3]
    a=original['correction_fn'].__kwdefaults__['_coefficients']
    b=selected['correction_fn'].__kwdefaults__['_coefficients']
    assert all(torch.equal(x,y) for x,y in zip(a,b))
