"""Numerical and partition checks, independent of downloads and GPUs."""
import torch
from torch import nn
from merge_and_rebase.eval.ntk_residuals import ResidualAnalyzer, nested_indices, norm_metrics, check_close
from merge_and_rebase.rebase.methods.steer import _collect_linear_split


class TinyTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.resblocks = nn.ModuleList([nn.Linear(4, 4), nn.Linear(4, 4)])

    def forward(self, x):
        for block in self.resblocks:
            x = torch.tanh(block(x))
        return x


class TinyVisual(nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer = TinyTransformer()
        self.ln_post = nn.LayerNorm(4)
        self.proj = nn.Parameter(torch.randn(4, 3))

    def forward(self, x):
        x = self.transformer(x)
        return self.ln_post(x[:, 0]) @ self.proj


def build(changed=True):
    torch.manual_seed(42)
    model = TinyVisual().eval()
    tuned = {n: p.detach().clone() + (torch.randn_like(p)*.01 if changed else 0)
             for n, p in model.named_parameters()}
    analyzer = ResidualAnalyzer(model, tuned, torch.randn(5, 3))
    return analyzer, torch.randn(3, 6, 4)


def test_matches_repository_extraction():
    analyzer, images = build()
    result = analyzer.analyze(images)
    loader = [(images, torch.zeros(len(images), dtype=torch.long))]
    reference = _collect_linear_split(source_pretrained_visual=analyzer.visual,
        source_finetuned_params=analyzer.tuned, target_visual=analyzer.visual,
        source_loader=loader, target_loader=loader, device=torch.device('cpu'))
    check_close(result['contribution.feature.l2'], reference['delta_A_blocks'].norm(dim=-1), 'blocks')
    check_close(result['_linear_features'], reference['features_A']+reference['delta_A'], 'global')
    assert analyzer.n_groups == 3
    assert result['activation.mean.l2'].shape == (3, 2)
    assert result['contribution.feature.pair_cosine'].shape == (3, 9)
    assert result['check.feature_max_abs'].max() < 1e-5


def test_zero_delta_and_hook_cleanup():
    analyzer, images = build(False)
    result = analyzer.analyze(images)
    for key, value in result.items():
        if key.endswith(('.l2', '.rms', '.relative')):
            assert value.abs().max() < 1e-6, key
    assert all(not b._forward_hooks for b in analyzer.modules)


def test_nested_balanced_indices_and_small_classes():
    labels = torch.tensor([0]*25 + [1]*25 + [2]*3)
    indices = nested_indices(labels)
    assert indices == nested_indices(labels)
    for smaller, larger in zip(('1','2','5','10'), ('2','5','10','20')):
        assert set(indices[smaller]) <= set(indices[larger])
    assert torch.bincount(labels[indices['20']]).tolist() == [20,20,3]


def test_norm_is_per_example_and_rms_dimension_adjusted():
    delta = torch.tensor([[3.,4.],[-3.,-4.]])
    stats = norm_metrics(delta, torch.ones_like(delta))
    assert stats['l2'].tolist() == [5.,5.]
    torch.testing.assert_close(stats['rms'], torch.tensor([5.,5.])/2**.5)


def test_intermediate_jvp_is_differentiable_and_matches_finite_difference():
    from torch.func import functional_call
    analyzer, images = build()
    bases, derivatives = analyzer.intermediate_jvp(images)
    epsilon = .01
    outputs = []
    for sign in (-1., 1.):
        parameters = {n: analyzer.base[n] + sign*epsilon*(analyzer.tuned[n]-analyzer.base[n])
                      for n in analyzer.lin.param_names}
        with analyzer.capture() as captured:
            functional_call(analyzer.visual, parameters, (images,))
            outputs.append([captured[i].clone() for i in range(len(analyzer.modules))])
    for i, derivative in enumerate(derivatives):
        finite = (outputs[1][i]-outputs[0][i])/(2*epsilon)
        torch.testing.assert_close(derivative, finite, rtol=.02, atol=2e-5)
    assert len(bases) == 2


def test_readout_check_propagates_feature_error_at_near_zero_logits():
    from merge_and_rebase.eval.ntk_residuals import project_block_residuals
    import pytest
    # FP32 JVP residuals pass the STEER feature tolerance; CLIP scale amplifies
    # this discrepancy at an almost-zero logit beyond the old absolute tolerance.
    parts = torch.tensor([[[.4, -.4], [-.3, .3]]], dtype=torch.float32)
    delta = parts.sum(1) + torch.tensor([[2e-6, -2e-6]])
    head = torch.tensor([[1., -1.], [1., 1.]])
    projected_parts, projected_delta, checks = project_block_residuals(parts, delta, head, 100.)
    assert checks['check.logit_max_abs'].max() > 1e-4
    assert checks['check.projection_distributivity_max_abs'].max() < 1e-10
    assert projected_parts.dtype == projected_delta.dtype == torch.float64
    # A true feature reconstruction failure must still fail; no widened tolerance.
    with pytest.raises(RuntimeError, match='STEER feature decomposition'):
        project_block_residuals(parts, delta + .1, head, 100.)
