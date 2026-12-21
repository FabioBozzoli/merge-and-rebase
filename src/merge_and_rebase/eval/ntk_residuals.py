"""Per-example NTK diagnostics with STEER's exact residual parameter partition."""
from __future__ import annotations

from contextlib import contextmanager
import torch
from torch.func import functional_call, jvp

from merge_and_rebase.rebase.methods.steer import _parameter_blocks_for_visual, _l2_normalize
from merge_and_rebase.utils.linearization import LinearizedModule, forward_ad_safe_attention_context


def check_close(actual, expected, label):
    if not torch.allclose(actual, expected, rtol=1e-3, atol=1e-4):
        error = (actual - expected).abs().max().item()
        raise RuntimeError(f'{label}: max absolute reconstruction error {error:.6g}')


def norm_metrics(delta, base):
    """Norm per example (never norm of the batch mean)."""
    d, b = delta.flatten(1), base.flatten(1)
    norm = d.norm(dim=1)
    return {'l2': norm, 'relative': norm / b.norm(dim=1).clamp_min(1e-12),
            'rms': norm / d.shape[1] ** 0.5}


def project_block_residuals(parts, delta, head, scale):
    """Check linear readout without amplifying an elementwise FP32 JVP tolerance.

    Independent JVPs need only agree within the existing STEER feature check.
    Their feature discrepancy is amplified by the head and CLIP scale, especially
    at logits near zero. Check projection distributivity separately in FP64 and
    verify that the logit reconstruction discrepancy is exactly the propagated
    feature discrepancy. Neither the feature tolerance nor the JVPs are changed.
    """
    check_close(parts.sum(1), delta, 'STEER feature decomposition')
    p, d, w = parts.double(), delta.double(), head.double()
    projected_parts = float(scale) * (p @ w.T)
    projected_delta = float(scale) * (d @ w.T)
    projected_sum = float(scale) * (p.sum(1) @ w.T)
    distributed = projected_parts.sum(1)
    propagated_error = float(scale) * ((p.sum(1) - d) @ w.T)
    torch.testing.assert_close(distributed, projected_sum, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(distributed - projected_delta, propagated_error, rtol=1e-8, atol=1e-10)
    return projected_parts, projected_delta, {
        'check.logit_max_abs': (distributed - projected_delta).abs().amax(1).cpu(),
        'check.projection_distributivity_max_abs': (distributed - projected_sum).abs().amax(1).cpu(),
    }


def nested_indices(labels, ks=(1, 2, 5, 10, 20), seed=42):
    generator = torch.Generator().manual_seed(seed)
    result = {str(k): [] for k in ks}
    for label in labels.unique(sorted=True):
        ids = torch.where(labels == label)[0]
        ids = ids[torch.randperm(len(ids), generator=generator)]
        for k in ks:
            result[str(k)].extend(ids[:k].tolist())
    return {k: sorted(v) for k, v in result.items()}


class ResidualAnalyzer:
    def __init__(self, visual, tuned_params, head, scale=100., mode_params=None):
        self.visual = visual.eval()
        for parameter in visual.parameters():
            parameter.requires_grad_(False)
        self.groups, self.n_groups = _parameter_blocks_for_visual(visual, 'residual')
        self.lin = LinearizedModule.from_module(visual, copy_module=False)
        self.base = dict(zip(self.lin.param_names, self.lin.theta0, strict=True))
        self.tuned = {n: tuned_params[n].detach() for n in self.lin.param_names}
        self.head, self.scale = head.detach(), float(scale)
        self.mode = dict(mode_params or {})
        self.modules = list(visual.transformer.resblocks)
        self.group_names = ['stem+resblock.0'] + [f'resblock.{i}' for i in range(1, len(self.modules))] + ['ln_post+proj']

    def logits(self, features, normalize=False):
        if normalize:
            features = _l2_normalize(features)
        return self.scale * (features @ self.head.T)

    def effective_features(self, features):
        return _l2_normalize(features) if self.mode.get('linearized_feature_normalization', True) else features

    def effective_logits(self, features):
        return self.logits(self.effective_features(features), self.mode.get('linearized_logit_normalization', True))

    @contextmanager
    def capture(self):
        values = {}
        def hook(i):
            def save(_module, _inputs, output):
                values[i] = output[0] if isinstance(output, (tuple, list)) else output
            return save
        handles = [module.register_forward_hook(hook(i)) for i, module in enumerate(self.modules)]
        try:
            yield values
        finally:
            for handle in handles:
                handle.remove()

    def intermediate_jvp(self, images):
        buffers = dict(self.visual.named_buffers())
        tangents = tuple(self.tuned[n] - self.base[n] for n in self.lin.param_names)
        with self.capture() as captured:
            def function(*parameters):
                functional_call(self.visual, (dict(zip(self.lin.param_names, parameters, strict=True)), buffers), (images,))
                return tuple(captured[i] for i in range(len(self.modules)))
            with forward_ad_safe_attention_context(images.device):
                return jvp(function, self.lin.theta0, tangents)

    def lens(self, activation):
        feature = self.visual.ln_post(activation[:, 0])
        if self.visual.proj is not None:
            feature = feature @ self.visual.proj
        return self.logits(feature, normalize=True)

    @torch.no_grad()
    def analyze(self, images):
        result = {}
        def record(prefix, delta, baseline):
            for name, value in norm_metrics(delta, baseline).items():
                result[f'{prefix}.{name}'] = value.detach().cpu()
        base_features = _l2_normalize(self.visual(images))
        linear_features = self.lin.forward(current_params=self.tuned, args=(images,), output_transform=_l2_normalize)
        delta = linear_features - base_features
        parts = []
        for group in range(self.n_groups):
            masked = {n: self.tuned[n] if g == group else self.base[n]
                      for n, g in zip(self.lin.param_names, self.groups, strict=True)}
            value = self.lin.forward(current_params=masked, args=(images,), output_transform=_l2_normalize)
            parts.append(value - base_features)
        parts = torch.stack(parts, dim=1)
        check_close(parts.sum(1), delta, 'STEER feature decomposition')
        result['check.feature_max_abs'] = (parts.sum(1)-delta).abs().amax(1).cpu()
        record('global.linear_feature', delta, base_features)
        exact_features = self.effective_features(linear_features)
        base_effective = self.effective_features(base_features)
        record('global.effective_feature', exact_features - base_effective, base_effective)
        base_logits = self.effective_logits(base_features)
        logit_parts, logit_delta, projection_checks = project_block_residuals(
            parts, delta, self.head, self.scale)
        result.update(projection_checks)
        exact_logits = self.effective_logits(linear_features)
        record('global.effective_logits', exact_logits - base_logits, base_logits)
        record('global.linear_logits', logit_delta, base_logits)
        # First-order readout at the pretrained feature, including configured normalization.
        effective_parts = torch.stack([jvp(self.effective_logits, (base_features,), (p,))[1] for p in parts.unbind(1)], 1)
        record('global.readout_linearization_error', (exact_logits-base_logits) - effective_parts.sum(1), exact_logits-base_logits)
        for prefix, values, baseline, total in [
            ('contribution.feature', parts, base_features, delta),
            ('contribution.logits', logit_parts, base_logits, logit_delta),
            ('contribution.effective_logits_tangent', effective_parts, base_logits, effective_parts.sum(1)),
        ]:
            for name in ('l2', 'relative', 'rms'):
                result[f'{prefix}.{name}'] = torch.stack([norm_metrics(p, baseline)[name] for p in values.unbind(1)], 1).cpu()
            unit = torch.nn.functional.normalize(values, dim=-1, eps=1e-12)
            result[f'{prefix}.cosine_total'] = (unit * torch.nn.functional.normalize(total, dim=-1)[:, None]).sum(-1).cpu()
            result[f'{prefix}.pair_cosine'] = (unit @ unit.transpose(1, 2)).flatten(1).cpu()
            result[f'{prefix}.cancellation_ratio'] = (total.norm(dim=-1) / values.norm(dim=-1).sum(1).clamp_min(1e-12)).cpu()
        bases, deltas = self.intermediate_jvp(images)
        intermediate = {}
        for h0, dh in zip(bases, deltas, strict=True):
            for pooling, a, d in [('mean', h0.mean(1), dh.mean(1)), ('cls', h0[:, 0], dh[:, 0]), ('tokens', h0, dh)]:
                for metric, value in norm_metrics(d, a).items():
                    intermediate.setdefault(f'activation.{pooling}.{metric}', []).append(value)
            z0, zft = self.lens(h0), self.lens(h0 + dh)
            for metric, value in norm_metrics(zft-z0, z0).items():
                intermediate.setdefault(f'activation.lens_logits.{metric}', []).append(value)
        result.update({key: torch.stack(values, 1).cpu() for key, values in intermediate.items()})
        result['base_prediction'] = base_logits.argmax(1).cpu()
        result['ntk_prediction'] = exact_logits.argmax(1).cpu()
        # Pilot checks use these; they need not be retained in persisted norm shards.
        result['_linear_features'] = linear_features
        result['_effective_logits'] = exact_logits
        return result
