from copy import deepcopy

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from merge_and_rebase.rebase.methods import steer
from scripts.benchmark_vision_components import SourceResiduals, choose_batch, fit_ridges, measure


class Visual(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer = torch.nn.Module()
        self.transformer.resblocks = torch.nn.ModuleList([torch.nn.Linear(3, 3)])
        self.proj = torch.nn.Parameter(torch.randn(3, 4))

    def forward(self, x):
        for block in self.transformer.resblocks:
            x = x + block(x)
        return x @ self.proj


def test_block_timings_use_the_production_residual_partition():
    torch.manual_seed(31)
    source, target = Visual(), Visual()
    tuned = deepcopy(source)
    with torch.no_grad():
        for p in tuned.parameters():
            p.add_(torch.randn_like(p) * 0.001)
    images = torch.randn(6, 3)
    loader = DataLoader(TensorDataset(images, torch.arange(6) % 2), batch_size=3)
    extractor = SourceResiduals(source, tuned)
    reference = steer._collect_linear_split(
        source_pretrained_visual=source,
        source_finetuned_params=extractor.params,
        target_visual=target,
        source_loader=loader,
        target_loader=loader,
        device=torch.device("cpu"),
    )
    with torch.no_grad():
        baseline = extractor.baseline(images)
        blocks = torch.stack([extractor.block(images, baseline, b) for b in range(extractor.n_blocks)], dim=1)
    torch.testing.assert_close(blocks, reference["delta_A_blocks"])
    torch.testing.assert_close(blocks.sum(1), reference["delta_A"], rtol=1e-3, atol=1e-4)


def test_each_ridge_is_measured_and_original_solver_is_restored():
    torch.manual_seed(3)
    data = {
        "features_A": torch.randn(6, 4),
        "delta_A": torch.randn(6, 4),
        "features_B": torch.randn(6, 4),
        "delta_A_blocks": torch.randn(6, 2, 4),
        "features_B_blocks": {0: torch.randn(6, 3), 1: torch.randn(6, 3), 2: torch.randn(6, 4)},
    }
    params = {
        "stage1_lambda": 1.0,
        "block_group_strategy": "concat",
        "ridge_lambda": 0.1,
        "block_ridge_mode": "smoothed_residual",
        "rho": 0.9,
        "block_ridge_lambda_scaling": "trace",
    }
    original = steer._ridge
    result = fit_ridges(data, torch.randn(2, 4), torch.randn(2, 4), params, 1, 3)
    assert steer._ridge is original
    assert len(result["per_ridge"]) == 2
    assert len(result["raw"]) == 6
    assert result["per_ridge"][0]["input_dim"] == 6
    assert result["per_ridge"][1]["input_dim"] == 4
    assert all(r["milliseconds"]["n"] == 3 for r in result["per_ridge"])
    assert all(r["device"] == "cpu" for r in result["per_ridge"])


def test_measure_discard_warmup_and_normalizes_by_actual_batch():
    calls = []
    result = measure(lambda: calls.append(1), torch.device("cpu"), 2, 3, 8)
    assert len(calls) == 5
    assert result["batch_seconds"]["n"] == 3
    assert result["ms_per_example"]["mean"] == pytest.approx(result["batch_seconds"]["mean"] * 1000 / 8)


def test_batch_search_recovers_from_oom():
    def probe(size):
        if size > 64:
            raise torch.cuda.OutOfMemoryError("simulated OOM")

    selected, attempts = choose_batch([32, 64, 128, 256], probe, torch.device("cpu"))
    assert selected == 64
    assert attempts[-1]["oom"]
