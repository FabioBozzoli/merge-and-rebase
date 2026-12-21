import ast
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from merge_and_rebase.models.openclip_classifier import OpenClipClassifier
from merge_and_rebase.rebase import registry
from merge_and_rebase.rebase.methods import steer
from scripts.benchmark_refract_cold_inference import (
    ColdInstrument,
    ColdMeter,
    cached_logits,
    move_activations,
    slice_activations,
)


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


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = Visual()

    def encode_image(self, x):
        return self.visual(x)


def test_cached_logits_match_production_live_correction_and_disk_roundtrip(tmp_path):
    torch.manual_seed(4)
    clf = OpenClipClassifier(Model(), None, None)
    clf._zs_text_features = torch.nn.functional.normalize(torch.randn(2, 4), dim=-1)
    images = torch.randn(5, 3)
    projection = torch.randn(3, 4)
    prepared = {
        "stage_2_strategy": "block_ridge",
        "block_granularity": "residual",
        "token_pooling": "mean",
        "correction_fn": lambda acts: 0.02 * acts["blocks"][0] @ projection + 0.03 * acts["global"],
    }
    with torch.no_grad():
        with steer.steer_correction_context(clf, prepared, alpha=0.75):
            live = clf(images)
        capture, final_ids, expected = steer._activation_capture_for_visual(clf.model.visual, "residual", "mean")
        f_b, blocks = steer._target_batch_activations(clf.model.visual, images, capture, final_ids, expected)
        acts = {"global": f_b, "blocks": blocks}
        cached = cached_logits(clf, prepared, acts, alpha=0.75)
        torch.testing.assert_close(cached, live)
        path = tmp_path / "features.pt"
        torch.save(move_activations(acts, "cpu"), path)
        loaded = torch.load(path, map_location="cpu", weights_only=True)
        torch.testing.assert_close(cached_logits(clf, prepared, loaded, alpha=0.75), live)
        torch.testing.assert_close(cached_logits(clf, prepared, slice_activations(acts, 1), alpha=0.75), live[:1])


def test_cold_block_instrumentation_preserves_outputs_and_counts_each_split(monkeypatch):
    torch.manual_seed(8)
    source, target, tuned = Visual(), Visual(), Visual()
    loader = DataLoader(TensorDataset(torch.randn(5, 3), torch.arange(5) % 2), batch_size=3)
    kwargs = dict(
        source_pretrained_visual=source,
        source_finetuned_params=dict(tuned.named_parameters()),
        target_visual=target,
        source_loader=loader,
        target_loader=loader,
        device=torch.device("cpu"),
    )
    reference = steer._collect_linear_split(**kwargs)
    path = Path(steer.__file__)
    module = "merge_and_rebase.rebase.methods.steer"
    meter = ColdMeter(torch, warmup=0)
    meter.current_split = "train"
    transform = ColdInstrument(module)
    tree = transform.visit(ast.parse(path.read_text()))
    monkeypatch.setattr(registry, "register", lambda method: None)
    ns = {"__name__": module, "__package__": module.rpartition(".")[0], "_cost_meter": meter}
    exec(compile(ast.fix_missing_locations(tree), str(path), "exec"), ns)
    actual = ns["_collect_linear_split"](**kwargs)
    report = meter.finish()
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    assert transform.counts["batch:cold_per_block"] == 1
    for block in [0, 1]:
        assert report["cold_operation_totals"][f"cold/train/block_{block}"]["examples_processed"] == 5
        assert report["cold_operation_totals"][f"cold/train/block_{block}"]["calls"] == 2


def test_cold_per_example_cost_is_weighted_by_actual_examples():
    meter = ColdMeter(torch, warmup=0)
    meter.batches = [
        {"name": "op", "size": 2, "host_seconds": 1.0, "events": None},
        {"name": "op", "size": 6, "host_seconds": 3.0, "events": None},
    ]
    total = meter.finish()["cold_operation_totals"]["op"]
    assert total["host_ms_per_example"] == pytest.approx(500.0)
