from copy import deepcopy
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader, TensorDataset

from merge_and_rebase.eval import linear_probe, utils
from merge_and_rebase.models.openclip_classifier import OpenClipClassifier
from scripts.benchmark_comparison_gaps import disable_evaluation_and_capture
from scripts.benchmark_costs import Meter


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = torch.nn.Linear(3, 4)

    def encode_image(self, x):
        return self.visual(x)


def test_capture_retains_trained_lp_head_and_disables_scoring(tmp_path, monkeypatch):
    from merge_and_rebase.eval import vision_linear_probe

    # Register originals for restoration after runtime wrappers replace these globals.
    monkeypatch.setattr(utils, "eval_task_top1", utils.eval_task_top1)
    monkeypatch.setattr(OpenClipClassifier, "build", staticmethod(OpenClipClassifier.build))
    monkeypatch.setattr(
        OpenClipClassifier, "build_zeroshot_text_features", OpenClipClassifier.build_zeroshot_text_features
    )
    monkeypatch.setattr(linear_probe, "_probe_accuracy", linear_probe._probe_accuracy)
    monkeypatch.setattr(vision_linear_probe, "train_zeroshot_head_probe", vision_linear_probe.train_zeroshot_head_probe)
    monkeypatch.setattr(vision_linear_probe, "build_grad_dataloader", vision_linear_probe.build_grad_dataloader)
    torch.manual_seed(5)
    clf = OpenClipClassifier(Model(), None, None)
    clf._zs_text_features = torch.nn.functional.normalize(torch.randn(2, 4), dim=-1)
    original_head = clf._zs_text_features.clone()
    loader = DataLoader(TensorDataset(torch.randn(6, 3), torch.arange(6) % 2), batch_size=2)
    reference = linear_probe.train_zeroshot_head_probe(deepcopy(clf), loader, device="cpu", steps=2, lr=0.01)
    cfg = {
        "tasks": "DTD",
        "seed": 33,
        "batch_size": 2,
        "num_workers": 0,
        "linear_probe_shots_per_class": 1,
        "logging": {"local_log_dir": str(tmp_path / "logs")},
    }
    meter = Meter(torch, device="cpu")
    context, _ = disable_evaluation_and_capture(meter, cfg, "linear_probe")
    vision_linear_probe.train_zeroshot_head_probe(
        clf, loader, device="cpu", steps=2, lr=0.01, eval_loaders={"val": loader}
    )
    torch.testing.assert_close(clf._comparison_trained_head, reference)
    torch.testing.assert_close(clf._zs_text_features, original_head)
    utils.eval_task_top1(clf=clf, loaders=SimpleNamespace(test=loader), classnames=["a", "b"], build_cfg_task=None)
    assert context["clf"] is clf
    meter.finish()


def test_ridge_memory_profile_is_separate_and_restores_solver():
    from merge_and_rebase.rebase.methods import steer
    from scripts.profile_refract_memory import profile_ridges

    torch.manual_seed(9)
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
    records = profile_ridges(data, torch.randn(2, 4), torch.randn(2, 4), params)
    assert steer._ridge is original
    assert len(records) == 6
    assert [r["block_id"] for r in records] == [0, 1, 0, 1, 0, 1]
    assert all(r["peak_rss_bytes"] >= r["baseline_rss_bytes"] for r in records)
    assert all(r["input_and_output_tensor_bytes"] > 0 for r in records)


def test_kd_without_scoring_preserves_trained_target_for_inference(tmp_path, monkeypatch):
    import json

    from merge_and_rebase.data import vision_loaders
    from merge_and_rebase.eval import kd_rebase

    class Dataset(TensorDataset):
        def __init__(self):
            super().__init__(torch.randn(6, 3), torch.tensor([0, 0, 0, 1, 1, 1]))
            self.split = {"label": self.tensors[1].tolist()}
            self.label_key = "label"

        def _map_label(self, value):
            return value

    dataset = Dataset()
    loader = DataLoader(dataset, batch_size=2)
    loaders = SimpleNamespace(train=loader, val=loader, test=loader, classnames=["a", "b"])

    def build(cfg):
        torch.manual_seed(10 if cfg.model_name == "source" else 11)
        clf = OpenClipClassifier(Model(), None, None)
        clf._zs_text_features = torch.eye(2, 4)
        return clf

    monkeypatch.setattr(OpenClipClassifier, "build", staticmethod(build))
    monkeypatch.setattr(OpenClipClassifier, "build_zeroshot_text_features", lambda *a, **kw: None)
    monkeypatch.setattr(vision_loaders, "load_hf_splits", lambda *a, **kw: None)
    monkeypatch.setattr(vision_loaders, "build_vision_loaders", lambda **kw: loaders)
    monkeypatch.setattr(kd_rebase, "_load_finetuned_source_vision", lambda source, *a: deepcopy(source))
    monkeypatch.setattr(kd_rebase, "_norm_acc", kd_rebase._norm_acc)
    monkeypatch.setattr(utils, "eval_task_top1", utils.eval_task_top1)
    checkpoint = tmp_path / "teacher.pt"
    torch.save({}, checkpoint)
    cfg = {
        "source_clip_model": "source",
        "source_clip_pretrained": "stub",
        "target_clip_model": "target",
        "target_clip_pretrained": "stub",
        "tasks": "DTD",
        "device": "cpu",
        "batch_size": 2,
        "num_workers": 0,
        "tuned_ckpts": {"DTD": str(checkpoint)},
        "kd": {"few_shot": 1, "epochs": 2, "batch_size": 2, "micro_batch_size": 2, "seed": 33},
        "logging": {"use_wandb": False, "local_log_dir": str(tmp_path / "logs")},
    }
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps(cfg))
    reference = build(SimpleNamespace(model_name="target")).model.visual.weight.detach().clone()
    meter = Meter(torch, device="cpu")
    context, models = disable_evaluation_and_capture(meter, cfg, "kd")
    kd_rebase.main(["vision", "--config", str(path)])
    target = [clf for name, clf in models if name == "target"][0]
    assert not torch.equal(target.model.visual.weight, reference)
    assert context["clf"] is target
    assert target(torch.randn(2, 3)).shape == (2, 2)
    meter.finish()
