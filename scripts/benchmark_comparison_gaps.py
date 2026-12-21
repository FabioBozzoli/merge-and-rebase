"""Fill missing zero-shot/LP/KD setup and trained-inference measurements for the final report."""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from scripts.benchmark_costs import InstrumentFinder, Meter, make_config, patch_runtime  # noqa: E402
from scripts.benchmark_vision_components import measure  # noqa: E402


def disable_evaluation_and_capture(meter, cfg, method):
    """Preserve initial head construction; eliminate scoring; retain fitted LP head and KD weights."""
    from merge_and_rebase.eval import utils
    from merge_and_rebase.models.openclip_classifier import OpenClipClassifier

    context, models = {}, []

    def head_without_scoring(*pos, **kwargs):
        clf = kwargs["clf"]
        context.update(kwargs)
        if not clf._zs_text_features.numel():
            clf.build_zeroshot_text_features(
                kwargs["classnames"],
                kwargs["build_cfg_task"],
                cache_dir=str(Path(cfg["logging"]["local_log_dir"]).parent / "text_heads"),
            )
        return float("nan")

    utils.eval_task_top1 = head_without_scoring
    patch_runtime(meter, cfg, method)
    original_build = OpenClipClassifier.build

    def build(build_cfg):
        clf = original_build(build_cfg)
        models.append((build_cfg.model_name, clf))
        return clf

    OpenClipClassifier.build = staticmethod(build)
    if method == "linear_probe":
        from merge_and_rebase.eval import linear_probe, vision_linear_probe

        linear_probe._probe_accuracy = lambda *a, **kw: float("nan")
        original_probe = vision_linear_probe.train_zeroshot_head_probe

        def probe(clf, *pos, **kwargs):
            head = original_probe(clf, *pos, **kwargs)
            clf._comparison_trained_head = head.detach().clone()
            return head

        vision_linear_probe.train_zeroshot_head_probe = probe
    if method == "kd":
        from merge_and_rebase.eval import kd_rebase
        # Scoring is disabled: keep missing metrics as NaN/null, never fabricate accuracy.
        kd_rebase._norm_acc = lambda *pos: float("nan")
    return context, models


def worker(args):
    worker_started = time.perf_counter()
    import torch

    cfg = json.loads(Path(args.config).read_text())
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    torch.set_num_threads(8)
    device = torch.device("cuda:0")
    if not torch.cuda.is_available():
        raise RuntimeError("GPU unavailable")
    torch.cuda.set_device(device)
    meter = Meter(torch, warmup=0, device=str(device))
    finder = InstrumentFinder(meter)
    sys.meta_path.insert(0, finder)
    context, models = {}, []
    result = {
        "task": args.task,
        "method": args.method,
        "seed": args.seed,
        "train_batch": args.train_batch,
        "status": "running",
        "evaluation": False,
        "gpu": torch.cuda.get_device_name(device),
    }
    try:
        with meter.phase("setup_no_eval_ready"):
            if args.method == "zeroshot":
                from dataclasses import replace

                from merge_and_rebase.data.templates import get_templates
                from merge_and_rebase.data.vision_loaders import build_vision_loaders, load_hf_splits
                from merge_and_rebase.eval.datasets.vision8_14_20 import SUITES
                from merge_and_rebase.models.openclip_classifier import OpenClipBuildConfig, OpenClipClassifier

                with meter.phase("model_setup"):
                    cb = OpenClipBuildConfig(
                        model_name=cfg["target_clip_model"],
                        pretrained=cfg["target_clip_pretrained"],
                        device=str(device),
                        dtype="fp32",
                    )
                    target = OpenClipClassifier.build(cb)
                with meter.phase("data_and_text_head_setup"):
                    path, hf_cfg, mapping = SUITES["vision8"].resolver(args.task)
                    hf = load_hf_splits(path, config=hf_cfg, requested_splits=tuple(dict.fromkeys(mapping.values())))
                    loaders = build_vision_loaders(
                        hf_ds=hf,
                        hf_path=path,
                        preprocess=target.preprocess,
                        ft_epochs=1,
                        split_map=mapping,
                        batch_size=16,
                        num_workers=4,
                        pin_memory=True,
                        val_fraction=0.1,
                        seed=0,
                    )
                    target.build_zeroshot_text_features(
                        list(loaders.classnames),
                        replace(cb, prompt_templates=get_templates(args.task)),
                        cache_dir=str(out / "text_heads"),
                    )
            else:
                cfg = make_config(
                    cfg,
                    args.method,
                    args.task,
                    args.seed,
                    argparse.Namespace(
                        device=str(device),
                        dtype="fp32",
                        batch_size=args.train_batch,
                        num_workers=4,
                        shots=10,
                        epochs=50,
                        probe_lr=1e-3,
                        kd_lr=1e-5,
                    ),
                    out,
                    out / "unused_features",
                )
                # Physical KD batch equals the requested training batch (1 or 16).
                cfg.setdefault("kd", {})["micro_batch_size"] = args.train_batch
                path = out / "resolved_config.json"
                path.write_text(json.dumps(cfg, indent=2) + "\n")
                context, models = disable_evaluation_and_capture(meter, cfg, args.method)
                if args.method == "linear_probe":
                    from merge_and_rebase.eval.vision_linear_probe import main
                else:
                    from merge_and_rebase.eval.kd_rebase import main
                sys.argv = ["comparison"] + (["vision"] if args.method == "kd" else []) + ["--config", str(path)]
                main()
                target = [clf for name, clf in models if name == cfg["target_clip_model"]][-1]
                loaders = context["loaders"]
                if args.method == "linear_probe":
                    target._zs_text_features = torch.nn.functional.normalize(target._comparison_trained_head, dim=-1)
            with meter.phase("save_trained_state"):
                state = {
                    "head": target._zs_text_features.detach().cpu(),
                    "model": cfg["target_clip_model"],
                    "pretrained": cfg["target_clip_pretrained"],
                    "method": args.method,
                }
                if args.method == "kd":
                    state["visual_state"] = {k: v.detach().cpu() for k, v in target.model.visual.state_dict().items()}
                torch.save(state, out / "trained_state.pt")
            for _, clf in models:
                if clf is not target:
                    clf.cpu()
            gc.collect()
            torch.cuda.empty_cache()
        result["setup_worker_wall_seconds"] = time.perf_counter() - worker_started
        target.eval()
        indices = torch.randperm(len(loaders.test.dataset), generator=torch.Generator().manual_seed(args.seed))[
            :256
        ].tolist()
        bank = torch.stack([loaders.test.dataset[i][0] for i in indices])
        result["inference"] = {}
        with torch.no_grad():
            for size in [1, 256]:
                images = bank[:size].to(device)
                with meter.phase(f"inference/batch{size}"):
                    timing = measure(lambda images=images: target(images).argmax(-1), device, 5, 10, size)
                result["inference"][str(size)] = timing
        result.update(
            status="success",
            inference_test_indices=indices,
            trained_state_bytes=(out / "trained_state.pt").stat().st_size,
        )
    except Exception as exc:
        result.update(status="error", error={"type": type(exc).__name__, "message": str(exc)})
        raise
    finally:
        result["metrics"] = meter.finish()
        (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")


def run(args):
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    for seed in [33, 42, 54]:
        for method, batch in [("zeroshot", 16), ("linear_probe", 1), ("linear_probe", 16), ("kd", 1), ("kd", 16)]:
            name = f"{method}_b{batch}_seed{seed}"
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                "--task",
                args.task,
                "--config",
                args.config,
                "--method",
                method,
                "--train-batch",
                str(batch),
                "--seed",
                str(seed),
                "--output",
                str(out / name),
            ]
            print(name, flush=True)
            start = time.perf_counter()
            with (out / (name + ".log")).open("w") as log:
                subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
            wall = time.perf_counter() - start
            p = out / name / "result.json"
            doc = json.loads(p.read_text())
            doc["process_wall_seconds_including_inference"] = wall
            p.write_text(json.dumps(doc, indent=2) + "\n")
    # REFRACT extraction batch 1 versus 256; identical joint ridge support in both.
    for batch in [1, 256]:
        command = [
            sys.executable,
            str(ROOT / "scripts/benchmark_refract_job.py"),
            "--config",
            args.config,
            "--task",
            args.task,
            "--extraction-batch",
            str(batch),
            "--profile-memory",
            "--output",
            str(out / f"refract_setup_b{batch}"),
        ]
        subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--task", choices=["DTD", "SVHN"], required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--worker", action="store_true")
    p.add_argument("--method", choices=["zeroshot", "linear_probe", "kd"])
    p.add_argument("--train-batch", type=int, default=16)
    p.add_argument("--seed", type=int, default=33)
    args = p.parse_args()
    (worker if args.worker else run)(args)
