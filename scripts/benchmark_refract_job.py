"""Fresh-process full REFRACT jobs, cold/cached features, with all evaluation disabled."""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from scripts.benchmark_refract_cold_inference import ColdFinder, ColdMeter  # noqa: E402


def worker(args):
    worker_started = time.perf_counter()
    import torch

    config = json.loads(Path(args.config).read_text())
    out, cache = Path(args.output), Path(args.cache)
    out.mkdir(parents=True, exist_ok=False)
    if args.mode == "cold":
        cache.mkdir(parents=True, exist_ok=False)
    elif not cache.is_dir() or not list(cache.rglob("features_A.pt")):
        raise RuntimeError("Cached job requires the completed cold feature cache")
    device = torch.device("cuda:0")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    torch.cuda.set_device(device)
    torch.set_num_threads(8)
    torch.manual_seed(args.seed)
    meter = ColdMeter(torch, warmup=0, device=str(device))
    finder = ColdFinder(meter)
    sys.meta_path.insert(0, finder)
    from merge_and_rebase.data.templates import get_templates
    from merge_and_rebase.data.vision_loaders import build_vision_loaders, load_hf_splits
    from merge_and_rebase.eval.datasets.vision8_14_20 import SUITES
    from merge_and_rebase.eval.kd_rebase import _load_finetuned_source_vision
    from merge_and_rebase.models.openclip_classifier import OpenClipBuildConfig, OpenClipClassifier
    from merge_and_rebase.rebase.methods import steer

    original_text = OpenClipClassifier.build_zeroshot_text_features

    def text_features(self, *pos, **kwargs):
        kwargs["cache_dir"] = str(cache / "text_heads")
        return original_text(self, *pos, **kwargs)

    OpenClipClassifier.build_zeroshot_text_features = text_features
    splits = {}
    original_split = steer._load_or_compute_split

    def split(**kwargs):
        if kwargs["split"] == "test":
            raise AssertionError("Full-job no-eval benchmark must not extract/read test features")
        previous = meter.current_split
        meter.current_split = kwargs["split"]
        try:
            value = original_split(**kwargs)
            splits[kwargs["split"]] = len(value["y_A"])
            return value
        finally:
            meter.current_split = previous

    steer._load_or_compute_split = split

    def forbidden_accuracy(*pos, **kwargs):
        raise AssertionError("Evaluation is forbidden in this benchmark")

    steer._accuracy = forbidden_accuracy
    result = {
        "task": args.task,
        "seed": args.seed,
        "mode": args.mode,
        "status": "running",
        "evaluation_enabled": False,
        "feature_cache": str(cache),
        "gpu": torch.cuda.get_device_name(device),
    }
    try:
        with meter.phase("job_no_eval_ready"):
            with meter.phase("model_setup"):
                ca = OpenClipBuildConfig(
                    model_name=config["source_clip_model"],
                    pretrained=config["source_clip_pretrained"],
                    device=str(device),
                    dtype="fp32",
                )
                cb = OpenClipBuildConfig(
                    model_name=config["target_clip_model"],
                    pretrained=config["target_clip_pretrained"],
                    device=str(device),
                    dtype="fp32",
                )
                source, target = OpenClipClassifier.build(ca), OpenClipClassifier.build(cb)
                tuned = _load_finetuned_source_vision(source, config["tuned_ckpts"][args.task], args.task)
            with meter.phase("data_setup"):
                path, hf_config, mapping = SUITES["vision8"].resolver(args.task)
                hf = load_hf_splits(path, config=hf_config, requested_splits=tuple(dict.fromkeys(mapping.values())))

                def loaders(preprocess):
                    return build_vision_loaders(
                        hf_ds=hf,
                        hf_path=path,
                        preprocess=preprocess,
                        ft_epochs=1,
                        split_map=mapping,
                        batch_size=args.extraction_batch,
                        num_workers=4,
                        pin_memory=True,
                        val_fraction=0.1,
                        seed=0,
                    )

                la, lb = loaders(source.preprocess), loaders(target.preprocess)
                ca, cb = (
                    replace(ca, prompt_templates=get_templates(args.task)),
                    replace(cb, prompt_templates=get_templates(args.task)),
                )
            params = dict(config["method_params"])
            params.update(
                feature_cache_dir=str(cache),
                force_recompute_features=args.mode == "cold",
                few_shot=10,
                seed=args.seed,
                evaluation_enabled=False,
                target_blocks_cache_dir=None,
                block_ridge_diagnostics=False,
            )
            prepared = steer.SteerRebase().prepare(
                clf_source=tuned,
                clf_source_pretrained=source,
                clf_target=target,
                source_loaders=la,
                target_loaders=lb,
                classnames=list(la.classnames),
                task=args.task,
                source_build_cfg_task=ca,
                build_cfg_task=cb,
                device=str(device),
                source_tag=ca.model_name + "_" + ca.pretrained,
                target_tag=cb.model_name + "_" + cb.pretrained,
                **params,
            )
            with meter.phase("save_inference_state"):
                coefficients = prepared["correction_fn"].__kwdefaults__["_coefficients"]
                state = {
                    "coefficients": [c.detach().cpu() for c in coefficients],
                    "text_head": target._zs_text_features.detach().cpu(),
                    "source_model": ca.model_name,
                    "source_pretrained": ca.pretrained,
                    "target_model": cb.model_name,
                    "target_pretrained": cb.pretrained,
                    "method_params": params,
                    "classnames": list(la.classnames),
                    "alpha": float(config.get("alpha", 1.0)),
                    "logit_scale": float(target.logit_scale),
                    "normalize": target.normalize,
                }
                torch.save(state, out / "inference_state.pt")
                result["inference_state_bytes"] = (out / "inference_state.pt").stat().st_size
                result["coefficient_shapes"] = [list(c.shape) for c in coefficients]
            with meter.phase("release_source_and_install_correction"):
                source.cpu()
                tuned.cpu()
                gc.collect()
                torch.cuda.empty_cache()
                with steer.steer_correction_context(target, prepared, alpha=float(config.get("alpha", 1.0))):
                    # Method is ready for inference: no image is evaluated in this job.
                    assert target._zs_text_features.numel() > 0
        result["setup_worker_wall_seconds"] = time.perf_counter() - worker_started
        profile_start = time.perf_counter()
        if args.profile_memory and args.mode == "cold":
            from scripts.profile_refract_memory import profile_after_setup

            result["memory_profile"] = profile_after_setup(
                source, tuned, target, la, params, cache, args.extraction_batch, args.seed, device
            )
        result["profiling_wall_seconds"] = time.perf_counter() - profile_start
        result.update(
            status="success",
            split_examples=splits,
            feature_cache_bytes=sum(p.stat().st_size for p in cache.rglob("*") if p.is_file()),
        )
    except Exception as exc:
        result.update(status="error", error={"type": type(exc).__name__, "message": str(exc)})
        raise
    finally:
        result["timings"] = meter.finish()
        result["instrumentation"] = finder.counts
        (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    calls = result["timings"]["phases"].get("extraction", {}).get("calls", 0)
    if args.mode == "cold" and not calls:
        raise RuntimeError("Cold job did not extract features")
    if args.mode == "cached" and calls:
        raise RuntimeError("Cached job unexpectedly extracted features")


def run(args):
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    import shutil

    protocol = out / "protocol"
    protocol.mkdir()
    for source_file, name in [
        (Path(__file__), "benchmark_refract_job.py"),
        (ROOT / "src/merge_and_rebase/rebase/methods/steer.py", "steer.py"),
        (Path(args.config), "config.json"),
    ]:
        shutil.copy2(source_file, protocol / name)
    rows = []
    for seed in [33, 42, 54]:
        cache = out / "feature_caches" / f"seed{seed}"
        for mode in ["cold", "cached"]:
            run_dir = out / "jobs" / f"seed{seed}_{mode}"
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                "--config",
                args.config,
                "--task",
                args.task,
                "--seed",
                str(seed),
                "--mode",
                mode,
                "--extraction-batch",
                str(args.extraction_batch),
                "--cache",
                str(cache),
                "--output",
                str(run_dir),
            ]
            if args.profile_memory:
                command.append("--profile-memory")
            print(args.task, seed, mode, "full job excluding evaluation", flush=True)
            start = time.perf_counter()
            with (out / f"seed{seed}_{mode}.log").open("w") as f:
                subprocess.run(command, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, check=True)
            wall = time.perf_counter() - start
            doc = json.loads((run_dir / "result.json").read_text())
            phases = doc["timings"]["phases"]
            rows.append(
                {
                    "task": args.task,
                    "seed": seed,
                    "mode": mode,
                    "process_wall_seconds": wall - doc.get("profiling_wall_seconds", 0.0),
                    "process_wall_seconds_including_profiling": wall,
                    "ready_seconds": phases["job_no_eval_ready"]["inclusive_seconds"],
                    "prepare_seconds": phases["refract_prepare"]["inclusive_seconds"],
                    "extraction_seconds": phases.get("extraction", {}).get("inclusive_seconds", 0.0),
                    "save_seconds": phases["save_inference_state"]["inclusive_seconds"],
                    "evaluation_seconds": 0.0,
                }
            )
            (out / "runs.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--task", choices=["DTD", "SVHN"], required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--worker", action="store_true")
    p.add_argument("--seed", type=int, default=33)
    p.add_argument("--mode", choices=["cold", "cached"])
    p.add_argument("--cache")
    p.add_argument("--extraction-batch", type=int, default=256)
    p.add_argument("--profile-memory", action="store_true")
    args = p.parse_args()
    (worker if args.worker else run)(args)
