"""Measure production REFRACT from a new cache and live/cached-feature inference."""

from __future__ import annotations

import argparse
import ast
import gc
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from scripts.benchmark_costs import Instrument, InstrumentFinder, InstrumentLoader, Meter  # noqa: E402
from scripts.benchmark_vision_components import choose_batch, measure  # noqa: E402


class ColdMeter(Meter):
    current_split = "unknown"

    def finish(self):
        result = super().finish()
        totals = {}
        for batch in self.batches:
            name = batch["name"]
            row = totals.setdefault(
                name, {"calls": 0, "examples_processed": 0, "host_seconds": 0.0, "cuda_stream_seconds": 0.0}
            )
            row["calls"] += 1
            row["examples_processed"] += batch["size"]
            row["host_seconds"] += batch["host_seconds"]
            if batch["events"]:
                row["cuda_stream_seconds"] += batch["events"][0].elapsed_time(batch["events"][1]) / 1000
        for row in totals.values():
            row["host_ms_per_example"] = row["host_seconds"] * 1000 / row["examples_processed"]
            row["cuda_stream_ms_per_example"] = row["cuda_stream_seconds"] * 1000 / row["examples_processed"]
        result["cold_operation_totals"] = totals
        return result


class ColdInstrument(Instrument):
    def visit_Assign(self, node):
        if self.function == "_collect_linear_split" and any(
            isinstance(t, ast.Name) and t.id == "block_out" for t in node.targets
        ):
            return node  # Time the entire block iteration, including masks and CPU output copy.
        return super().visit_Assign(node)

    def visit_For(self, node):
        if (
            self.function == "_collect_linear_split"
            and isinstance(node.target, ast.Name)
            and node.target.id == "block_id"
            and any(isinstance(n, ast.Name) and n.id == "num_a_blocks" for n in ast.walk(node.iter))
        ):
            node = self.generic_visit(node)
            wrapper = ast.parse(
                "with _cost_meter.batch(f'cold/{_cost_meter.current_split}/block_{block_id}', len(x_a)):\n    pass"
            ).body[0]
            wrapper.body = node.body
            node.body = [wrapper]
            self.counts["batch:cold_per_block"] += 1
            return node
        return super().visit_For(node)


class ColdLoader(InstrumentLoader):
    def exec_module(self, module):
        transform = ColdInstrument(self.name)
        tree = transform.visit(ast.parse(self.get_source(self.name), filename=self.path))
        module._cost_meter = self.meter
        self.counts[self.name] = dict(transform.counts)
        exec(compile(ast.fix_missing_locations(tree), self.path, "exec"), module.__dict__)


class ColdFinder(InstrumentFinder):
    def find_spec(self, fullname, path=None, target=None):
        spec = super().find_spec(fullname, path, target)
        if spec is not None:
            loader = ColdLoader(fullname, spec.origin)
            loader.meter, loader.counts = self.meter, self.counts
            spec.loader = loader
        return spec


def cached_logits(clf, prepared, activations, alpha=1.0):
    """Same normalized feature correction and fixed classification head as live inference."""
    from merge_and_rebase.models.openclip_classifier import normalize_features, zero_shot_logits_from_features
    from merge_and_rebase.rebase.methods.steer import _STEER_SINGLETON

    base = activations["global"]
    correction = _STEER_SINGLETON.apply_correction(prepared, activations=activations, alpha=alpha)
    corrected = base + correction.to(device=base.device, dtype=base.dtype)
    features = normalize_features(corrected) if clf.normalize else corrected
    return zero_shot_logits_from_features(clf, features, normalize_image_features=False)


def slice_activations(activations, n):
    return {
        "global": activations["global"][:n],
        "blocks": {key: value[:n] for key, value in activations["blocks"].items()},
    }


def move_activations(activations, device):
    return {
        "global": activations["global"].to(device),
        "blocks": {key: value.to(device) for key, value in activations["blocks"].items()},
    }


def worker(args):
    import time

    import torch

    config = json.loads(Path(args.config).read_text())
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    cache = out / "fresh_feature_cache"
    cache.mkdir(exist_ok=False)
    if any(cache.iterdir()):
        raise RuntimeError("Cold experiment requires an empty cache")
    device = torch.device("cuda:0")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    torch.cuda.set_device(device)
    torch.set_num_threads(8)
    torch.manual_seed(args.seed)
    meter = ColdMeter(torch, warmup=0, device=str(device))
    finder = ColdFinder(meter)
    sys.meta_path.insert(0, finder)
    # Import after installing the loader: extractors are instrumented in memory.
    from merge_and_rebase.data.templates import get_templates
    from merge_and_rebase.data.vision_loaders import build_vision_loaders, load_hf_splits
    from merge_and_rebase.eval.datasets.vision8_14_20 import SUITES
    from merge_and_rebase.eval.kd_rebase import _load_finetuned_source_vision
    from merge_and_rebase.models.openclip_classifier import OpenClipBuildConfig, OpenClipClassifier
    from merge_and_rebase.rebase.methods import steer

    original_split = steer._load_or_compute_split
    split_counts = {}

    def split(**kwargs):
        old = meter.current_split
        meter.current_split = kwargs["split"]
        try:
            with meter.phase("split/" + kwargs["split"]):
                value = original_split(**kwargs)
            split_counts[kwargs["split"]] = len(value["y_A"])
            return value
        finally:
            meter.current_split = old

    steer._load_or_compute_split = split
    result = {
        "task": args.task,
        "seed": args.seed,
        "source": config["source_clip_model"],
        "target": config["target_clip_model"],
        "status": "running",
        "cold_definition": "Empty feature cache plus force_recompute_features=True; HF weights/dataset caches may exist.",
    }
    try:
        with meter.phase("cold_ready_end_to_end"):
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
                path, hf_config, split_map = SUITES["vision8"].resolver(args.task)
                hf = load_hf_splits(path, config=hf_config, requested_splits=tuple(dict.fromkeys(split_map.values())))

                def loaders(preprocess):
                    return build_vision_loaders(
                        hf_ds=hf,
                        hf_path=path,
                        preprocess=preprocess,
                        ft_epochs=1,
                        split_map=split_map,
                        batch_size=args.extraction_batch,
                        num_workers=4,
                        pin_memory=True,
                        val_fraction=0.1,
                        seed=0,
                    )

                la, lb = loaders(source.preprocess), loaders(target.preprocess)
                ca = replace(ca, prompt_templates=get_templates(args.task))
                cb = replace(cb, prompt_templates=get_templates(args.task))
            params = dict(config["method_params"])
            params.update(
                feature_cache_dir=str(cache),
                force_recompute_features=True,
                few_shot=10,
                seed=args.seed,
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
            with meter.phase("release_source"):
                source.cpu()
                tuned.cpu()
                gc.collect()
                torch.cuda.empty_cache()
        result.update(
            split_examples=split_counts,
            extraction_batch_size=args.extraction_batch,
            feature_cache_bytes=sum(p.stat().st_size for p in cache.rglob("*") if p.is_file()),
            alpha=float(config.get("alpha", 1.0)),
            diagnostics=prepared.get("diagnostics"),
            instrumentation=finder.counts,
        )
        if not split_counts or not finder.counts.get("merge_and_rebase.rebase.methods.steer", {}).get(
            "batch:cold_per_block"
        ):
            raise RuntimeError("No instrumented cold extraction recorded")
        # Inference only uses target + learned correction tensors.
        candidates = [32, 64, 128, 256]
        indices = torch.randperm(len(lb.test.dataset), generator=torch.Generator().manual_seed(args.seed))[
            : max(candidates)
        ].tolist()
        bank = torch.stack([lb.test.dataset[i][0] for i in indices])
        target.eval()

        @torch.no_grad()
        def probe(size):
            with steer.steer_correction_context(target, prepared, alpha=result["alpha"]):
                return target(bank[:size].to(device)).argmax(-1)

        batch, attempts = choose_batch(candidates, probe, device)
        images = bank[:batch].to(device)
        result.update(
            inference_batch_size=batch,
            inference_batch_search=attempts,
            inference_test_indices=indices[:batch],
            gpu=torch.cuda.get_device_name(device),
            torch=torch.__version__,
            warmup=args.warmup,
            repeats=args.repeats,
        )
        result["inference"] = {}
        for n in (1, batch):
            x = images[:n]
            key = "batch1" if n == 1 else "large_batch"
            with torch.no_grad():
                result["inference"][key] = {}
                entry = result["inference"][key]
                with meter.phase("inference_baseline/" + key):
                    entry["target_only"] = measure(
                        lambda x=x: target(x).argmax(-1), device, args.warmup, args.repeats, n
                    )
                with steer.steer_correction_context(target, prepared, alpha=result["alpha"]):
                    with meter.phase("inference_live/" + key):
                        entry["live_features_and_refract"] = measure(
                            lambda x=x: target(x).argmax(-1), device, args.warmup, args.repeats, n
                        )
                    live_logits = target(x)
                capture, final_ids, expected = steer._activation_capture_for_visual(
                    target.model.visual, "residual", "mean"
                )
                torch.cuda.synchronize(device)
                cache_start = time.perf_counter()
                f_b, blocks = steer._target_batch_activations(target.model.visual, x, capture, final_ids, expected)
                torch.cuda.synchronize(device)
                entry["inference_cache_build_gpu_seconds"] = time.perf_counter() - cache_start
                activations = {"global": f_b, "blocks": blocks}
                cached = cached_logits(target, prepared, activations, result["alpha"])
                torch.testing.assert_close(cached, live_logits, rtol=1e-4, atol=1e-4)
                entry["cached_live_max_abs_logit_error"] = float((cached - live_logits).abs().max())
                with meter.phase("inference_cached_gpu/" + key):
                    entry["cached_features_gpu"] = measure(
                        lambda activations=activations: cached_logits(
                            target, prepared, activations, result["alpha"]
                        ).argmax(-1),
                        device,
                        args.warmup,
                        args.repeats,
                        n,
                    )
                disk_path = out / ("inference_features_" + key + ".pt")
                cache_start = time.perf_counter()
                torch.save(move_activations(activations, "cpu"), disk_path)
                entry["inference_cache_cpu_copy_and_save_seconds"] = time.perf_counter() - cache_start
                entry["cached_feature_file_bytes"] = disk_path.stat().st_size

                def from_disk(disk_path=disk_path):
                    loaded = torch.load(disk_path, map_location="cpu", weights_only=True)
                    return cached_logits(target, prepared, move_activations(loaded, device), result["alpha"]).argmax(-1)

                with meter.phase("inference_cached_disk/" + key):
                    entry["cached_features_disk_to_gpu"] = measure(from_disk, device, args.warmup, args.repeats, n)
        result["status"] = "success"
    except Exception as exc:
        result.update(status="error", error={"type": type(exc).__name__, "message": str(exc)})
        raise
    finally:
        result["timings"] = meter.finish()
        result["inference_cache_note"] = (
            "GPU cache excludes lookup/I/O. Disk cache includes torch.load + H2D; repeated reads use warm OS page cache. Cache construction/storage measured in cold preparation or separately, not charged on each cached request."
        )
        (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")


def run(args):
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=False)
    # Two fresh-process full jobs per seed, with test extraction and all evaluation disabled.
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/benchmark_refract_job.py"),
            "--config",
            args.config,
            "--task",
            args.task,
            "--output",
            str(root / "complete_job_without_eval"),
        ],
        cwd=ROOT,
        check=True,
    )
    for seed in (33, 42, 54):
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
            "--extraction-batch",
            str(args.extraction_batch),
            "--warmup",
            str(args.warmup),
            "--repeats",
            str(args.repeats),
            "--output",
            str(root / f"seed{seed}"),
        ]
        print(args.task, "cold preparation and live/cached inference, seed", seed, flush=True)
        with (root / f"seed{seed}.log").open("w") as f:
            subprocess.run(command, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--task", choices=["DTD", "SVHN"], required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--worker", action="store_true")
    p.add_argument("--seed", type=int, default=33)
    p.add_argument("--extraction-batch", type=int, default=256)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--repeats", type=int, default=10)
    args = p.parse_args()
    (worker if args.worker else run)(args)
