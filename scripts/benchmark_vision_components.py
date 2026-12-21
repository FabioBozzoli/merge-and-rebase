"""Real-image source/block/ridge microbenchmarks; LP/KD use the cost runner in fresh processes."""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def distribution(values):
    return {
        "n": len(values),
        "mean": statistics.mean(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "samples": values,
    }


def sync(device):
    if device.type == "cuda":
        import torch

        torch.cuda.synchronize(device)


def measure(operation, device, warmup, repeats, n_examples):
    """Resident inputs; synchronized wall time, output transfer/checks excluded."""
    for _ in range(warmup):
        result = operation()
        sync(device)
        del result
    seconds = []
    for _ in range(repeats):
        sync(device)
        start = time.perf_counter()
        result = operation()
        sync(device)
        seconds.append(time.perf_counter() - start)
        del result
    return {
        "batch_size": n_examples,
        "batch_seconds": distribution(seconds),
        "ms_per_example": distribution([1000 * t / n_examples for t in seconds]),
    }


class SourceResiduals:
    def __init__(self, source, tuned):
        from merge_and_rebase.rebase.methods.steer import _parameter_blocks_for_visual
        from merge_and_rebase.utils.linearization import LinearizedModule

        self.block_ids, self.n_blocks = _parameter_blocks_for_visual(source, "residual")
        self.linmod = LinearizedModule.from_module(source, copy_module=False)
        self.names = self.linmod.param_names
        self.theta0 = dict(zip(self.names, self.linmod.theta0, strict=True))
        self.params = {n: p.detach() for n, p in tuned.named_parameters()}
        self.source = source

    def baseline(self, images):
        from merge_and_rebase.rebase.methods.steer import _l2_normalize

        return _l2_normalize(self.source(images))

    def block(self, images, f0, block_id):
        from merge_and_rebase.rebase.methods.steer import _l2_normalize

        masked = {
            name: self.params[name] if group == block_id else self.theta0[name]
            for name, group in zip(self.names, self.block_ids, strict=True)
        }
        return self.linmod.forward(current_params=masked, args=(images,), output_transform=_l2_normalize) - f0

    def full(self, images, f0):
        from merge_and_rebase.rebase.methods.steer import _l2_normalize

        return self.linmod.forward(current_params=self.params, args=(images,), output_transform=_l2_normalize) - f0


def choose_batch(candidates, operation, device, memory_fraction=0.85):
    """Probe actual source JVP + target capture; preserve headroom, record rejected/OOM sizes."""
    import torch

    selected, attempts = None, []
    for size in candidates:
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        try:
            result = operation(size)
            sync(device)
            del result
            peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
            capacity = torch.cuda.get_device_properties(device).total_memory if device.type == "cuda" else 1
            accepted = peak <= capacity * memory_fraction
            attempts.append({"batch_size": size, "peak_allocated_bytes": peak, "accepted": accepted})
            if not accepted:
                break
            selected = size
        except torch.cuda.OutOfMemoryError:
            attempts.append({"batch_size": size, "accepted": False, "oom": True})
            break
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if selected is None:
        raise RuntimeError(f"No batch fits with memory headroom: {attempts}")
    return selected, attempts


def fit_ridges(data, w_a, w_b, params, warmup, repeats):
    """Real production ridge chain on CPU float64; time each solver independently."""
    import torch

    from merge_and_rebase.rebase.methods import steer

    f_a, delta_a, f_b, blocks_a = [data[k].double() for k in ("features_A", "delta_A", "features_B", "delta_A_blocks")]
    selected = torch.arange(len(f_a))
    logit_map, _, _ = steer._stage1_projection(
        f_a=f_a,
        delta_a=delta_a,
        w_a=w_a.double(),
        f_b=f_b,
        w_b=w_b.double(),
        selected=selected,
        regularization=params["stage1_lambda"],
    )
    targets = blocks_a @ logit_map.T @ torch.linalg.pinv(w_b.double()).T
    n_blocks = blocks_a.shape[1]
    target_blocks = {b: x.double() for b, x in data["features_B_blocks"].items()}
    last = len(target_blocks) - 1
    grouped = steer._BLOCK_GROUP_STRATEGIES[params["block_group_strategy"]](
        {b: target_blocks[b] for b in range(last)}, n_blocks - 1
    )
    grouped[n_blocks - 1] = target_blocks[last]
    original = steer._ridge
    records, total = [], []
    active, block_id = False, 0

    def timed_ridge(x, y, regularization):
        nonlocal block_id
        start = time.perf_counter()
        coefficient = original(x, y, regularization)
        elapsed = time.perf_counter() - start
        if active:
            records.append(
                {
                    "block_id": block_id,
                    "seconds": elapsed,
                    "n_examples": x.shape[0],
                    "input_dim": x.shape[1],
                    "output_dim": y.shape[1],
                    "effective_lambda": regularization,
                    "dtype": str(x.dtype),
                    "device": str(x.device),
                }
            )
        block_id += 1
        return coefficient

    steer._ridge = timed_ridge
    try:
        for iteration in range(warmup + repeats):
            active, block_id = iteration >= warmup, 0
            start = time.perf_counter()
            coefficients = steer._fit_block_ridge(
                grouped,
                targets,
                selected=selected,
                regularization=params["ridge_lambda"],
                mode=params["block_ridge_mode"],
                rho=params["rho"],
                regularization_scaling=params.get("block_ridge_lambda_scaling", "none"),
            )
            elapsed = time.perf_counter() - start
            if active:
                total.append(elapsed)
            if any(not torch.isfinite(c).all() for c in coefficients):
                raise RuntimeError("Nonfinite ridge coefficients")
    finally:
        steer._ridge = original
    per_block = []
    for block in range(n_blocks):
        subset = [r for r in records if r["block_id"] == block]
        per_block.append(
            {
                **{k: v for k, v in subset[0].items() if k != "seconds"},
                "milliseconds": distribution([1000 * r["seconds"] for r in subset]),
            }
        )
    return {"per_ridge": per_block, "chain_seconds": distribution(total), "raw": records}


def component_worker(args):
    from dataclasses import replace

    import torch
    from torch.utils.data import DataLoader, Subset

    from merge_and_rebase.data.templates import get_templates
    from merge_and_rebase.data.vision_loaders import build_vision_loaders, load_hf_splits
    from merge_and_rebase.eval.datasets.vision8_14_20 import SUITES
    from merge_and_rebase.eval.kd_rebase import _load_finetuned_source_vision, _vision_support_indices
    from merge_and_rebase.models.openclip_classifier import OpenClipBuildConfig, OpenClipClassifier
    from merge_and_rebase.rebase.methods import steer

    config = json.loads(Path(args.config).read_text())
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda:0")
    if not torch.cuda.is_available():
        raise RuntimeError("GPU component worker requires CUDA")
    torch.cuda.set_device(device)
    torch.set_num_threads(8)
    torch.manual_seed(args.seed)
    source_cfg = OpenClipBuildConfig(
        model_name=config["source_clip_model"],
        pretrained=config["source_clip_pretrained"],
        device=str(device),
        dtype="fp32",
    )
    target_cfg = OpenClipBuildConfig(
        model_name=config["target_clip_model"],
        pretrained=config["target_clip_pretrained"],
        device=str(device),
        dtype="fp32",
    )
    source, target = OpenClipClassifier.build(source_cfg), OpenClipClassifier.build(target_cfg)
    tuned = _load_finetuned_source_vision(source, config["tuned_ckpts"][args.task], args.task)
    path, hf_config, split_map = SUITES["vision8"].resolver(args.task)
    hf = load_hf_splits(path, config=hf_config, requested_splits=tuple(dict.fromkeys(split_map.values())))

    def loaders(preprocess):
        return build_vision_loaders(
            hf_ds=hf,
            hf_path=path,
            preprocess=preprocess,
            ft_epochs=1,
            split_map=split_map,
            batch_size=16,
            num_workers=0,
            pin_memory=True,
            val_fraction=0.1,
            seed=0,
        )

    a, b = loaders(source.preprocess), loaders(target.preprocess)
    support = _vision_support_indices(a.train.dataset, args.task, args.shots, args.seed)
    candidates = [int(n) for n in args.candidates.split(",")]
    bank_indices = torch.randperm(len(a.train.dataset), generator=torch.Generator().manual_seed(args.seed))[
        : max(candidates)
    ].tolist()
    bank_a = torch.stack([a.train.dataset[i][0] for i in bank_indices])
    bank_b = torch.stack([b.train.dataset[i][0] for i in bank_indices])
    candidates = sorted(set(n for n in candidates if n <= len(bank_indices)))
    classnames = list(a.classnames)
    tuned.build_zeroshot_text_features(classnames, replace(source_cfg, prompt_templates=get_templates(args.task)))
    target.build_zeroshot_text_features(classnames, replace(target_cfg, prompt_templates=get_templates(args.task)))
    w_a, w_b = tuned._zs_text_features.detach().cpu(), target._zs_text_features.detach().cpu()
    extractor = SourceResiduals(source.model.visual.eval(), tuned.model.visual.eval())
    capture, final_ids, n_target = steer._activation_capture_for_visual(target.model.visual, "residual", "mean")

    def target_capture(x):
        return steer._target_batch_activations(target.model.visual, x, capture, final_ids, n_target)

    @torch.no_grad()
    def probe(size):
        x, y = bank_a[:size].to(device), bank_b[:size].to(device)
        f0 = extractor.baseline(x)
        delta = extractor.block(x, f0, 0)
        feat = target_capture(y)
        return delta, feat

    batch, attempts = choose_batch(candidates, probe, device)
    metadata = {
        "task": args.task,
        "seed": args.seed,
        "shots_per_class": args.shots,
        "train_size": len(a.train.dataset),
        "support_size": len(support),
        "support_indices": support,
        "support_class_counts": torch.bincount(torch.tensor([a.train.dataset[i][1] for i in support])).tolist(),
        "benchmark_train_indices": bank_indices[:batch],
        "batch_size": batch,
        "batch_search": attempts,
        "source": source_cfg.__dict__,
        "target": target_cfg.__dict__,
        "gpu": torch.cuda.get_device_name(device),
        "torch": torch.__version__,
        "cpu_threads": 8,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "note": "Resident real-image inputs. Per-example times are amortized batch costs. Shared f0 measured separately. Ridge is CPU float64. Test images excluded.",
    }
    result = {"protocol": metadata}

    def save():
        (out / "components.json").write_text(json.dumps(result, indent=2) + "\n")

    save()
    with torch.no_grad():
        x, y = bank_a[:batch].to(device), bank_b[:batch].to(device)
        result["source_forward_batch1"] = measure(
            lambda x=x: source.model.visual(x[:1]), device, args.warmup, args.repeats, 1
        )
        result["source_forward_large_batch"] = measure(
            lambda x=x: source.model.visual(x), device, args.warmup, args.repeats, batch
        )
        result["shared_normalized_baseline"] = measure(
            lambda x=x: extractor.baseline(x), device, args.warmup, args.repeats, batch
        )
        f0 = extractor.baseline(x)
        full = extractor.full(x, f0).detach()
        block_sum = torch.zeros_like(full)
        result["source_residual_blocks"] = []
        for block in range(extractor.n_blocks):
            timing = measure(
                lambda block=block, x=x, f0=f0: extractor.block(x, f0, block), device, args.warmup, args.repeats, batch
            )
            timing.update(
                block_id=block, kind="output_projection" if block == extractor.n_blocks - 1 else "transformer_residual"
            )
            block_sum += extractor.block(x, f0, block)
            result["source_residual_blocks"].append(timing)
            print("block", block, timing["ms_per_example"]["mean"], "ms/example", flush=True)
            save()
        torch.testing.assert_close(block_sum, full, rtol=1e-3, atol=1e-4)
        result["decomposition_max_abs_error"] = float((block_sum - full).abs().max())
        result["target_forward_with_capture"] = measure(
            lambda y=y: target_capture(y), device, args.warmup, args.repeats, batch
        )
        del x, y, f0, full, block_sum
        # Only the shared K/class support is extracted for fitting. No full train/test cache.
        la = DataLoader(Subset(a.train.dataset, support), batch_size=batch, shuffle=False)
        lb = DataLoader(Subset(b.train.dataset, support), batch_size=batch, shuffle=False)
        data = steer._collect_linear_split(
            source_pretrained_visual=source.model.visual,
            source_finetuned_params=extractor.params,
            target_visual=target.model.visual,
            source_loader=la,
            target_loader=lb,
            device=device,
        )
    result["ridges"] = fit_ridges(data, w_a, w_b, config["method_params"], 1, args.repeats)
    save()
    print("Components complete:", out / "components.json", flush=True)


def run(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    for seed in map(int, args.seeds.split(",")):
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            "--task",
            args.task,
            "--config",
            args.config,
            "--seed",
            str(seed),
            "--shots",
            str(args.shots),
            "--candidates",
            args.candidates,
            "--warmup",
            str(args.warmup),
            "--repeats",
            str(args.repeats),
            "--output",
            str(output / f"components_seed{seed}"),
        ]
        with (output / f"components_seed{seed}.log").open("w") as f:
            subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, check=True, cwd=ROOT)
    command = [
        sys.executable,
        str(ROOT / "scripts/benchmark_costs.py"),
        "--config",
        args.config,
        "--tasks",
        args.task,
        "--shots",
        str(args.shots),
        "--seeds",
        args.seeds,
        "--repeats",
        "1",
        "--epochs",
        "50",
        "--batch-size",
        "16",
        "--device",
        "cuda:0",
        "--dtype",
        "fp32",
        "--methods",
        "linear_probe,kd",
        "--output",
        str(output / "training"),
    ]
    subprocess.run(command, check=True, cwd=ROOT)
    print("Complete:", output, flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--task", required=True, choices=["DTD", "SVHN"])
    p.add_argument("--output", required=True)
    p.add_argument("--worker", action="store_true")
    p.add_argument("--seed", type=int, default=33)
    p.add_argument("--seeds", default="33,42,54")
    p.add_argument("--shots", type=int, default=10)
    p.add_argument("--candidates", default="32,64,128,256")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--repeats", type=int, default=10)
    return p


if __name__ == "__main__":
    args = parser().parse_args()
    (component_worker if args.worker else run)(args)
