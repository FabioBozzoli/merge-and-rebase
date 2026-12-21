"""Independent memory-only pass: never included in the measured setup or ridge timings."""

from __future__ import annotations

import gc
import threading
from pathlib import Path


def profile_ridges(data, w_a, w_b, params):
    from merge_and_rebase.rebase.methods import steer
    from scripts.benchmark_costs import rss_tree
    from scripts.benchmark_vision_components import fit_ridges

    records = []
    original = steer._ridge

    def memory_ridge(x, y, regularization):
        baseline = rss_tree()
        observed = [baseline]
        stop = threading.Event()

        def sample():
            while not stop.is_set():
                observed.append(rss_tree())
                stop.wait(0.0005)

        thread = threading.Thread(target=sample, daemon=True)
        thread.start()
        try:
            coefficient = original(x, y, regularization)
            observed.append(rss_tree())
            records.append(
                {
                    "block_id": len(records) % data["delta_A_blocks"].shape[1],
                    "baseline_rss_bytes": baseline,
                    "peak_rss_bytes": max(observed),
                    "rss_increment_bytes": max(observed) - baseline,
                    "input_and_output_tensor_bytes": x.numel() * x.element_size()
                    + y.numel() * y.element_size()
                    + coefficient.numel() * coefficient.element_size(),
                    "note": "CPU RSS sampled every 0.5ms and at return; workspace transients may be missed; tensor footprint is not allocator peak.",
                }
            )
            return coefficient
        finally:
            stop.set()
            thread.join()

    steer._ridge = memory_ridge
    try:
        fit_ridges(data, w_a, w_b, params, 0, 3)
    finally:
        steer._ridge = original
    return records


def profile_after_setup(source, tuned, target, loaders_a, params, cache, batch_size, seed, device):
    import torch

    from merge_and_rebase.rebase.methods import steer
    from scripts.benchmark_costs import rss_tree
    from scripts.benchmark_vision_components import SourceResiduals

    source.to(device)
    tuned.to(device)
    extractor = SourceResiduals(source.model.visual, tuned.model.visual)
    images = torch.stack([loaders_a.train.dataset[i][0] for i in range(batch_size)]).to(device)
    records = []
    with torch.no_grad():
        f0 = extractor.baseline(images)
        for block in range(extractor.n_blocks):
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            baseline = torch.cuda.memory_allocated(device)
            residual = extractor.block(images, f0, block).cpu()
            torch.cuda.synchronize(device)
            records.append(
                {
                    "block_id": block,
                    "batch_size": len(images),
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                    "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
                    "baseline_allocated_bytes": baseline,
                    "allocated_increment_bytes": torch.cuda.max_memory_allocated(device) - baseline,
                    "rss_at_return_bytes": rss_tree(),
                }
            )
            del residual
    source.cpu()
    tuned.cpu()
    del extractor, images, f0
    gc.collect()
    torch.cuda.empty_cache()
    train = next(p for p in Path(cache).rglob("features_A.pt") if p.parent.name.startswith("train"))
    directory = train.parent
    data = {
        key: torch.load(directory / (key + ".pt"), map_location="cpu", weights_only=True)
        for key in ["features_A", "delta_A", "features_B", "delta_A_blocks", "features_B_blocks", "y_A"]
    }
    selected = steer._few_shot(data["y_A"], 10, seed)
    support = {
        k: ({b: x[selected] for b, x in value.items()} if isinstance(value, dict) else value[selected])
        for k, value in data.items()
    }
    ridges = profile_ridges(support, tuned._zs_text_features.cpu(), target._zs_text_features.cpu(), params)
    return {"residual_blocks": records, "ridges": ridges, "separate_pass": True, "excluded_from_setup_timing": True}
