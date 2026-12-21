"""Report actual cold preparation and the three feature-cache inference paths."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def fmt(values):
    return (
        f"{statistics.mean(values):.4f} ± {statistics.stdev(values) if len(values) > 1 else 0.0:.4f}"
        if values
        else "incompleto"
    )


def summarize(root):
    lines = [
        "# REFRACT cold preparation and live/cached inference",
        "",
        "ViT-B/16 DataComp → ViT-L/14 DataComp. Mean ± sample SD of three seed means. "
        "Each seed starts with an empty feature cache, force-recomputes source/target features and residuals, "
        "and fits on 10 images/class. HF model/dataset download caches can already exist.",
        "",
    ]
    complete = True
    for task in ["DTD", "SVHN"]:
        docs = [json.loads(p.read_text()) for p in sorted((root / task).glob("seed*/result.json"))]
        docs = [d for d in docs if d.get("status") == "success"]
        complete &= len(docs) == 3
        lines += [f"## {task}", "", f"Completed seeds: {len(docs)}/3.", ""]
        job_runs = root / task / "complete_job_without_eval/runs.json"
        jobs = json.loads(job_runs.read_text()) if job_runs.exists() else []
        complete &= len(jobs) == 6
        lines += [
            "| Full REFRACT job, NO evaluation | Seeds | Process wall s | Ready s | Prepare s | Extraction s | State save s |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for mode in ["cold", "cached"]:
            subset = [r for r in jobs if r["mode"] == mode]
            lines.append(
                f"| {mode} | {len(subset)} | "
                + " | ".join(
                    fmt([r[key] for r in subset])
                    for key in [
                        "process_wall_seconds",
                        "ready_seconds",
                        "prepare_seconds",
                        "extraction_seconds",
                        "save_seconds",
                    ]
                )
                + " |"
            )
        lines += [
            "",
            "Full-job wall time includes fresh process startup/imports, model/checkpoint loading, "
            "data setup, train-feature extraction or disk-cache reads, Stage1, ridge fitting, state serialization and cleanup. "
            "NO test-feature extraction, accuracy diagnostics, validation, test scoring or inference microbenchmarks are included. "
            "Cached jobs run in a new process and refit the same support from the preceding cold job’s cache. "
            "Queue wait and Slurm startup are excluded. These totals differ from the production cold-ready timing below, "
            "which includes the repository’s test diagnostics.",
            "",
        ]
        if not docs:
            continue
        lines += [
            f"Images extracted per seed/split: {[d['split_examples'] for d in docs]}",
            f"Extraction batch: {[d['extraction_batch_size'] for d in docs]}; inference batch: {[d['inference_batch_size'] for d in docs]}.",
            "",
            "| Cold preparation phase | seconds |",
            "|---|---:|",
        ]
        for name in [
            "cold_ready_end_to_end",
            "model_setup",
            "data_setup",
            "refract_prepare",
            "extraction",
            "cache_write",
            "fitting_and_diagnostics",
        ]:
            values = [d["timings"]["phases"][name]["inclusive_seconds"] for d in docs if name in d["timings"]["phases"]]
            lines.append(f"| {name} | {fmt(values)} |")
        lines += [
            "",
            "Phases are nested: do not sum inclusive times. Cold-ready includes production train/test diagnostics and cache writes. "
            "It excludes interpreter/import/CUDA initialization and inference benchmark input preparation.",
            "",
            "| Inference path | Batch-1 latency ms | Large-batch ms/example |",
            "|---|---:|---:|",
        ]
        for path in ["target_only", "live_features_and_refract", "cached_features_gpu", "cached_features_disk_to_gpu"]:
            one = [d["inference"]["batch1"][path]["ms_per_example"]["mean"] for d in docs]
            many = [d["inference"]["large_batch"][path]["ms_per_example"]["mean"] for d in docs]
            lines.append(f"| {path} | {fmt(one)} | {fmt(many)} |")
        lines += [
            "",
            "All inference paths include normalization, the fixed classification head and argmax. "
            "Live includes target backbone, block capture and REFRACT correction; input images are already in GPU memory. "
            "Cached GPU starts from final embeddings AND per-block activations already resident on GPU. "
            "Cached disk includes torch.load and CPU→GPU transfers, with warm OS page cache after warm-ups. "
            "Neither cached path reads precomputed predictions. Cache creation/copy/save times are recorded separately.",
            "",
            "| Cold extraction operation | CUDA stream ms/example | Host ms/example |",
            "|---|---:|---:|",
        ]
        names = sorted(set().union(*(d["timings"]["cold_operation_totals"].keys() for d in docs)))
        for name in names:
            if not name.startswith("cold/"):
                continue
            values = [
                d["timings"]["cold_operation_totals"][name]
                for d in docs
                if name in d["timings"]["cold_operation_totals"]
            ]
            lines.append(
                f"| {name} | {fmt([v['cuda_stream_ms_per_example'] for v in values])} | "
                f"{fmt([v['host_ms_per_example'] for v in values])} |"
            )
        lines += [
            "",
            "Cold per-block operations include mask construction, JVP, residual subtraction and storing the output on CPU. "
            "The shared source baseline, full diagnostic JVP, target feature capture, data loading and disk writes "
            "contribute to extraction/preparation totals but are not all charged to each per-block row. "
            "Counts and all first/partial batches are retained; no warm-up samples are removed from cold extraction.",
            "",
        ]
    lines += ["Status: " + ("complete" if complete else "partial")]
    (root / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    if not complete:
        raise SystemExit("Partial results preserved; some seeds are missing or failed.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    summarize(p.parse_args().root)
