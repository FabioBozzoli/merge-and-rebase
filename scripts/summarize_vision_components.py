"""Summarize the DTD/SVHN component timings without mixing training and validation."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path


def text(values):
    if not values:
        return "incompleto"
    return f"{statistics.mean(values):.4f} ± {statistics.stdev(values) if len(values) > 1 else 0.0:.4f}"


def summarize(root):
    lines = [
        "# ViT-B/16 DataComp → ViT-L/14 DataComp: component costs",
        "",
        "Mean ± sample standard deviation across seed means (33, 42, 54). "
        "Each component mean uses 10 measurements after warm-up. "
        "Per-example costs at large batch are amortized, not batch-1 latency.",
        "",
    ]
    complete = True
    for task in ["DTD", "SVHN"]:
        folder = root / task
        docs = [json.loads(p.read_text()) for p in sorted(folder.glob("components_seed*/components.json"))]
        docs = [d for d in docs if "ridges" in d]
        complete &= len(docs) == 3
        lines += [f"## {task}", "", f"Complete component seeds: {len(docs)}/3.", ""]
        if docs:
            lines += [
                f"Selected batch sizes: {[d['protocol']['batch_size'] for d in docs]}. "
                f"Support: {docs[0]['protocol']['support_size']} images (10/class).",
                "",
                "| Operation | ms/example |",
                "|---|---:|",
            ]
            for key in [
                "source_forward_batch1",
                "source_forward_large_batch",
                "shared_normalized_baseline",
                "target_forward_with_capture",
            ]:
                lines.append(f"| {key} | {text([d[key]['ms_per_example']['mean'] for d in docs])} |")
            lines += ["", "| Source block | ms/example |", "|---|---:|"]
            for i in range(len(docs[0]["source_residual_blocks"])):
                values = [d["source_residual_blocks"][i]["ms_per_example"]["mean"] for d in docs]
                kind = docs[0]["source_residual_blocks"][i]["kind"]
                lines.append(f"| {i} ({kind}) | {text(values)} |")
            lines += [
                "",
                "Per-block residual cost includes masked-parameter construction, the JVP and baseline subtraction. "
                "The shared normalized source baseline is measured separately, not charged repeatedly to each block.",
                "",
                "| Ridge | Input dim | Output dim | ms/fit (CPU float64) |",
                "|---|---:|---:|---:|",
            ]
            for i in range(len(docs[0]["ridges"]["per_ridge"])):
                ridges = [d["ridges"]["per_ridge"][i] for d in docs]
                lines.append(
                    f"| {i} | {ridges[0]['input_dim']} | {ridges[0]['output_dim']} | "
                    f"{text([r['milliseconds']['mean'] for r in ridges])} |"
                )
            lines += [
                "",
                "Whole ridge-chain time (s), including compensation bookkeeping: "
                + text([d["ridges"]["chain_seconds"]["mean"] for d in docs]),
                "",
            ]
        runs = folder / "training/runs.csv"
        rows = list(csv.DictReader(runs.open())) if runs.exists() else []
        lines += [
            "| Method | Seeds | Training s | s/epoch | ms/batch | Pipeline s incl. eval/setup |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for method in ["linear_probe", "kd"]:
            sub = [r for r in rows if r["method"] == method]
            complete &= len(sub) == 3
            values = [float(r["training_seconds"]) for r in sub]
            lines.append(
                f"| {method} | {len(sub)} | {text(values)} | {text([v / 50 for v in values])} | "
                f"{text([1000 * float(r['mean_training_seconds_per_batch']) for r in sub])} | "
                f"{text([float(r['end_to_end_seconds']) for r in sub])} |"
            )
        lines += [""]
    lines += [
        "Training: 50 epochs, batch16, FP32, fixed last epoch; validation every epoch is excluded from training time. "
        "KD teacher logits are computed once; their preparation and memory metrics remain in training/runs.csv and metrics.json. "
        "Input loading, H2D transfers and model loading are excluded from component microbenchmarks. "
        "Ridge inputs are the same 10/class support used by LP/KD; full train/test extraction is not performed.",
        "",
        "Status: " + ("complete" if complete else "partial"),
    ]
    (root / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    if not complete:
        raise SystemExit("Partial results preserved; some measurements failed or were cancelled.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    summarize(p.parse_args().root)
