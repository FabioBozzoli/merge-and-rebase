"""Collect per-dataset vision cost runs after the Slurm array terminates."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

TASKS = ("Cars", "DTD", "EuroSAT", "GTSRB", "MNIST", "RESISC45", "SUN397", "SVHN")
METHODS = ("linear_probe", "kd", "refract_cold", "refract_warm")


def mean_std(values, scale=1.0):
    if not values:
        return "—"
    values = [float(v) * scale for v in values]
    return f"{statistics.mean(values):.3f} ± {statistics.stdev(values) if len(values) > 1 else 0.0:.3f}"


def summarize(root):
    rows, ratios, forward = [], [], []
    missing = []
    for task in TASKS:
        folder = root / task
        path = folder / "runs.csv"
        if path.exists():
            with path.open() as f:
                rows.extend(csv.DictReader(f))
        if not (folder / "aggregate.json").exists():
            missing.append(task)
        path = folder / "paired_ratios.json"
        if path.exists():
            ratios.extend(json.loads(path.read_text()))
        for path in folder.glob("*/seed*/repeat*/source_forward/metrics.json"):
            doc = json.loads(path.read_text())
            forward.append(
                {
                    "task": task,
                    "seed": doc["resolved_config"]["seed"],
                    "hardware": doc["hardware"],
                    "batches": doc["batches"],
                }
            )
    if rows:
        with (root / "all_runs.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (root / "all_paired_ratios.json").write_text(json.dumps(ratios, indent=2) + "\n")
    (root / "source_forward.json").write_text(json.dumps(forward, indent=2) + "\n")
    lines = [
        "# Vision cost benchmark",
        "",
        "End-to-end time includes loading and evaluation. Training time excludes evaluation. "
        "Times are mean ± sample standard deviation across available seeds; memory is the maximum observed peak. "
        "Units: seconds and GiB.",
        "",
        "| Dataset | Method | Runs | Accuracy (%) | End-to-end (s) | Training (s) | Peak VRAM allocated (GiB) | Peak VRAM reserved (GiB) | Peak RAM RSS (GiB) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for task in TASKS:
        for method in METHODS:
            subset = [r for r in rows if r["task"] == task and r["method"] == method]
            if not subset:
                continue

            def values(key, subset=subset):
                return [float(r[key]) for r in subset if r.get(key) not in ("", None)]

            peaks = [
                max(values(k)) / 2**30
                for k in ("peak_vram_allocated_bytes", "peak_vram_reserved_bytes", "peak_rss_tree_bytes")
            ]
            lines.append(
                f"| {task} | {method} | {len(subset)} | {mean_std(values('accuracy'), 100)} | "
                f"{mean_std(values('end_to_end_seconds'))} | {mean_std(values('training_seconds'))} | "
                + " | ".join(f"{v:.3f}" for v in peaks)
                + " |"
            )
    lines.extend(
        [
            "",
            "Datasets without a completed aggregate: " + (", ".join(missing) if missing else "none"),
            "",
            "Detailed extraction, fitting, per-batch timings, accuracy curves and memory by phase are in "
            "each method’s metrics.json. Source forward microbenchmarks use synthetic inputs.",
        ]
    )
    (root / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    if missing:
        raise SystemExit("Some dataset tasks did not finish; partial results have been preserved.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    summarize(parser.parse_args().root)
