"""Export available results by seed, retaining partial groups and raw repetitions."""

from __future__ import annotations

import csv
import json
import re
import statistics
from collections import defaultdict


def collect(comp, cold, supplement):
    rows = []

    def add(task, experiment, method, case, seed, metric, value, unit, source, std=None, n=None, samples=None):
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            rows.append(
                dict(
                    dataset=task,
                    experiment=experiment,
                    method=method,
                    case=case,
                    seed=int(seed),
                    metric=metric,
                    value=float(value),
                    unit=unit,
                    within_seed_std=std,
                    within_seed_n=n,
                    raw_samples=samples,
                    source=str(source),
                )
            )

    def parse(path, task, experiment, method=None, case=None):
        try:
            d = json.loads(path.read_text())
        except (OSError, ValueError):
            return
        if d.get("status", "success") != "success":
            return
        seed = d.get("seed", d.get("protocol", {}).get("seed", d.get("resolved_config", {}).get("seed")))
        if seed is None:
            match = re.search(r"seed(33|42|54)", str(path))
            if not match:
                return
            seed = int(match.group(1))
        method = method or d.get("method", "REFRACT")
        case = case or path.parent.name

        def emit(metric, value, unit, std=None, n=None, samples=None):
            add(task, experiment, method, case, seed, metric, value, unit, path, std, n, samples)

        def distribution(prefix, obj):
            if isinstance(obj, dict):
                if "mean" in obj and "n" in obj:
                    unit = (
                        "ms/esempio"
                        if prefix.endswith("ms_per_example")
                        else ("ms" if prefix.endswith("milliseconds") else "s")
                    )
                    emit(prefix, obj["mean"], unit, obj.get("std"), obj["n"], obj.get("samples"))
                else:
                    for key, value in obj.items():
                        if isinstance(value, dict):
                            distribution(prefix + "/" + str(key), value)

        for key in [
            "source_forward_batch1",
            "source_forward_large_batch",
            "shared_normalized_baseline",
            "target_forward_with_capture",
            "inference",
        ]:
            if key in d:
                distribution(key, d[key])
        for row in d.get("source_residual_blocks", []):
            distribution("residuo/blocco" + str(row["block_id"]), row)
        for row in d.get("ridges", {}).get("per_ridge", []):
            distribution("ridge/" + str(row["block_id"]), row)
        if "ridges" in d:
            distribution("ridge/catena_seconds", d["ridges"]["chain_seconds"])
        for container in ["timings", "metrics"]:
            metrics = d.get(container, {})
            for phase, v in metrics.get("phases", {}).items():
                for key in [
                    "inclusive_seconds",
                    "exclusive_seconds",
                    "peak_allocated_bytes",
                    "peak_reserved_bytes",
                    "peak_rss_bytes",
                ]:
                    if key in v:
                        memory = key.endswith("_bytes")
                        emit(
                            "fase/" + phase + "/" + key, v[key] / 2**30 if memory else v[key], "GiB" if memory else "s"
                        )
            for phase, v in metrics.get("cold_operation_totals", {}).items():
                for key in ["host_seconds", "cuda_stream_seconds", "host_ms_per_example", "cuda_stream_ms_per_example"]:
                    if key in v:
                        emit(
                            "estrazione/" + phase + "/" + key, v[key], "ms/esempio" if "ms_per_example" in key else "s"
                        )
            distribution("batch", metrics.get("batches", {}))
        for key in ["setup_worker_wall_seconds", "process_wall_seconds_including_inference", "profiling_wall_seconds"]:
            if key in d:
                emit(key, d[key], "s")
        for key in ["feature_cache_bytes", "inference_state_bytes", "trained_state_bytes"]:
            if key in d:
                emit(key, d[key] / 2**30, "GiB")
        for category, records in d.get("memory_profile", {}).items():
            if not isinstance(records, list):
                continue
            groups = defaultdict(list)
            for r in records:
                for k, v in r.items():
                    if k.endswith("_bytes"):
                        groups[(r["block_id"], k)].append(v / 2**30)
            for (block, key), values in groups.items():
                emit(
                    f"profilo_memoria/{category}/blocco{block}/{key}", max(values), "GiB", n=len(values), samples=values
                )

    for task in ["DTD", "SVHN"]:
        for p in sorted((comp / task).glob("components_seed*/components.json")):
            parse(p, task, "componenti_residenti_B256", "REFRACT", "componenti")
        training = comp / task / "training/runs.csv"
        if training.exists():
            for r in csv.DictReader(training.open()):
                for k, v in r.items():
                    if k in ["accuracy"] or k.endswith("_seconds") or k.endswith("_bytes") or k.endswith("_hours"):
                        if not v:
                            continue
                        scale = 100 if k == "accuracy" else (1 / 2**30 if k.endswith("_bytes") else 1)
                        unit = (
                            "%"
                            if k == "accuracy"
                            else ("GiB" if k.endswith("_bytes") else ("GPU h" if k.endswith("_hours") else "s"))
                        )
                        add(
                            task,
                            "training_originale_con_eval",
                            r["method"],
                            "training_batch16",
                            r["seed"],
                            k,
                            float(v) * scale,
                            unit,
                            training,
                        )
        for p in sorted((comp / task / "training" / task).glob("seed*/repeat0/*/metrics.json")):
            parse(p, task, "training_originale_con_eval")
        for p in sorted((cold / task).glob("seed*/result.json")):
            parse(p, task, "preparazione_diagnostica_e_inferenza", "REFRACT", "feature_cold")

        def full_jobs(root, experiment, task=task):
            for p in sorted(root.glob("jobs/seed*/result.json")):
                parse(p, task, experiment, "REFRACT", root.name + "/" + p.parent.name.split("_", 1)[-1])
            p = root / "runs.json"
            if p.exists():
                for r in json.loads(p.read_text()):
                    for k, v in r.items():
                        if k.endswith("_seconds"):
                            add(task, experiment, "REFRACT", root.name + "/" + r["mode"], r["seed"], k, v, "s", p)

        full_jobs(cold / task / "complete_job_without_eval", "job_originale_senza_eval")
        if supplement:
            for p in sorted((supplement / task).glob("*/result.json")):
                parse(p, task, "confronto_supplementare_senza_eval")
            for root in sorted((supplement / task).glob("refract_setup_b*")):
                full_jobs(root, "setup_REFRACT_supplementare_senza_eval")
    return rows


def append_seed_results(lines, output, comp, cold, supplement):
    rows = collect(comp, cold, supplement)
    groups = defaultdict(dict)
    for r in rows:
        key = tuple(r[k] for k in ["dataset", "experiment", "method", "case", "metric", "unit"])
        groups[key][r["seed"]] = r
    aggregate = []
    lines += [
        "## Tutti i risultati per seed, inclusi gruppi parziali",
        "",
        "Le colonne 33/42/54 riportano i singoli risultati: per i microbenchmark sono le medie delle ripetizioni di quel seed "
        "(la deviazione interna è tra parentesi); per job e memorie sono i valori misurati del seed. "
        "Media e deviazione fra seed usano SOLO i dati presenti, anche n=1 o n=2. Con n=1 la deviazione fra seed è non stimabile. "
        "Per la memoria sono riportati sia la media dei picchi sia il massimo tra seed. "
        "File CSV/JSON allegati conservano anche le ripetizioni grezze dove disponibili e i percorsi dei dati sorgente. "
        "Gli esperimenti con scope diversi non sono aggregati insieme.",
        "",
    ]
    section = None
    for key, by_seed in sorted(groups.items()):
        task, experiment, method, case, metric, unit = key
        new_section = (task, experiment)
        if section != new_section:
            section = new_section
            lines += [
                f"### {task} — {experiment}",
                "",
                "| Metodo/caso | Metrica | Unità | Seed 33 | Seed 42 | Seed 54 | Media | σ tra seed | n seed | Max tra seed |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        values = [r["value"] for r in by_seed.values()]
        mean = statistics.mean(values)
        std = statistics.stdev(values) if len(values) > 1 else None
        cells = []
        for seed in [33, 42, 54]:
            r = by_seed.get(seed)
            cell = "NM" if r is None else f"{r['value']:.6f}"
            if r and r["within_seed_std"] is not None:
                cell += f" (σ interno {r['within_seed_std']:.6f})"
            cells.append(cell)
        lines.append(
            "| "
            + " | ".join(
                [
                    method + "/" + case,
                    metric,
                    unit,
                    *cells,
                    f"{mean:.6f}",
                    f"{std:.6f}" if std is not None else "non stimabile",
                    str(len(values)),
                    f"{max(values):.6f}",
                ]
            )
            + " |"
        )
        aggregate.append(
            dict(
                zip(["dataset", "experiment", "method", "case", "metric", "unit"], key, strict=True),
                n_seeds=len(values),
                seeds=sorted(by_seed),
                mean=mean,
                std=std,
                maximum=max(values),
            )
        )
    raw = output.with_suffix(".per_seed.json")
    raw.write_text(json.dumps({"per_seed": rows, "aggregates": aggregate}, indent=2) + "\n")
    csv_path = output.with_suffix(".per_seed.csv")
    if rows:
        with csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            for row in rows:
                writer.writerow({**row, "raw_samples": json.dumps(row["raw_samples"])})
    lines += ["", f"Dati per seed e ripetizioni: `{raw.name}` e `{csv_path.name}`.", ""]
    return {
        "per_seed_rows": len(rows),
        "aggregate_rows": len(aggregate),
        "partial_groups": sum(r["n_seeds"] < 3 for r in aggregate),
    }
