"""Build the five-method report from measured data; unmeasured cells remain explicit."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from datetime import datetime
from pathlib import Path

BASE = Path("/work/tesi_bcalderara/merge-and-rebase/benchmarks")
COMP = BASE / "vision_components/job_201369"
COLD = BASE / "refract_cold_inference/job_201532"


def load(path):
    return json.loads(path.read_text())


def docs(pattern):
    return [d for p in sorted(pattern) if (d := load(p)).get("status", "success") == "success"]


def number(values, scale=1.0):
    if not values:
        return "NM"
    values = [v * scale for v in values]
    if len(values) == 1:
        return f"{values[0]:.3f} [n=1; σ NM]"
    sd = statistics.stdev(values)
    return f"{statistics.mean(values):.3f} ± {sd:.3f} [n={len(values)}]"


def peak(ds, phase, key):
    values = [d.get("timings", d.get("metrics", {})).get("phases", {}).get(phase, {}).get(key) for d in ds]
    values = [v / 2**30 for v in values if v is not None]
    return f"{max(values):.3f}" if values else "NM"


def table(lines, headers, rows):
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("|" + "|".join("---" for _ in headers) + "|")
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    lines.append("")


def build(output, supplement=None):
    lines = [
        "# Confronto tempi e memoria: zero-shot, LP, KD e REFRACT",
        "",
        f"Aggiornamento: {datetime.now().isoformat(timespec='seconds')}.",
        "",
        "**NM = non misurato; N/A = operazione non prevista dal metodo. Nessun valore NM è stimato usando un altro metodo.**",
        "",
        "Source: ViT-B/16 DataComp. Modello B/target: ViT-L/14 DataComp. GPU NVIDIA L40S; modelli FP32, ridge CPU float64 con 8 thread. "
        "Seed 33/42/54. I tempi sono media ± deviazione standard campionaria fra medie dei seed; i picchi di memoria sono il massimo osservato. "
        "I microbenchmark ripetono 10 volte lo stesso batch dopo 5 warm-up; i ridge hanno una catena warm-up. "
        "Inferenza: batch1 e batch256; estrazione: batch1 e batch256; training SGD: batch1 e batch16, 50 epoche. "
        "Variare il batch SGD cambia il numero di aggiornamenti, quindi non implica uguale accuracy.",
        "",
        "DTD: train3760, 47 classi, support470. SVHN: train73257 senza extra, 10 classi, support100. "
        "Il pool di estrazione REFRACT SVHN è limitato a 500 immagini, 50/classe, come nel repository. Fitting/training: 10/classe per tutti i metodi.",
        "",
        "**Due cache differenti:** la cache di setup contiene feature/residui di calibrazione per rifare il fitting; "
        "la cache di inferenza contiene embedding finali e attivazioni intermedie delle specifiche immagini da predire. "
        "Sono due assi indipendenti. La cache di inferenza non contiene predizioni già pronte.",
        "",
    ]
    missing = []
    for task in ["DTD", "SVHN"]:
        cold_docs = docs((COLD / task).glob("seed*/result.json"))
        comp_docs = docs((COMP / task).glob("components_seed*/components.json"))
        supp = supplement / task if supplement else None
        lines += [
            f"## {task}",
            "",
            "### Inferenza: confronto a cinque metodi",
            "",
            "Ogni predizione include normalizzazione, testa classificatrice e argmax. Immagini già in GPU nel percorso live. "
            "Batch256: riporto sia tempo del batch sia costo ammortizzato per esempio. "
            "La memoria include i tensori già residenti nel processo; i percorsi cache del benchmark conservano anche il backbone target residente.",
            "",
        ]
        infer_rows = []
        for name, path in [
            ("B zero-shot", "target_only"),
            ("Linear probing", None),
            ("Knowledge distillation", None),
            ("REFRACT, feature live", "live_features_and_refract"),
            ("REFRACT, feature cachate GPU", "cached_features_gpu"),
            ("REFRACT, cache disco → GPU", "cached_features_disk_to_gpu"),
        ]:
            new_zero = docs(supp.glob("zeroshot_b16_seed*/result.json")) if supp and path == "target_only" else []
            if new_zero:
                dd = new_zero
                times1 = [d["inference"]["1"]["ms_per_example"]["mean"] for d in dd]
                timesb = [d["inference"]["256"]["ms_per_example"]["mean"] for d in dd]
                ph1, phb = "inference/batch1", "inference/batch256"
            elif path:
                dd = cold_docs
                phase = {
                    "target_only": "inference_baseline",
                    "live_features_and_refract": "inference_live",
                    "cached_features_gpu": "inference_cached_gpu",
                    "cached_features_disk_to_gpu": "inference_cached_disk",
                }[path]
                times1 = [d["inference"]["batch1"][path]["ms_per_example"]["mean"] for d in dd]
                timesb = [d["inference"]["large_batch"][path]["ms_per_example"]["mean"] for d in dd]
                ph1, phb = phase + "/batch1", phase + "/large_batch"
            else:
                method = "linear_probe" if name == "Linear probing" else "kd"
                dd = docs(supp.glob(f"{method}_b16_seed*/result.json")) if supp else []
                times1 = [d["inference"]["1"]["ms_per_example"]["mean"] for d in dd]
                timesb = [d["inference"]["256"]["ms_per_example"]["mean"] for d in dd]
                ph1, phb = "inference/batch1", "inference/batch256"
                if len(dd) != 3:
                    missing.append(f"{task}: inferenza {method} allenato (batch1/256)")
            infer_rows.append(
                [
                    name,
                    len(dd),
                    number(times1),
                    number(timesb, 256),
                    number(timesb),
                    peak(dd, ph1, "peak_allocated_bytes"),
                    peak(dd, phb, "peak_allocated_bytes"),
                    peak(dd, ph1, "peak_reserved_bytes"),
                    peak(dd, phb, "peak_reserved_bytes"),
                    peak(dd, ph1, "peak_rss_bytes"),
                    peak(dd, phb, "peak_rss_bytes"),
                ]
            )
        table(
            lines,
            [
                "Metodo",
                "Seed",
                "B1 ms",
                "B256 ms/batch",
                "B256 ms/esempio",
                "VRAM alloc B1 GiB",
                "VRAM alloc B256 GiB",
                "VRAM ris B1 GiB",
                "VRAM ris B256 GiB",
                "RSS B1 GiB",
                "RSS B256 GiB",
            ],
            infer_rows,
        )
        lines += [
            "La cache disco include torch.load e trasferimenti CPU→GPU. Dopo i warm-up la page cache OS è calda: "
            "non è una prima lettura a filesystem freddo. Creazione della cache esclusa dai tempi di predizione.",
            "",
            "### Setup senza valutazione: batch1 e batch",
            "",
            "Tempo ready: setup di modelli e dati, apprendimento/preparazione e salvataggio; esclusi eval, test e attesa in coda. "
            "Per i nuovi LP/KD il timer ready esclude import e inizializzazione CUDA, come ready REFRACT. "
            "Il tempo del processo intero è separato nelle tabelle dei job precedenti. "
            "Per zero-shot non esiste fitting: il setup è caricamento del target e costruzione della testa testuale.",
            "",
        ]
        setup_rows = []
        for method, label in [("zeroshot", "B zero-shot"), ("linear_probe", "LP"), ("kd", "KD")]:
            for batch in [16] if method == "zeroshot" else [1, 16]:
                dd = docs(supp.glob(f"{method}_b{batch}_seed*/result.json")) if supp else []
                phases = [d["metrics"]["phases"] for d in dd]
                setup_rows.append(
                    [
                        label,
                        "N/A" if method == "zeroshot" else batch,
                        len(dd),
                        number([p["setup_no_eval_ready"]["inclusive_seconds"] for p in phases]),
                        number([p.get("training", {}).get("inclusive_seconds", 0) for p in phases])
                        if method != "zeroshot"
                        else "N/A",
                        peak(dd, "setup_no_eval_ready", "peak_allocated_bytes"),
                        peak(dd, "setup_no_eval_ready", "peak_reserved_bytes"),
                        peak(dd, "setup_no_eval_ready", "peak_rss_bytes"),
                    ]
                )
                if len(dd) != 3:
                    missing.append(f"{task}: setup {method}, batch {batch}")
        for batch in [1, 256]:
            for mode in ["cold", "cached"]:
                pattern = f"refract_setup_b{batch}/jobs/seed*_{mode}/result.json"
                dd = docs(supp.glob(pattern)) if supp else []
                if not dd and batch == 256:
                    dd = docs((COLD / task / "complete_job_without_eval/jobs").glob(f"seed*_{mode}/result.json"))
                setup_rows.append(
                    [
                        "REFRACT " + mode,
                        batch,
                        len(dd),
                        number([d["timings"]["phases"]["job_no_eval_ready"]["inclusive_seconds"] for d in dd]),
                        number([d["timings"]["phases"]["refract_prepare"]["inclusive_seconds"] for d in dd]),
                        peak(dd, "job_no_eval_ready", "peak_allocated_bytes"),
                        peak(dd, "job_no_eval_ready", "peak_reserved_bytes"),
                        peak(dd, "job_no_eval_ready", "peak_rss_bytes"),
                    ]
                )
                if len(dd) != 3:
                    missing.append(f"{task}: setup REFRACT {mode}, estrazione batch {batch}")
        table(
            lines,
            [
                "Metodo",
                "Batch SGD/estrazione",
                "Seed",
                "Ready s",
                "Training/preparazione s",
                "VRAM alloc GiB",
                "VRAM ris GiB",
                "RSS GiB",
            ],
            setup_rows,
        )
        lines += [
            "Il ridge non viene fittato su un solo esempio quando batch=1: l’estrazione è sequenziale, "
            "ma il sistema ridge usa sempre l’intero support (470 o 100 esempi). LP/KD non hanno ridge; "
            "non viene loro attribuita una fase offline di estrazione per blocco che non eseguono.",
            "",
            "### Training LP/KD già misurato, batch16",
            "",
        ]
        rows = list(csv.DictReader((COMP / task / "training/runs.csv").open()))
        tr = []
        for method in ["linear_probe", "kd"]:
            rr = [r for r in rows if r["method"] == method]
            tr.append(
                [
                    method,
                    number([float(r["training_seconds"]) for r in rr]),
                    number([float(r["end_to_end_seconds"]) for r in rr]),
                    number([100 * float(r["accuracy"]) for r in rr]),
                    *[
                        f"{max(float(r[k]) for r in rr) / 2**30:.3f}"
                        for k in ["peak_vram_allocated_bytes", "peak_vram_reserved_bytes", "peak_rss_tree_bytes"]
                    ],
                ]
            )
        table(
            lines,
            ["Metodo", "Training s", "Pipeline incl eval s", "Accuracy %", "VRAM alloc GiB", "VRAM ris GiB", "RSS GiB"],
            tr,
        )
        lines += [
            "Questi picchi sono dell’intera run di training originale, non della sola inferenza. "
            "La pipeline con eval non è direttamente confrontabile con il setup REFRACT senza eval.",
            "",
            "### Estrazione per blocco e fitting ridge",
            "",
            "Residuo = contributo linearizzato del gruppo di parametri source via JVP, non semplice attivazione target. "
            "Microbenchmark batch256, input già in GPU: maschera parametri + JVP + sottrazione della baseline. "
            "Baseline source condivisa misurata separatamente. Gruppo0 include lo stem; gruppo12 è output/proiezione.",
            "",
        ]
        profiles = {}
        for batch in [1, 256]:
            dd = docs(supp.glob(f"refract_setup_b{batch}/jobs/seed*_cold/result.json")) if supp else []
            profiles[batch] = dd
        br = []
        for i in range(13):
            values1 = []
            for d in profiles[1]:
                ops = d["timings"].get("cold_operation_totals", {})
                values1.extend(
                    v["cuda_stream_ms_per_example"]
                    for k, v in ops.items()
                    if k.startswith("cold/") and k.endswith(f"/block_{i}")
                )
            memory_docs = profiles[256] or profiles[1]
            memory_rows = [
                r for d in memory_docs for r in d.get("memory_profile", {}).get("ridges", []) if r["block_id"] == i
            ]
            ridge_mem = f"{max(r['peak_rss_bytes'] for r in memory_rows) / 2**30:.3f}" if memory_rows else "NM"
            ridge_increment = (
                f"{max(r['rss_increment_bytes'] for r in memory_rows) / 2**20:.3f}" if memory_rows else "NM"
            )
            br.append(
                [
                    i,
                    number(values1),
                    number([d["source_residual_blocks"][i]["ms_per_example"]["mean"] for d in comp_docs]),
                    number([d["ridges"]["per_ridge"][i]["milliseconds"]["mean"] for d in comp_docs]),
                    comp_docs[0]["ridges"]["per_ridge"][i]["input_dim"],
                    comp_docs[0]["ridges"]["per_ridge"][i]["output_dim"],
                    ridge_mem,
                    ridge_increment,
                ]
            )
        table(
            lines,
            [
                "Gruppo",
                "Residuo cold B1 ms/esempio",
                "Residuo micro B256 ms/esempio",
                "Ridge ms/fit CPU",
                "Ridge input dim",
                "Output dim",
                "RSS solver GiB",
                "Incremento RSS solver MiB",
            ],
            br,
        )
        for batch in [1, 256]:
            block_rows = []
            for i in range(13):
                values = [
                    r
                    for d in profiles[batch]
                    for r in d.get("memory_profile", {}).get("residual_blocks", [])
                    if r["block_id"] == i
                ]
                timing = [
                    v["cuda_stream_ms_per_example"]
                    for d in profiles[batch]
                    for k, v in d["timings"].get("cold_operation_totals", {}).items()
                    if k.startswith("cold/") and k.endswith(f"/block_{i}")
                ]

                def maximum(key, divisor, values=values):
                    return f"{max(v[key] for v in values) / divisor:.3f}" if values else "NM"

                block_rows.append(
                    [
                        i,
                        number(timing),
                        maximum("peak_allocated_bytes", 2**30),
                        maximum("peak_reserved_bytes", 2**30),
                        maximum("allocated_increment_bytes", 2**20),
                        maximum("rss_at_return_bytes", 2**30),
                    ]
                )
            lines += [f"Memoria residui per blocco, batch {batch}, passata separata dai timer:", ""]
            table(
                lines,
                [
                    "Gruppo",
                    "Cold ms/esempio",
                    "VRAM alloc GiB",
                    "VRAM ris GiB",
                    "Incremento VRAM MiB",
                    "RSS al ritorno GiB",
                ],
                block_rows,
            )
            if len(profiles[batch]) != 3 or not all("memory_profile" in d for d in profiles[batch]):
                missing.append(f"{task}: residui/memoria e ridge profiling, batch {batch}")
        lines += [
            "Le memorie sono profilate in una passata indipendente, esclusa dai tempi del setup. "
            "RSS solver è campionata ogni0,5ms e al ritorno: può perdere workspace transitori. "
            "Il profilo GPU dei residui include modelli già residenti; RSS al ritorno è una fotografia, non un picco CPU. "
            "Il costo cold include output su CPU, mentre il microbenchmark B256 resident-input no: non sono due timer identici. "
            "Ridge sempre CPU; una memoria GPU propria del solver è N/A. La catena ridge dura "
            + number([d["ridges"]["chain_seconds"]["mean"] for d in comp_docs])
            + " s.",
            "",
        ]
        # Actual no-eval setup phases, including extraction memory, for both extraction batches when available.
        phase_rows = []
        for batch in [1, 256]:
            for mode in ["cold", "cached"]:
                dd = docs(supp.glob(f"refract_setup_b{batch}/jobs/seed*_{mode}/result.json")) if supp else []
                if not dd and batch == 256:
                    dd = docs((COLD / task / "complete_job_without_eval/jobs").glob(f"seed*_{mode}/result.json"))
                for phase in [
                    "extraction",
                    "stage1_fit",
                    "stage2_fit",
                    "cache_read",
                    "cache_write",
                    "save_inference_state",
                ]:
                    pp = [d for d in dd if phase in d["timings"]["phases"]]
                    if not pp:
                        continue
                    phase_rows.append(
                        [
                            batch,
                            mode,
                            phase,
                            number([d["timings"]["phases"][phase]["inclusive_seconds"] for d in pp]),
                            peak(pp, phase, "peak_allocated_bytes"),
                            peak(pp, phase, "peak_reserved_bytes"),
                            peak(pp, phase, "peak_rss_bytes"),
                        ]
                    )
        table(
            lines,
            ["Batch estrazione", "Cache", "Fase", "Tempo s", "VRAM alloc GiB", "VRAM ris GiB", "RSS GiB"],
            phase_rows,
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.collect_vision_seed_results import append_seed_results

    seed_stats = append_seed_results(lines, output, COMP, COLD, supplement)
    lines += [
        "## Interpretazione delle memorie e limiti",
        "",
        "VRAM allocata e riservata: picchi PyTorch che includono i modelli/tensori già residenti; non sono solo l’incremento dell’operazione "
        "e non comprendono tutto il driver. La riservata dipende anche dalla storia dell’allocator. RSS: campionata ogni20ms, "
        "può perdere transitori brevi e contare pagine condivise dei worker più volte. Le misure del percorso cached GPU "
        "mantengono il target residente: non rappresentano il minimo possibile di un deployment che elimina il backbone.",
        "",
        "Per i dati completi di ogni blocco cold train/test, la cache disco e le misure diagnostiche vedere anche "
        "results/vision_costs_final_201369_201532.md. Le fasi sono annidate: non sommare tempi inclusivi.",
        "",
        "## Misure ancora mancanti",
        "",
    ]
    lines.extend("- " + s for s in missing)
    lines += [
        "",
        "Sorgenti: " + str(COMP) + "; " + str(COLD) + ".",
        "Supplemento: " + str(supplement or "non ancora disponibile") + ".",
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n")
    output.with_suffix(".json").write_text(
        json.dumps(
            {
                "generated_at": datetime.now().isoformat(),
                "supplement": str(supplement),
                "missing": missing,
                "complete": not missing,
                "seed_detail": seed_stats,
            },
            indent=2,
        )
        + "\n"
    )
    print("Report:", output, "; missing sections:", len(missing))
    return not missing


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("results/confronto_completo_vision.md"))
    p.add_argument("--supplement", type=Path)
    p.add_argument("--require-complete", action="store_true")
    args = p.parse_args()
    complete = build(args.output, args.supplement)
    if args.require_complete and not complete:
        raise SystemExit("Report parziale: alcune misure non sono disponibili.")
