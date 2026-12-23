from __future__ import annotations

import argparse
import contextlib
import itertools
import os
import time
from copy import deepcopy
from pathlib import Path
from typing import Any

import torch

from merge_and_rebase.utils.helpers import load_json, parse_csv

from ..cli_args import (
    add_alpha_args,
    add_config_arg,
    add_device_dtype_args,
    add_logging_args,
    add_suite_arg,
    add_tasks_arg,
    build_logging_overrides,
    merge_non_none,
    parse_json_object_arg,
)
from ..data.svhn_preprocess import svhn_preprocess_scope
from ..data.templates import get_templates
from ..data.vision_loaders import build_vision_loaders, load_hf_splits
from ..eval.utils import (
    build_grad_dataloader,
    eval_task_top1,
    humanize,
    patch_base_for_attn,
    to_cpu_fp32,
)
from ..io.ckpt import align_to_base_keys, load_ckpt, load_into_model, resolve_ckpt_path
from ..io.peft_helpers import normalize_attn_patch_cfg
from ..merge.methods._common import axpy_state_dict
from ..merge.task_vectors import TaskVector
from ..models.openclip_classifier import OpenClipBuildConfig, OpenClipClassifier
from ..rebase import get_method, list_methods
from ..rebase.methods.steer import (
    is_linearized_checkpoint,
    reconstruct_linearized_checkpoint,
    steer_correction_context,
)
from ..rebase.runtime import (
    format_rebase_method_label,
    resolve_rebase_method_config,
)
from ..run_logging import default_summary_path, finish_with_error, merge_logging_config, start_run
from ..utils.alpha_search import PerTaskAlphaTracker, average_scores
from .block_extension import resolve_block_extension_config, run_block_extension, select_loader
from .linear_probe import train_zeroshot_head_probe
from .datasets.vision8_14_20 import SUITES
from .print_utils import pretty_print_task_accuracies
from .rebase_metrics import normalized_accuracy_ratio


def _legacy_visual_key(key: str) -> str | None:
    if not key.startswith("visual."):
        return None
    out = key[len("visual.") :]
    replacements = (
        (".attn.q_proj.", ".attn.q."),
        (".attn.k_proj.", ".attn.k."),
        (".attn.v_proj.", ".attn.v."),
        (".attn.out_proj.", ".attn.proj."),
        (".mlp.c_fc.", ".mlp.fc1."),
        (".mlp.c_proj.", ".mlp.fc2."),
    )
    for src, dst in replacements:
        out = out.replace(src, dst)
    return out


def _legacy_visual_delta(delta: dict[str, torch.Tensor], *, drop_conv1: bool = False) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for key, value in delta.items():
        legacy_key = _legacy_visual_key(key)
        if legacy_key is None:
            continue
        if drop_conv1 and legacy_key == "conv1.weight":
            continue
        out[legacy_key] = value.detach().to(device="cpu", dtype=torch.float32)
    return out


def _visual_only_filter(k: str, v: torch.Tensor) -> bool:
    if not v.is_floating_point():
        return False
    if ".aligner." in k:
        return False
    return k.startswith("visual.")


def _resolve_eval_loader(loaders_obj: Any, split: str):
    if split == "val" and getattr(loaders_obj, "val", None) is not None:
        return loaders_obj.val
    return loaders_obj.test


def _evaluate_source_model_top1(
    *,
    model: torch.nn.Module,
    clf_source: OpenClipClassifier,
    loaders_obj: Any,
    classnames_task: list[str],
    source_build_cfg_task: OpenClipBuildConfig,
    split: str,
    first_n_batches: int | None,
    device: str,
) -> float:
    eval_clf = OpenClipClassifier(
        model=model,
        tokenizer=clf_source.tokenizer,
        preprocess=clf_source.preprocess,
        normalize=clf_source.normalize,
        logit_scale=clf_source.logit_scale,
    )
    eval_loader = _resolve_eval_loader(loaders_obj, split)
    if first_n_batches is not None:
        eval_loader = itertools.islice(iter(eval_loader), max(1, int(first_n_batches)))

    eval_clf.build_zeroshot_text_features(
        classnames_task,
        source_build_cfg_task,
        cache_dir="src/.cache/zs_cache",
        force_rebuild=False,
    )
    return float(eval_clf.top1(eval_loader, device=device))


def _scale_delta(delta_sd: dict[str, torch.Tensor], weight: float) -> dict[str, torch.Tensor]:
    w = float(weight)
    if w == 1.0:
        return delta_sd
    return {k: (v * w) for k, v in delta_sd.items()}


def _check_untransported_compatibility(
    base_sd: dict[str, torch.Tensor],
    delta_sd: dict[str, torch.Tensor],
) -> tuple[bool, list[str]]:
    issues: list[str] = []
    for k, d in delta_sd.items():
        b = base_sd.get(k)
        if b is None:
            issues.append(f"{k}: missing in target base")
            continue
        if tuple(d.shape) != tuple(b.shape):
            issues.append(f"{k}: delta shape {tuple(d.shape)} != target shape {tuple(b.shape)}")
    return (len(issues) == 0), issues


def _norm_acc(result_acc: float, baseline_acc: float) -> float:
    return normalized_accuracy_ratio(result_acc, baseline_acc)


# Fixed independently of cfg["seed"] -- see build_vision_loaders call site.
_VAL_TEST_SPLIT_SEED = 0


def _average_defined(values: list[float]) -> float:
    defined = [float(v) for v in values if float(v) == float(v)]
    return average_scores(defined) if defined else float("nan")


def main() -> None:
    run_logger = None
    try:
        p = argparse.ArgumentParser("Rebase task vectors from source base A to target base B and evaluate")

        add_config_arg(p)
        add_suite_arg(p, choices=sorted(SUITES.keys()))
        add_tasks_arg(p, help_text="Comma-separated task names, or 'all'.")

        p.add_argument("--source-clip-model", type=str, default=None)
        p.add_argument("--source-clip-pretrained", type=str, default=None)
        p.add_argument("--target-clip-model", type=str, default=None)
        p.add_argument("--target-clip-pretrained", type=str, default=None)

        add_device_dtype_args(p, device_default=None, dtype_default=None)

        p.add_argument("--batch-size", type=int, default=None)
        p.add_argument("--num-workers", type=int, default=None)
        p.add_argument("--val-fraction", type=float, default=None)
        p.add_argument("--seed", type=int, default=None)
        p.add_argument("--no-humanize", action="store_true", default=None, help="Use raw classnames.")

        p.add_argument("--tuned-ckpts", type=str, nargs="+", default=None)
        p.add_argument("--weights", type=float, nargs="*", default=None)
        p.add_argument("--strict-load", action="store_true", default=None)
        p.add_argument("--method", type=str, choices=list_methods(), default=None)
        p.add_argument("--method-params", type=str, default=None, help="JSON object for rebase-method kwargs.")

        p.add_argument("--mask-mode", type=str, default=None, choices=["normal", "force"])
        p.add_argument("--vote", type=str, default=None, choices=["mean", "majority", "max"])
        p.add_argument("--grad-batch-size", type=int, default=None)
        p.add_argument("--grad-imgs-per-class", type=int, default=None)
        p.add_argument("--grad-num-batches", type=int, default=None)

        add_alpha_args(
            p,
            alpha_default=None,
            alpha_min_default=None,
            alpha_max_default=None,
            alpha_step_default=None,
            alpha_search_default=None,
            alpha_search_help="Enable linear search over alpha.",
        )
        p.add_argument("--alpha-selection", type=str, choices=["shared", "per_task"], default=None)
        p.add_argument("--alpha-patience", type=int, default=None)
        p.add_argument("--alpha-search-split", type=str, default=None, choices=["val", "test"])
        p.add_argument("--save-merged", type=str, default=None)
        p.add_argument("--save-transported-tvs-dir", type=str, default=None)
        p.add_argument(
            "--eval-before-rebase",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="Optionally evaluate source zero-shot/FT on target task dataset before rebase.",
        )
        p.add_argument(
            "--block-extension-enabled",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="Enable block-extension preprocess before task-vector transport when depth mismatch is found.",
        )
        p.add_argument(
            "--block-extension-params",
            type=str,
            default=None,
            help="JSON object for block-extension preprocess kwargs.",
        )
        add_logging_args(p)

        args = p.parse_args()
        method_params_cli = parse_json_object_arg(args.method_params, arg_name="--method-params")
        block_extension_params_cli = parse_json_object_arg(
            args.block_extension_params,
            arg_name="--block-extension-params",
        )

        cfg: dict[str, Any] = {}
        if args.config is not None:
            cfg = load_json(args.config)

        cli: dict[str, Any] = {
            "source_clip_model": args.source_clip_model,
            "source_clip_pretrained": args.source_clip_pretrained,
            "target_clip_model": args.target_clip_model,
            "target_clip_pretrained": args.target_clip_pretrained,
            "batch_size": args.batch_size,
            "num_workers": args.num_workers,
            "val_fraction": args.val_fraction,
            "seed": args.seed,
            "no_humanize": args.no_humanize,
            "suite": getattr(args, "suite", None),
            "tasks": getattr(args, "tasks", None),
            "device": args.device,
            "dtype": args.dtype,
            "tuned_ckpts": args.tuned_ckpts,
            "weights": args.weights,
            "strict_load": args.strict_load,
            "method": args.method,
            "method_params": method_params_cli,
            "mask_mode": args.mask_mode,
            "vote": args.vote,
            "grad_batch_size": args.grad_batch_size,
            "grad_imgs_per_class": args.grad_imgs_per_class,
            "grad_num_batches": args.grad_num_batches,
            "alpha_search": getattr(args, "alpha_search", None),
            "alpha_selection": getattr(args, "alpha_selection", None),
            "alpha_patience": args.alpha_patience,
            "alpha_search_split": args.alpha_search_split,
            "alpha_min": args.alpha_min,
            "alpha_max": args.alpha_max,
            "alpha_step": args.alpha_step,
            "alpha": args.alpha,
            "save_merged": args.save_merged,
            "save_transported_tvs_dir": args.save_transported_tvs_dir,
            "eval_before_rebase": args.eval_before_rebase,
            "block_extension_enabled": args.block_extension_enabled,
            "block_extension_params": block_extension_params_cli,
        }
        cfg = merge_non_none(cfg, {k: v for k, v in cli.items() if v is not None})
        logging_cfg = merge_logging_config(cfg.get("logging", {}), build_logging_overrides(args))
        cfg["logging"] = logging_cfg

        if "block_extension_enabled" not in cfg:
            cfg["block_extension_enabled"] = True

        method_name, method_params = resolve_rebase_method_config(cfg)
        method = get_method(method_name)
        method_label = format_rebase_method_label(method_name, method_params)
        block_extension_enabled, block_extension_cfg = resolve_block_extension_config(cfg)
        theseus_like_method = method_name in {"theseus", "theseus_reference"}
        blockext_like_method = method_name in {"theseus", "theseus_reference", "bico", "bico_gradin"}
        transfusion_mode = method_name == "transfusion"
        bico_mode = method_name in ("bico", "bico_gradin")
        steer_mode = method_name == "steer"
        eval_before_rebase = bool(cfg.get("eval_before_rebase", False))
        block_extension_eval_requested = bool(eval_before_rebase)
        block_extension_eval_enabled = bool(block_extension_eval_requested and blockext_like_method)
        block_extension_eval_split = str(cfg.get("block_extension_eval_split", "test")).strip().lower()
        if block_extension_eval_split not in {"val", "test"}:
            raise ValueError("block_extension_eval_split must be one of: val, test")
        block_extension_eval_first_n_batches = block_extension_cfg.first_n_eval_batches
        strict_load = bool(cfg.get("strict_load", False))
        device = str(cfg.get("device", "cuda"))

        # Linear probing: after the chosen method has produced the target
        # backbone, refit only the zero-shot classification head on a few-shot
        # support set, backbone frozen. Works for every method, including
        # "identity" with alpha=0.0, which is the no-rebasin zero-shot control.
        linear_probe_head = bool(cfg.get("linear_probe_head", False))
        linear_probe_epochs = int(cfg.get("linear_probe_epochs", 50))
        linear_probe_lr = float(cfg.get("linear_probe_lr", 1e-3))
        linear_probe_log_every = cfg.get("linear_probe_log_every", None)
        linear_probe_log_every = int(linear_probe_log_every) if linear_probe_log_every is not None else None
        # Defaults to whatever few-shot budget the method itself was given, so
        # the probe and the transport see the same support-set size. "identity"
        # (and any method without such a knob) has to state it explicitly.
        linear_probe_shots = cfg.get("linear_probe_shots_per_class", None)
        if linear_probe_shots is None:
            linear_probe_shots = method_params.get("shots_per_class", method_params.get("few_shot", None))
        if linear_probe_head and linear_probe_shots is None:
            raise ValueError(
                "linear_probe_head needs a support-set size: set 'linear_probe_shots_per_class', or use a "
                "method that already defines method_params.shots_per_class / method_params.few_shot."
            )
        linear_probe_shots = int(linear_probe_shots) if linear_probe_shots is not None else None
        if linear_probe_head and steer_mode and method_params.get("correction_space", "feature") == "logit":
            # The probe encodes through encode_image and applies the head itself, so it would bypass
            # the logit-space correction, which steer_correction_context adds in the classifier forward.
            raise ValueError("linear_probe_head is not supported with steer correction_space='logit'.")
        if linear_probe_head and bool(cfg.get("alpha_search", False)):
            print(
                "WARNING: linear_probe_head with alpha_search: the head is probed once, on the backbone at "
                f"alpha={float(cfg.get('alpha', 1.0))}, and then held fixed while the sweep evaluates every other "
                "alpha. Those points are scored with a head fit for a different backbone. Prefer alpha_search=false, "
                "or rerun per alpha."
            )

        if block_extension_eval_requested and not blockext_like_method:
            print(
                "Block-extension target-dataset eval: requested but skipped "
                f"(method='{method_name}' does not support block-extension)."
            )

        grad_batch_size = int(cfg["grad_batch_size"]) if cfg.get("grad_batch_size") is not None else None
        grad_imgs_per_class = int(cfg["grad_imgs_per_class"]) if cfg.get("grad_imgs_per_class") is not None else None
        grad_num_batches = int(cfg["grad_num_batches"]) if cfg.get("grad_num_batches") is not None else None

        alpha_search = bool(cfg.get("alpha_search", False))
        alpha_patience_raw = cfg.get("alpha_patience", 0)
        alpha_patience = int(alpha_patience_raw) if alpha_patience_raw is not None else 0
        if alpha_patience < 0:
            raise ValueError("alpha_patience must be >= 0")

        alpha_search_split = str(cfg.get("alpha_search_split", "val")).strip().lower()
        if alpha_search_split not in {"val", "test"}:
            raise ValueError("alpha_search_split must be one of: val, test")

        if alpha_search:
            a_min = float(cfg.get("alpha_min", 0.0))
            a_max = float(cfg.get("alpha_max", 2.0))
            a_step = float(cfg.get("alpha_step", 0.1))
            alphas = torch.arange(a_min, a_max + 1e-9, a_step).tolist()
        else:
            alphas = [float(cfg.get("alpha", 1.0))]

        alpha_selection = str(cfg.get("alpha_selection", "shared")).strip().lower()
        if alpha_selection not in {"shared", "per_task"}:
            raise ValueError("alpha_selection must be one of: shared, per_task")

        positive_alphas = [float(alpha) for alpha in alphas if float(alpha) > 0.0]
        if alpha_search and not positive_alphas:
            raise ValueError("alpha_search requires at least one alpha > 0.")

        suite_name = cfg.get("suite", "vision8")
        if suite_name not in SUITES:
            raise ValueError(f"Unknown suite '{suite_name}'. Available: {sorted(SUITES)}")
        suite = SUITES[suite_name]

        tasks_arg = cfg.get("tasks", "all")
        if tasks_arg == "all":
            tasks = list(suite.tasks)
        else:
            tasks = parse_csv(tasks_arg)
            bad = [t for t in tasks if t not in suite.tasks]
            if bad:
                raise ValueError(f"Unknown tasks: {bad}. Allowed: {sorted(suite.tasks)}")

        run_summary_path = default_summary_path(
            entrypoint="eval.vision_rebase",
            logging_cfg=logging_cfg,
            default_parent=(Path(str(cfg["save_merged"])).parent if cfg.get("save_merged") else None),
        )
        run_logger = start_run(
            entrypoint="eval.vision_rebase",
            logging_cfg=logging_cfg,
            summary_path=run_summary_path,
            metadata={
                "config_path": args.config,
                "resolved_config": cfg,
                "suite": suite_name,
                "tasks": tasks,
                "summary_path": str(run_summary_path),
            },
        )

        tuned_by_task = cfg.get("tuned_ckpts", None)
        if tuned_by_task is not None:
            tuned_by_task = {t: resolve_ckpt_path(str(p)) for t, p in tuned_by_task.items()}
        if not tuned_by_task:
            raise ValueError("Provide tuned checkpoints via --tuned-ckpts or config 'tuned_ckpts'.")

        merge_weights = cfg.get("weights", None)
        if merge_weights is None:
            merge_weights = [1.0] * len(tasks)
        merge_weights = [float(w) for w in merge_weights]

        source_cfg = OpenClipBuildConfig(
            model_name=cfg.get("source_clip_model", "ViT-B-32"),
            pretrained=cfg.get("source_clip_pretrained", "openai"),
            device=device,
            dtype=cfg.get("dtype", None),
        )
        target_cfg = OpenClipBuildConfig(
            model_name=cfg.get("target_clip_model", "ViT-B-32"),
            pretrained=cfg.get("target_clip_pretrained", "laion2b_s34b_b79k"),
            device=device,
            dtype=cfg.get("dtype", None),
        )

        print(f"Source model (A): {source_cfg.model_name} / {source_cfg.pretrained}")
        print(f"Target model (B): {target_cfg.model_name} / {target_cfg.pretrained}")

        clf_source = OpenClipClassifier.build(source_cfg)
        clf_target = OpenClipClassifier.build(target_cfg)

        ood_evaluator = None
        if cfg.get("imagenet_sample_dir"):
            from .imagenet_sample import ImageNetSampleEvaluator

            if not steer_mode or linear_probe_head or bool(cfg.get("alpha_search", False)):
                raise ValueError("ImageNet sample OOD requires steer, a fixed alpha, and zero-shot heads.")
            ood_evaluator = ImageNetSampleEvaluator(
                cfg["imagenet_sample_dir"], clf_source, clf_target, source_cfg, target_cfg,
                batch_size=int(cfg.get("batch_size", 32)), num_workers=int(cfg.get("num_workers", 0)),
                device=device,
                feature_cache_dir=cfg.get("imagenet_cpu_feature_cache_dir"),
            )
        elif cfg.get("ood_only", False):
            raise ValueError("ood_only requires imagenet_sample_dir.")

        source_is_vit = hasattr(clf_source.model.visual, "transformer")
        target_is_vit = hasattr(clf_target.model.visual, "transformer")
        source_depth = int(len(clf_source.model.visual.transformer.resblocks)) if source_is_vit else 0
        target_depth = int(len(clf_target.model.visual.transformer.resblocks)) if target_is_vit else 0
        if blockext_like_method and (not source_is_vit or not target_is_vit):
            raise ValueError(
                f"Method '{method_name}' requires ViT source/target visual encoders for its block-extension "
                "preprocess (ResNet visual encoders are not supported by that path)."
            )
        run_block_extension_prestep = bool(
            blockext_like_method and block_extension_enabled and source_depth < target_depth
        )
        if blockext_like_method and block_extension_enabled and source_depth > target_depth:
            raise ValueError(
                "Block extension preprocess only supports growing the smaller source network. "
                f"Got source depth {source_depth} > target depth {target_depth}."
            )
        if blockext_like_method:
            if run_block_extension_prestep:
                print(
                    "Block extension preprocess: enabled "
                    f"(source_depth={source_depth} -> target_depth={target_depth}, "
                    f"split={block_extension_cfg.calibration_split}, "
                    f"n_batches_act={block_extension_cfg.n_batches_act})."
                )
            else:
                reason = "disabled by config"
                if not block_extension_enabled:
                    reason = "disabled by config"
                elif source_depth == target_depth:
                    reason = "source/target depth already match"
                print(
                    "Block extension preprocess: skipped "
                    f"({reason}, source_depth={source_depth}, target_depth={target_depth})."
                )

        attn_patch_cfg_raw = cfg.get("attn_patch_cfg", None)
        if attn_patch_cfg_raw is not None and not isinstance(attn_patch_cfg_raw, dict):
            raise ValueError("config['attn_patch_cfg'] must be a dict when provided.")
        patch_attn_before_rebase = bool(cfg.get("patched_attn", attn_patch_cfg_raw is not None))
        attn_patch_cfg = normalize_attn_patch_cfg(attn_patch_cfg_raw) if patch_attn_before_rebase else None

        if patch_attn_before_rebase:
            print(f"Patching source/target attention before rebase: {attn_patch_cfg}")
            source_base_sd = to_cpu_fp32(
                patch_base_for_attn(
                    clf=clf_source,
                    base_ckpt=None,
                    strict_load=strict_load,
                    attn_patch_cfg=attn_patch_cfg,
                )
            )
            target_base_sd = to_cpu_fp32(
                patch_base_for_attn(
                    clf=clf_target,
                    base_ckpt=None,
                    strict_load=strict_load,
                    attn_patch_cfg=attn_patch_cfg,
                )
            )
        else:
            source_base_sd = to_cpu_fp32({k: v for k, v in clf_source.model.state_dict().items()})
            target_base_sd = to_cpu_fp32({k: v for k, v in clf_target.model.state_dict().items()})

        use_humanized_classnames = not bool(cfg.get("no_humanize", True))
        print(f"Classname mode: {'humanized' if use_humanized_classnames else 'raw'}")
        print(f"Rebase method: {method_label}")

        per_task: list[dict[str, Any]] = []
        transported_deltas: list[dict[str, torch.Tensor]] = []
        original_deltas: list[dict[str, torch.Tensor]] = []
        transport_timings: dict[str, dict[str, float]] = {}
        transported_artifacts: dict[str, list[str]] = {}
        block_extension_eval_rows: list[dict[str, Any]] = []

        transfusion_prepared: dict[str, Any] | None = None
        steer_prepared_by_task: dict[str, dict[str, Any]] = {}
        steer_eval_basis_mismatch = False
        # Per-task probed heads, consumed by _eval_task through
        # eval_task_top1(text_features=...) in place of the zero-shot head.
        probe_heads: dict[str, torch.Tensor] = {}

        # Defined before the task loop because linear probing needs it too, not
        # only the alpha-sweep closures further down.
        def _load_into_target_model(sd: dict[str, torch.Tensor]) -> None:
            if transfusion_mode:
                method.load_into_target_visual(clf_target, sd, strict=False)
            else:
                load_into_model(clf_target.model, sd, strict=strict_load)

        for task in tasks:
            hf_path, hf_config, split_map = suite.resolver(task)
            hf_ds = load_hf_splits(hf_path, config=hf_config, requested_splits=tuple(dict.fromkeys(split_map.values())))

            loaders = build_vision_loaders(
                hf_ds=hf_ds,
                hf_path=hf_path,
                preprocess=clf_target.preprocess,
                # MR_SVHN_PREPROCESS_SCOPE=source: only A's loaders get the custom SVHN pipeline.
                svhn_custom_preprocess=False if svhn_preprocess_scope() == "source" else None,
                ft_epochs=1,
                split_map=split_map,
                batch_size=int(cfg.get("batch_size", 128)),
                num_workers=int(cfg.get("num_workers", 6)),
                pin_memory=True,
                val_fraction=float(cfg.get("val_fraction", 0.1)),
                # Fixed on purpose, independent of cfg["seed"]: the val/test carve
                # must stay identical across a seed sweep (e.g. gradfix's
                # grad_imgs_per_class few-shot draws, or theseus/steer's own
                # method_params.seed calibration draws) so runs are only
                # comparing different calibration samples against the same
                # held-out data, not also reshuffling what's held out.
                seed=_VAL_TEST_SPLIT_SEED,
            )

            classnames = list(loaders.classnames)
            if use_humanized_classnames:
                classnames = [humanize(c) for c in classnames]

            templates = get_templates(task)
            if not templates:
                raise ValueError(f"get_templates('{task}') returned empty list")

            build_cfg_task = OpenClipBuildConfig(
                model_name=target_cfg.model_name,
                pretrained=target_cfg.pretrained,
                device=target_cfg.device,
                dtype=target_cfg.dtype,
                prompt_templates=templates,
            )
            source_build_cfg_task = OpenClipBuildConfig(
                model_name=source_cfg.model_name,
                pretrained=source_cfg.pretrained,
                device=source_cfg.device,
                dtype=source_cfg.dtype,
                prompt_templates=templates,
            )

            per_task.append(
                {
                    "task": task,
                    "loaders": loaders,
                    "classnames": classnames,
                    "build_cfg_task": build_cfg_task,
                }
            )

            source_loaders = None
            if theseus_like_method or transfusion_mode or bico_mode or steer_mode:
                source_loaders = build_vision_loaders(
                    hf_ds=hf_ds,
                    hf_path=hf_path,
                    preprocess=clf_source.preprocess,
                    ft_epochs=1,
                    split_map=split_map,
                    batch_size=int(cfg.get("batch_size", 128)),
                    num_workers=int(cfg.get("num_workers", 6)),
                    pin_memory=True,
                    val_fraction=float(cfg.get("val_fraction", 0.1)),
                    seed=_VAL_TEST_SPLIT_SEED,
                )

            task_source_base_sd = source_base_sd

            source_base_model_task: torch.nn.Module | None = None
            source_ft_model_task: torch.nn.Module | None = None
            if blockext_like_method and (run_block_extension_prestep or block_extension_eval_enabled):
                source_base_model_task = deepcopy(clf_source.model)
                source_ft_model_task = deepcopy(clf_source.model)
                load_into_model(source_base_model_task, source_base_sd, strict=False)
                load_into_model(source_ft_model_task, source_base_sd, strict=False)
                load_into_model(source_ft_model_task, load_ckpt(str(tuned_by_task[task])), strict=False)

            if block_extension_eval_enabled and source_loaders is not None:
                eval_row: dict[str, Any] = {
                    "task": task,
                    "split": block_extension_eval_split,
                    "first_n_batches": (
                        int(block_extension_eval_first_n_batches)
                        if block_extension_eval_first_n_batches is not None
                        else None
                    ),
                    "extension_applied": bool(run_block_extension_prestep),
                }
                if source_base_model_task is None or source_ft_model_task is None:
                    raise RuntimeError("Block-extension eval requested but source task models were not initialized.")

                if run_block_extension_prestep:
                    zero_pre = _evaluate_source_model_top1(
                        model=source_base_model_task,
                        clf_source=clf_source,
                        loaders_obj=source_loaders,
                        classnames_task=classnames,
                        source_build_cfg_task=source_build_cfg_task,
                        split=block_extension_eval_split,
                        first_n_batches=block_extension_eval_first_n_batches,
                        device=device,
                    )
                    ft_pre = _evaluate_source_model_top1(
                        model=source_ft_model_task,
                        clf_source=clf_source,
                        loaders_obj=source_loaders,
                        classnames_task=classnames,
                        source_build_cfg_task=source_build_cfg_task,
                        split=block_extension_eval_split,
                        first_n_batches=block_extension_eval_first_n_batches,
                        device=device,
                    )
                    eval_row["zero_shot_pre"] = float(zero_pre)
                    eval_row["ft_pre"] = float(ft_pre)
                else:
                    zero_curr = _evaluate_source_model_top1(
                        model=source_base_model_task,
                        clf_source=clf_source,
                        loaders_obj=source_loaders,
                        classnames_task=classnames,
                        source_build_cfg_task=source_build_cfg_task,
                        split=block_extension_eval_split,
                        first_n_batches=block_extension_eval_first_n_batches,
                        device=device,
                    )
                    ft_curr = _evaluate_source_model_top1(
                        model=source_ft_model_task,
                        clf_source=clf_source,
                        loaders_obj=source_loaders,
                        classnames_task=classnames,
                        source_build_cfg_task=source_build_cfg_task,
                        split=block_extension_eval_split,
                        first_n_batches=block_extension_eval_first_n_batches,
                        device=device,
                    )
                    eval_row["zero_shot"] = float(zero_curr)
                    eval_row["ft"] = float(ft_curr)

                block_extension_eval_rows.append(eval_row)

            if run_block_extension_prestep:
                if source_loaders is None:
                    raise ValueError("Block extension preprocess requires source_loaders for calibration.")
                if source_base_model_task is None or source_ft_model_task is None:
                    raise RuntimeError("Block extension preprocess expected initialized source task models.")

                calibration_loader = select_loader(
                    block_extension_cfg.calibration_split,
                    train_loader=source_loaders.train,
                    test_loader=source_loaders.test,
                    val_loader=source_loaders.val,
                )
                final_depth = run_block_extension(
                    source_base_model=source_base_model_task,
                    source_ft_model=source_ft_model_task,
                    calibration_loader=calibration_loader,
                    target_layers_total=target_depth,
                    config=block_extension_cfg,
                    device=device,
                )
                if final_depth != target_depth:
                    raise RuntimeError(
                        f"Block extension preprocess failed for task '{task}': "
                        f"final_depth={final_depth}, expected={target_depth}."
                    )

                task_source_base_sd = to_cpu_fp32({k: v for k, v in source_base_model_task.state_dict().items()})
                task_source_ft_sd = to_cpu_fp32({k: v for k, v in source_ft_model_task.state_dict().items()})
                task_delta = TaskVector.from_checkpoints(
                    task_source_base_sd,
                    task_source_ft_sd,
                    strict=False,
                    key_filter=_visual_only_filter,
                ).delta

                if block_extension_eval_enabled:
                    zero_post = _evaluate_source_model_top1(
                        model=source_base_model_task,
                        clf_source=clf_source,
                        loaders_obj=source_loaders,
                        classnames_task=classnames,
                        source_build_cfg_task=source_build_cfg_task,
                        split=block_extension_eval_split,
                        first_n_batches=block_extension_eval_first_n_batches,
                        device=device,
                    )
                    ft_post = _evaluate_source_model_top1(
                        model=source_ft_model_task,
                        clf_source=clf_source,
                        loaders_obj=source_loaders,
                        classnames_task=classnames,
                        source_build_cfg_task=source_build_cfg_task,
                        split=block_extension_eval_split,
                        first_n_batches=block_extension_eval_first_n_batches,
                        device=device,
                    )
                    last_row = block_extension_eval_rows[-1]
                    last_row["zero_shot_post"] = float(zero_post)
                    last_row["ft_post"] = float(ft_post)
                    print(
                        f"  {task}: source target-dataset eval "
                        f"zero_shot {last_row['zero_shot_pre']:.6f}->{zero_post:.6f} "
                        f"ft {last_row['ft_pre']:.6f}->{ft_post:.6f}"
                    )
                    run_logger.log_event(
                        "block_extension_eval",
                        metrics={
                            f"block_extension/eval/{task}/zero_shot_pre": float(last_row["zero_shot_pre"]),
                            f"block_extension/eval/{task}/zero_shot_post": float(zero_post),
                            f"block_extension/eval/{task}/ft_pre": float(last_row["ft_pre"]),
                            f"block_extension/eval/{task}/ft_post": float(ft_post),
                        },
                        context=last_row,
                    )
                print(
                    f"  {task}: block extension preprocess completed "
                    f"(source_depth={source_depth} -> {final_depth}, delta_keys={len(task_delta)})."
                )
            elif block_extension_eval_enabled and block_extension_eval_rows:
                last_row = block_extension_eval_rows[-1]
                print(
                    f"  {task}: source target-dataset eval "
                    f"zero_shot={last_row['zero_shot']:.6f} ft={last_row['ft']:.6f}"
                )
                run_logger.log_event(
                    "block_extension_eval",
                    metrics={
                        f"block_extension/eval/{task}/zero_shot": float(last_row["zero_shot"]),
                        f"block_extension/eval/{task}/ft": float(last_row["ft"]),
                    },
                    context=last_row,
                )

            if not run_block_extension_prestep:
                if transfusion_mode:
                    if transfusion_prepared is None:
                        transfusion_prepared = method.prepare(
                            clf_source=clf_source,
                            clf_target=clf_target,
                            source_loaders=source_loaders,
                            classnames=classnames,
                            source_build_cfg=source_build_cfg_task,
                            device=device,
                            seed=int(cfg.get("seed", 42)),
                            **method_params,
                        )
                        source_base_sd = transfusion_prepared["source_base_sd"]
                        target_base_sd = transfusion_prepared["target_base_sd"]
                        clf_target.model = transfusion_prepared["target_model_patched"]
                        if transfusion_prepared.get("sanity_check_pre") is not None:
                            print(
                                f"  TransFusion perm sanity (once): "
                                f"{transfusion_prepared['sanity_check_pre']:.6f} -> "
                                f"{transfusion_prepared['sanity_check_post']:.6f} "
                                f"(delta={transfusion_prepared['sanity_check_post'] - transfusion_prepared['sanity_check_pre']:+.6f})"
                            )
                            run_logger.log_event(
                                "transfusion_perm_sanity",
                                metrics={
                                    f"transfusion/{task}/source_zeroshot": float(transfusion_prepared["sanity_check_pre"]),
                                    f"transfusion/{task}/permuted_zeroshot": float(transfusion_prepared["sanity_check_post"]),
                                    f"transfusion/{task}/perm_delta": float(
                                        transfusion_prepared["sanity_check_post"] - transfusion_prepared["sanity_check_pre"]
                                    ),
                                },
                                context={"task": task},
                            )

                    tuned_sd = method.load_task_checkpoint(
                        str(tuned_by_task[task]),
                        transfusion_prepared["source_model_unpatched"],
                    )
                    task_delta = method.compute_task_delta(tuned_sd, source_base_sd)
                elif steer_mode:
                    # steer never touches weights: it needs a live finetuned source
                    # classifier (not just a raw state-dict delta) to run forward
                    # passes through during feature collection. Align the checkpoint
                    # to the source keyspace first and verify it actually loaded:
                    # a silent strict=False no-op would leave the "finetuned" source
                    # identical to the pretrained one, making delta_A zero and every
                    # steer result meaningless.
                    ckpt_path = str(tuned_by_task[task])
                    clf_source_finetuned = deepcopy(clf_source)
                    source_model_sd = clf_source_finetuned.model.state_dict()
                    raw_ckpt = load_ckpt(ckpt_path)
                    aligned = align_to_base_keys(raw_ckpt, source_model_sd)
                    if not aligned and is_linearized_checkpoint(raw_ckpt):
                        # steer4rebase saves tangent-space finetunes as
                        # LinearizedModelV2: positionally-indexed params0/delta
                        # ParameterLists, not a CLIP state dict. Rebuild the
                        # absolute weights as params0[i] + delta[i].
                        aligned = reconstruct_linearized_checkpoint(raw_ckpt, clf_source_finetuned.model)
                        print(f"  {task}: reconstructed {len(aligned)} weights from a linearized (params0+delta) checkpoint")
                    if not aligned:
                        raise ValueError(
                            f"No tensors from tuned checkpoint aligned to source model keys for task '{task}': {ckpt_path}."
                        )
                    # Count differences *before* loading: state_dict() hands back
                    # references to the live parameters, which load_into_model
                    # overwrites in place, so comparing afterwards would compare
                    # the loaded values against themselves and always find zero.
                    changed = sum(
                        1
                        for k, v in aligned.items()
                        if not torch.equal(
                            v.detach().cpu().to(source_model_sd[k].dtype),
                            source_model_sd[k].detach().cpu(),
                        )
                    )
                    if changed == 0:
                        raise ValueError(
                            f"Tuned checkpoint for task '{task}' is identical to the source base model "
                            f"({len(aligned)} keys aligned, none differ): {ckpt_path}. steer would transport "
                            f"a zero delta."
                        )
                    load_into_model(clf_source_finetuned.model, aligned, strict=False)
                    print(f"  {task}: source finetuned checkpoint aligned ({len(aligned)} keys, {changed} differ from base)")
                    tuned_sd = {}
                    task_delta = {}
                else:
                    ckpt_path = str(tuned_by_task[task])
                    sd = load_ckpt(ckpt_path)
                    aligned = align_to_base_keys(sd, source_base_sd)
                    if not aligned:
                        raise ValueError(
                            f"No tensors from tuned checkpoint aligned to source base keys for task '{task}': {ckpt_path}. "
                            f"{'The base model was attention-patched before rebase, so the checkpoint must use the same patched keyspace.' if patch_attn_before_rebase else ''}"
                        )
                    tuned_sd = to_cpu_fp32(aligned)
                    task_delta = TaskVector.from_checkpoints(
                        source_base_sd,
                        tuned_sd,
                        strict=False,
                        key_filter=_visual_only_filter,
                    ).delta

                if steer_mode:
                    print(f"Loaded finetuned source classifier for '{task}' (steer feature-space regime)")
                else:
                    n_keys = len(tuned_sd)
                    print(f"Loaded tuned checkpoint for '{task}' ({n_keys} keys)")

            print(f"\n--- Transporting '{task}' with method '{method.name}' ---")
            if torch.cuda.is_available() and device != "cpu":
                torch.cuda.reset_peak_memory_stats()
            prepare_started = time.perf_counter()

            if method_name == "gradfix":
                from ..models.grad_recipes import clip_contrastive_recipe

                grad_loader = build_grad_dataloader(
                    loaders.train,
                    loaders.train.dataset,
                    grad_batch_size=grad_batch_size,
                    grad_imgs_per_class=grad_imgs_per_class,
                    grad_num_batches=grad_num_batches,
                    num_workers=int(cfg.get("num_workers", 6)),
                    seed=int(cfg.get("seed", 42)),
                )
                recipe = clip_contrastive_recipe(
                    clf_target,
                    classnames,
                    build_cfg_task,
                    device=device,
                    reduction="none" if str(method_params.get("vote", "mean")) in {"majority", "max"} else "mean",
                )
                prepared = method.prepare(
                    target_model=clf_target.model,
                    target_dataloader=grad_loader,
                    recipe=recipe,
                    device=device,
                    **method_params,
                )
            elif theseus_like_method:
                source_model_for_theseus = deepcopy(clf_source.model)
                target_model_for_theseus = deepcopy(clf_target.model)
                load_into_model(source_model_for_theseus, task_source_base_sd, strict=False)
                load_into_model(target_model_for_theseus, target_base_sd, strict=False)

                prepared = method.prepare(
                    source_model=source_model_for_theseus,
                    target_model=target_model_for_theseus,
                    source_dataloader=source_loaders.train,
                    target_dataloader=loaders.train,
                    target_base=target_base_sd,
                    delta=task_delta,
                    device=device,
                    **method_params,
                )
            elif bico_mode:
                from ..models.grad_recipes import clip_contrastive_recipe

                if run_block_extension_prestep and source_base_model_task is not None:
                    source_model_for_bico = source_base_model_task
                else:
                    source_model_for_bico = deepcopy(clf_source.model)
                    load_into_model(source_model_for_bico, task_source_base_sd, strict=False)
                target_model_for_bico = deepcopy(clf_target.model)
                load_into_model(target_model_for_bico, target_base_sd, strict=False)

                source_recipe = clip_contrastive_recipe(
                    clf_source,
                    classnames,
                    source_build_cfg_task,
                    device=device,
                )
                target_recipe = clip_contrastive_recipe(
                    clf_target,
                    classnames,
                    build_cfg_task,
                    device=device,
                )

                prepared = method.prepare(
                    source_model=source_model_for_bico,
                    target_model=target_model_for_bico,
                    source_dataloader=source_loaders.train,
                    target_dataloader=loaders.train,
                    source_recipe=source_recipe,
                    target_recipe=target_recipe,
                    target_base=target_base_sd,
                    delta=task_delta,
                    device=device,
                    **method_params,
                )
                del source_model_for_bico, target_model_for_bico, source_recipe, target_recipe
            elif steer_mode:
                steer_source_tag = f"{source_cfg.model_name}_{source_cfg.pretrained}"
                steer_target_tag = f"{target_cfg.model_name}_{target_cfg.pretrained}"
                steer_method_params = dict(method_params)
                steer_seed = int(steer_method_params.pop("seed", cfg.get("seed", 42)))
                prepared = method.prepare(
                    clf_source=clf_source_finetuned,
                    clf_source_pretrained=clf_source,
                    clf_target=clf_target,
                    source_loaders=source_loaders,
                    target_loaders=loaders,
                    classnames=classnames,
                    task=task,
                    source_build_cfg_task=source_build_cfg_task,
                    build_cfg_task=build_cfg_task,
                    device=device,
                    source_tag=steer_source_tag,
                    target_tag=steer_target_tag,
                    seed=steer_seed,
                    **steer_method_params,
                )
                steer_prepared_by_task[task] = prepared
                if ood_evaluator is not None:
                    ood_row = ood_evaluator.evaluate_task(
                        task, clf_source_finetuned, clf_target, prepared, alpha=float(cfg.get("alpha", 1.0)),
                        source_checkpoint=str(tuned_by_task[task]),
                    )
                    if prepared.get("stage_2_strategy") in {"global_ridge", "concat_ridge", "block_ridge", "proj_ridge"} and float(cfg.get("alpha", 1.0)) == 1.0:
                        diagnostics = prepared["diagnostics"]
                        ood_row.update(
                            id_b_pretrained=diagnostics["stage0_test_acc"],
                            id_b_rebased=diagnostics["stage2_test_acc"],
                        )
                    print(f"ImageNet sample OOD ({task}): {ood_row}")
                    run_logger.log_event("imagenet_ood_task_end", metrics=ood_row, context={"task": task})
                    # Persist completed tasks even if a later dataset fails.
                    run_logger.log_summary({"imagenet_ood": ood_evaluator.summary()})
                if prepared.get("eval_basis_mismatch"):
                    steer_eval_basis_mismatch = True
            else:
                prepared = transfusion_prepared

            prepare_seconds = time.perf_counter() - prepare_started
            if torch.cuda.is_available() and device != "cpu":
                torch.cuda.synchronize()
                peak_memory_bytes = float(torch.cuda.max_memory_allocated())
            else:
                peak_memory_bytes = 0.0

            transport_started = time.perf_counter()
            transported_delta = method.transport(
                source_base=task_source_base_sd,
                target_base=target_base_sd,
                delta=task_delta,
                strict=strict_load,
                prepared=prepared,
                **method_params,
            )
            if torch.cuda.is_available() and device != "cpu":
                torch.cuda.synchronize()
            transport_timings[task] = {
                "prepare_seconds": prepare_seconds,
                "transport_seconds": time.perf_counter() - transport_started,
                "peak_memory_allocated_bytes": peak_memory_bytes,
            }
            transported_deltas.append(transported_delta)
            original_deltas.append(task_delta)
            print(f"  {task}: transported delta computed for {len(transported_delta)} params")
            run_logger.log_event(
                "transport_task_end",
                metrics={f"rebase/{task}/transported_param_count": float(len(transported_delta))},
                context={"task": task, "method": method.name},
            )

            if linear_probe_head:
                probe_alpha = float(cfg.get("alpha", 1.0))
                # The backbone the probe trains on must be the one the eval loop
                # will score: the transported delta at this run's alpha for a
                # weight-space method, the untouched base under steer (which
                # applies its correction as a forward wrapper instead).
                if steer_mode:
                    _load_into_target_model(target_base_sd)
                else:
                    probe_backbone_sd = axpy_state_dict(target_base_sd, transported_delta, alpha=probe_alpha)
                    _load_into_target_model(probe_backbone_sd)
                    del probe_backbone_sd

                # Start from this task's zero-shot head: it is what steer's
                # Stage 1 fit its correction through, and it makes the probe's
                # epoch-0 line equal to the zero-shot accuracy.
                clf_target.build_zeroshot_text_features(
                    list(classnames), build_cfg_task, cache_dir="src/.cache/zs_cache", force_rebuild=False
                )
                probe_loader = build_grad_dataloader(
                    loaders.train,
                    loaders.train.dataset,
                    grad_imgs_per_class=linear_probe_shots,
                    num_workers=int(cfg.get("num_workers", 6)),
                    seed=int(cfg.get("seed", 42)),
                )
                print(
                    f"  {task}: linear-probing the zero-shot head on "
                    f"{len(probe_loader.dataset)} support images ({linear_probe_shots}/class)"
                )
                probe_eval_loaders = {"support": probe_loader, "val": loaders.val, "test": loaders.test}

                # steer applies its correction as a forward wrapper, so the probe
                # must train with that wrapper active -- every other method has
                # already baked its transport into the weights loaded above.
                probe_ctx: Any = (
                    steer_correction_context(clf_target, prepared, alpha=probe_alpha)
                    if steer_mode
                    else contextlib.nullcontext()
                )
                with probe_ctx:
                    probe_heads[task] = train_zeroshot_head_probe(
                        clf_target,
                        probe_loader,
                        device=device,
                        lr=linear_probe_lr,
                        steps=linear_probe_epochs,
                        eval_loaders=probe_eval_loaders,
                        log_every=linear_probe_log_every,
                        log_prefix=f"  [probe:{task}]",
                    )

            save_transport_dir = cfg.get("save_transported_tvs_dir", None)
            if save_transport_dir and not steer_mode:
                os.makedirs(save_transport_dir, exist_ok=True)
                native_path = os.path.join(save_transport_dir, f"{task}_{method.name}_transported_native.pt")
                legacy_path = os.path.join(save_transport_dir, f"{task}_{method.name}_transported_legacy_visual.pt")
                legacy_no_conv1_path = os.path.join(
                    save_transport_dir, f"{task}_{method.name}_transported_legacy_visual_no_conv1.pt"
                )
                torch.save(to_cpu_fp32(transported_delta), native_path)
                torch.save(_legacy_visual_delta(transported_delta), legacy_path)
                torch.save(_legacy_visual_delta(transported_delta, drop_conv1=True), legacy_no_conv1_path)
                print(f"  {task}: saved transported TV -> {native_path}")
                print(f"  {task}: saved legacy visual TV -> {legacy_path}")
                print(f"  {task}: saved legacy visual TV without conv1 -> {legacy_no_conv1_path}")
                transported_artifacts[task] = [native_path, legacy_path, legacy_no_conv1_path]

        if cfg.get("ood_only", False):
            run_logger.log_summary({
                "suite": suite_name, "tasks": tasks, "method": method.name,
                "alpha": float(cfg.get("alpha", 1.0)), "imagenet_ood": ood_evaluator.summary(),
            })
            run_logger.finish("success")
            return

        rebased_deltas = [_scale_delta(d, w) for d, w in zip(transported_deltas, merge_weights, strict=True)]
        untransported_deltas = [_scale_delta(d, w) for d, w in zip(original_deltas, merge_weights, strict=True)]
        print(f"Prepared {len(tasks)} transported deltas (task-independent alpha mode)")

        can_eval_untransported_by_task: list[bool] = []
        for task_name, delta_sd in zip(tasks, untransported_deltas, strict=True):
            if steer_mode:
                # steer never produces a weight-space delta, so there is no
                # "untransported" baseline concept -- always fall back to
                # target zeroshot (uncorrected B), which is the correct
                # baseline semantics for feature-space steering.
                can_eval_untransported_by_task.append(False)
                print(f"Untransported baseline for '{task_name}': not applicable (steer method).")
                continue
            enabled, issues = _check_untransported_compatibility(target_base_sd, delta_sd)
            can_eval_untransported_by_task.append(enabled)
            if enabled:
                print(f"Untransported baseline for '{task_name}': enabled.")
            else:
                print(f"Untransported baseline for '{task_name}': skipped (incompatible with target model).")
                for msg in issues[:3]:
                    print(f"  - {msg}")
                if len(issues) > 3:
                    print(f"  - ... and {len(issues) - 3} more incompatibilities")

        def _eval_task(item: dict[str, Any], split: str) -> float:
            # Under linear probing the probed head replaces the zero-shot one for
            # *both* baseline and rebased columns, exactly as a task_heads file
            # would: the head is held fixed so the columns isolate what the
            # transport/correction did, not a change of classifier.
            return float(
                eval_task_top1(
                    clf=clf_target,
                    loaders=item["loaders"],
                    classnames=list(item["classnames"]),
                    build_cfg_task=item["build_cfg_task"],
                    device=device,
                    split=split,
                    text_features=probe_heads.get(str(item["task"])),
                )
            )

        def _eval_all_tasks(split: str) -> list[float]:
            return [_eval_task(item, split) for item in per_task]

        if all(can_eval_untransported_by_task):
            baseline_label = "untransported"
        elif any(can_eval_untransported_by_task):
            baseline_label = "mixed_baseline"
        else:
            baseline_label = "target_zeroshot"
        result_label = "rebased"
        task_col = max(max((len(str(item["task"])) for item in per_task), default=4), len("task"), len("avg"))
        metric_col = max(12, len(baseline_label) + 2, len(result_label) + 2, len("norm") + 2)

        baseline_cache_zeroshot: dict[str, list[float]] = {}

        if steer_eval_basis_mismatch:
            print(
                "\n"
                "!!! steer: the cached features/head come from a different model than the one evaluated here.\n"
                "!!! The 'rebased' column below is measured against a different classifier and is MEANINGLESS.\n"
                "!!! Use the cached-space diagnostics printed above (they are what run.py reports), or rebuild\n"
                "!!! the cache from this config's models with force_recompute_features=true.\n"
            )

        if baseline_label == "untransported":
            print("Using untransported baseline evaluation for all tasks.")
        elif baseline_label == "mixed_baseline":
            print("Using mixed baseline evaluation: untransported where compatible, target zeroshot otherwise.")
        else:
            print("Using target zeroshot baseline for all tasks.")

        def _eval_zeroshot_all_tasks(split: str) -> list[float]:
            if split not in baseline_cache_zeroshot:
                _load_into_target_model(target_base_sd)
                baseline_cache_zeroshot[split] = _eval_all_tasks(split)
            return list(baseline_cache_zeroshot[split])

        def _eval_baseline_task(split: str, idx: int, alpha: float) -> float:
            if can_eval_untransported_by_task[idx]:
                baseline_sd = axpy_state_dict(target_base_sd, untransported_deltas[idx], alpha=float(alpha))
                _load_into_target_model(baseline_sd)
                del baseline_sd
                return _eval_task(per_task[idx], split)
            return _eval_zeroshot_all_tasks(split)[idx]

        def _eval_baseline_task_indices(split: str, indices: list[int], alpha: float) -> dict[int, float]:
            return {idx: _eval_baseline_task(split, idx, alpha) for idx in indices}

        def _eval_rebased_task_indices(split: str, indices: list[int], alpha: float) -> dict[int, float]:
            if steer_mode:
                # No weight-space delta to axpy in: reset to the plain target
                # base, then apply the learned correction as a forward-pass
                # wrapper for the duration of each task's evaluation.
                _load_into_target_model(target_base_sd)
                out: dict[int, float] = {}
                for idx in indices:
                    task_name = per_task[idx]["task"]
                    prepared = steer_prepared_by_task[task_name]
                    with steer_correction_context(clf_target, prepared, alpha=float(alpha)):
                        out[idx] = _eval_task(per_task[idx], split)
                return out

            out = {}
            for idx in indices:
                rebase_sd_task = axpy_state_dict(target_base_sd, rebased_deltas[idx], alpha=float(alpha))
                _load_into_target_model(rebase_sd_task)
                del rebase_sd_task
                out[idx] = _eval_task(per_task[idx], split)
            return out

        if alpha_selection == "shared":
            best_rebase_avg = float("-inf")
            best_baseline_avg = float("-inf")
            best_alpha = float(positive_alphas[0] if positive_alphas else alphas[0])
            # When every task's baseline is target_zeroshot (untransported infeasible),
            # the baseline is alpha-independent — keep best_baseline_alpha at 0.0 so
            # the summary does not report a spurious non-zero value.
            has_untransported = any(can_eval_untransported_by_task)
            best_baseline_alpha = (
                float(positive_alphas[0] if positive_alphas else alphas[0]) if has_untransported else 0.0
            )
            sweep_results: list[dict[str, Any]] = []
            shared_bad_steps = 0

            for alpha in alphas:
                print(f"\n=== alpha {alpha:.3f} — {method_label} (split: {alpha_search_split}, mode: shared) ===")

                idxs = list(range(len(per_task)))
                baseline_by_idx = _eval_baseline_task_indices(alpha_search_split, idxs, float(alpha))
                rebase_by_idx = _eval_rebased_task_indices(alpha_search_split, idxs, float(alpha))
                baseline_accs = [baseline_by_idx[i] for i in idxs]
                rebase_accs = [rebase_by_idx[i] for i in idxs]

                print(
                    f"  {'task':<{task_col}}  {baseline_label:>{metric_col}}  {result_label:>{metric_col}}  {'norm':>{metric_col}}"
                )
                print(f"  {'-' * task_col}  {'-' * metric_col}  {'-' * metric_col}  {'-' * metric_col}")
                for i, item in enumerate(per_task):
                    task_name = item["task"]
                    baseline_acc = baseline_accs[i]
                    rebase_acc = rebase_accs[i]
                    norm = _norm_acc(rebase_acc, baseline_acc)
                    print(
                        f"  {task_name:<{task_col}}  {baseline_acc:>{metric_col}.6f}  {rebase_acc:>{metric_col}.6f}  {norm:>{metric_col}.6f}"
                    )

                avg_rebase = average_scores(rebase_accs)
                avg_baseline = _average_defined(baseline_accs)
                avg_norm = _average_defined([_norm_acc(r, b) for r, b in zip(rebase_accs, baseline_accs, strict=True)])
                print(f"  {'-' * task_col}  {'-' * metric_col}  {'-' * metric_col}  {'-' * metric_col}")
                print(
                    f"  {'avg':<{task_col}}  {avg_baseline:>{metric_col}.6f}  {avg_rebase:>{metric_col}.6f}  {avg_norm:>{metric_col}.6f}"
                )

                sweep_results.append(
                    {
                        "alpha": float(alpha),
                        "baseline_accs": baseline_accs,
                        "rebase_accs": rebase_accs,
                    }
                )
                run_logger.log_event(
                    "alpha_eval_end",
                    metrics={
                        "alpha/value": float(alpha),
                        "alpha/avg_acc": float(avg_rebase),
                        "alpha/avg_norm_acc": float(avg_norm),
                    },
                    context={
                        "baseline_label": baseline_label,
                        "per_task_baseline": {item["task"]: float(baseline_accs[i]) for i, item in enumerate(per_task)},
                        "per_task_rebased": {item["task"]: float(rebase_accs[i]) for i, item in enumerate(per_task)},
                    },
                )

                if float(alpha) > 0.0:
                    eps = 1e-12
                    # Track baseline best alpha independently of rebased best alpha,
                    # but only when there is at least one untransported baseline task
                    # (otherwise the baseline is target_zeroshot and alpha-independent).
                    if has_untransported:
                        if avg_baseline != avg_baseline:  # NaN guard
                            avg_baseline_for_track = float("-inf")
                        else:
                            avg_baseline_for_track = float(avg_baseline)
                        if avg_baseline_for_track > best_baseline_avg + eps:
                            best_baseline_avg = avg_baseline_for_track
                            best_baseline_alpha = float(alpha)

                    if avg_rebase > best_rebase_avg + eps:
                        best_rebase_avg = avg_rebase
                        best_alpha = float(alpha)
                        shared_bad_steps = 0
                    elif avg_rebase + eps >= best_rebase_avg:
                        shared_bad_steps = 0
                    elif len(positive_alphas) > 1:
                        shared_bad_steps += 1
                        print(
                            f"  (alpha={alpha:.3f} fell below best shared avg {best_rebase_avg:.6f}; "
                            f"bad_steps={shared_bad_steps}/{alpha_patience + 1})"
                        )
                        if shared_bad_steps > alpha_patience:
                            break

            print("\n=== Alpha search summary (shared) ===")
            for r in sweep_results:
                a = r["alpha"]
                avg_r = average_scores(r["rebase_accs"])
                avg_b = _average_defined(r["baseline_accs"])
                print(f"  alpha={a:.3f}  {baseline_label}={avg_b:.6f}  {result_label}={avg_r:.6f}")
            print(
                f"\nBest alpha: rebase={best_alpha:.3f} (avg rebased val acc={best_rebase_avg:.6f}) | "
                f"baseline={best_baseline_alpha:.3f} (avg baseline val acc={best_baseline_avg:.6f})"
            )

            print(
                f"\n(Re-running on test split: rebase at alpha={best_alpha:.3f}, baseline at alpha={best_baseline_alpha:.3f})"
            )
            all_indices = list(range(len(per_task)))
            baseline_test_by_idx = _eval_baseline_task_indices("test", all_indices, float(best_baseline_alpha))
            rebase_test_by_idx = _eval_rebased_task_indices("test", all_indices, float(best_alpha))
            baseline_test_accs = [baseline_test_by_idx[i] for i in all_indices]
            rebase_test_accs = [rebase_test_by_idx[i] for i in all_indices]
            selected_alpha_by_task = [float(best_alpha)] * len(per_task)
            selected_baseline_alpha_by_task = [float(best_baseline_alpha)] * len(per_task)

        else:
            tracker = PerTaskAlphaTracker(
                task_names=[str(item["task"]) for item in per_task],
                initial_alpha=float(positive_alphas[0] if positive_alphas else alphas[0]),
                patience=alpha_patience,
            )
            # For tasks where the untransported baseline is infeasible (different
            # architecture / shape), the baseline is target_zeroshot and
            # alpha-independent. Pre-seed the secondary tracker so
            # best_secondary_alpha stays at 0.0 and the secondary stream never
            # participates in alpha optimization for these tasks.
            for idx in range(len(per_task)):
                if not can_eval_untransported_by_task[idx]:
                    baseline_val = _eval_baseline_task(alpha_search_split, idx, 0.0)
                    tracker.best_secondary_alpha[idx] = 0.0
                    tracker.best_secondary_acc[idx] = baseline_val
                    tracker.secondary_active[idx] = False
            sweep_results = []

            for alpha in alphas:
                # The baseline may keep being swept after the rebased has early-stopped
                # a task, so we evaluate the union of primary- and secondary-active tasks
                # and decouple the two streams' early stopping.
                eval_indices = tracker.eval_active_indices()
                if not eval_indices:
                    print("\nAll tasks have early-stopped on both streams; ending per-task alpha sweep.")
                    break

                primary_indices = set(tracker.primary_active_indices())
                print(f"\n=== alpha {alpha:.3f} — {method_label} (split: {alpha_search_split}, mode: per_task) ===")

                # Baseline must be evaluated for every index in the union (baseline may
                # still be active for tasks where the rebased already early-stopped).
                baseline_by_idx = _eval_baseline_task_indices(alpha_search_split, eval_indices, float(alpha))
                # Rebased is only evaluated for primary-active tasks; for tasks where it
                # has already stopped, we pass -inf as a no-op placeholder.
                rebase_eval_indices = [idx for idx in eval_indices if idx in primary_indices]
                rebase_by_idx_active = _eval_rebased_task_indices(alpha_search_split, rebase_eval_indices, float(alpha))
                rebase_by_idx: dict[int, float] = {}
                for idx in eval_indices:
                    if idx in primary_indices:
                        rebase_by_idx[idx] = rebase_by_idx_active[idx]
                    else:
                        rebase_by_idx[idx] = float("-inf")

                baseline_accs = [baseline_by_idx[idx] for idx in eval_indices]
                rebase_accs = [rebase_by_idx[idx] for idx in eval_indices]

                print(
                    f"  {'task':<{task_col}}  {baseline_label:>{metric_col}}  {result_label:>{metric_col}}  {'norm':>{metric_col}}"
                )
                print(f"  {'-' * task_col}  {'-' * metric_col}  {'-' * metric_col}  {'-' * metric_col}")
                for idx, baseline_acc, rebase_acc in zip(eval_indices, baseline_accs, rebase_accs, strict=True):
                    task_name = per_task[idx]["task"]
                    # During the val sweep, norm uses the baseline's own best-so-far
                    # accuracy (not the same-alpha baseline), so the per-step ratio
                    # already reflects the final normalization semantics.
                    best_secondary = float(tracker.best_secondary_acc[idx])
                    norm_baseline = best_secondary if best_secondary != float("-inf") else baseline_acc
                    # For tasks whose rebased stream already early-stopped, rebase_acc
                    # is -inf (not evaluated this step); display the frozen best rebased
                    # accuracy instead so the reported number tracks the rebased peak.
                    if idx in primary_indices:
                        display_rebase = rebase_acc
                    else:
                        frozen = float(tracker.best_primary_acc[idx])
                        display_rebase = frozen if frozen != float("-inf") else 0.0
                    norm = _norm_acc(display_rebase, norm_baseline)
                    marker = " " if idx in primary_indices else "*"
                    print(
                        f" {marker}{task_name:<{task_col - 1}}  {baseline_acc:>{metric_col}.6f}  {display_rebase:>{metric_col}.6f}  {norm:>{metric_col}.6f}"
                    )

                # Average rebased across ALL tasks: use the current value for active tasks
                # and the frozen best for stopped tasks, so the avg does not
                # collapse to 0.0 once every rebased task has early-stopped.
                all_rebase_vals: list[float] = []
                for idx in range(len(per_task)):
                    if idx in primary_indices:
                        all_rebase_vals.append(float(rebase_by_idx[idx]))
                    else:
                        frozen = float(tracker.best_primary_acc[idx])
                        all_rebase_vals.append(frozen if frozen != float("-inf") else 0.0)
                avg_rebase = average_scores(all_rebase_vals)
                avg_baseline = _average_defined(baseline_accs)
                avg_norm = _average_defined(
                    [_norm_acc(
                        float(rebase_by_idx[idx]) if idx in primary_indices else max(float(tracker.best_primary_acc[idx]), 0.0),
                        baseline_accs[i],
                    ) for i, idx in enumerate(eval_indices)]
                )
                print(f"  {'-' * task_col}  {'-' * metric_col}  {'-' * metric_col}  {'-' * metric_col}")
                print(
                    f"  {'avg':<{task_col}}  {avg_baseline:>{metric_col}.6f}  {avg_rebase:>{metric_col}.6f}  {avg_norm:>{metric_col}.6f}"
                )

                stopped_primary: list[int] = []
                stopped_secondary: list[int] = []
                if float(alpha) > 0.0:
                    stopped_primary, stopped_secondary = tracker.update(
                        alpha=float(alpha),
                        indices=eval_indices,
                        primary_accs=rebase_accs,
                        secondary_accs=baseline_accs,
                    )
                    if stopped_primary:
                        stopped_names = ", ".join(str(per_task[idx]["task"]) for idx in stopped_primary)
                        print(f"  Early-stopping REBASED tasks at alpha={alpha:.3f}: {stopped_names}")
                    if stopped_secondary:
                        stopped_names = ", ".join(str(per_task[idx]["task"]) for idx in stopped_secondary)
                        print(f"  Early-stopping BASELINE tasks at alpha={alpha:.3f}: {stopped_names}")

                run_logger.log_event(
                    "alpha_eval_end",
                    metrics={
                        "alpha/value": float(alpha),
                        "alpha/avg_acc": float(avg_rebase),
                        "alpha/avg_norm_acc": float(avg_norm),
                    },
                    context={
                        "active_tasks": [per_task[idx]["task"] for idx in eval_indices],
                        "per_task_baseline": {per_task[idx]["task"]: float(baseline_by_idx[idx]) for idx in eval_indices},
                        "per_task_rebased": {per_task[idx]["task"]: float(rebase_by_idx[idx]) for idx in eval_indices},
                        "stopped_primary": [int(idx) for idx in stopped_primary],
                        "stopped_secondary": [int(idx) for idx in stopped_secondary],
                    },
                )

                sweep_results.append(
                    {
                        "alpha": float(alpha),
                        "active_indices": list(eval_indices),
                        "baseline_accs": baseline_accs,
                        "rebase_accs": rebase_accs,
                        "primary_active": [int(idx) for idx in eval_indices if idx in primary_indices],
                    }
                )

            print("\n=== Alpha search summary (per-task) ===")
            for idx, item in enumerate(per_task):
                print(
                    f"  {item['task']}: rebase_alpha={tracker.best_primary_alpha[idx]:.3f}  "
                    f"rebase_val={tracker.best_primary_acc[idx]:.6f} | "
                    f"baseline_alpha={tracker.best_secondary_alpha[idx]:.3f}  "
                    f"baseline_val={tracker.best_secondary_acc[idx]:.6f}"
                )
            print(f"\nAvg per-task best rebase val acc: {tracker.best_avg():.6f}")
            best_baseline_vals = [float(v) for v in tracker.best_secondary_acc if v != float("-inf")]
            if best_baseline_vals:
                print(f"Avg per-task best baseline val acc: {sum(best_baseline_vals) / len(best_baseline_vals):.6f}")

            print("\n(Re-running per-task best alphas on test split — decoupled per stream)")
            baseline_test_accs: list[float] = []
            rebase_test_accs: list[float] = []
            selected_alpha_by_task: list[float] = []
            selected_baseline_alpha_by_task: list[float] = []
            for idx, item in enumerate(per_task):
                rebase_alpha = float(tracker.best_primary_alpha[idx])
                baseline_alpha = float(tracker.best_secondary_alpha[idx])
                selected_alpha_by_task.append(rebase_alpha)
                selected_baseline_alpha_by_task.append(baseline_alpha)
                print(f"  {item['task']}: rebase_alpha={rebase_alpha:.3f}  baseline_alpha={baseline_alpha:.3f}")

                baseline_test_accs.append(_eval_baseline_task("test", idx, baseline_alpha))

                if steer_mode:
                    # steer has no weight-space delta (rebased_deltas is empty): the correction is applied by
                    # steer_correction_context inside _eval_rebased_task_indices. Without this branch the test
                    # rerun evaluated the untouched target, i.e. the zero-shot model, whatever alpha was selected.
                    rebase_test_accs.append(_eval_rebased_task_indices("test", [idx], rebase_alpha)[idx])
                    continue
                rebase_sd_task = axpy_state_dict(target_base_sd, rebased_deltas[idx], alpha=rebase_alpha)
                _load_into_target_model(rebase_sd_task)
                del rebase_sd_task
                rebase_test_accs.append(_eval_task(item, "test"))
            best_alpha = float(sum(selected_alpha_by_task) / max(1, len(selected_alpha_by_task)))
            best_baseline_alpha = float(sum(selected_baseline_alpha_by_task) / max(1, len(selected_baseline_alpha_by_task)))

        norm_accs = [_norm_acc(r, b) for r, b in zip(rebase_test_accs, baseline_test_accs, strict=True)]

        pretty_print_task_accuracies(
            suite_name,
            f"{method_label}, alpha={alpha_selection}",
            f"A={source_cfg.pretrained} → B={target_cfg.pretrained}",
            per_task,
            rebase_test_accs,
            norm_accs,
            single_accs=baseline_test_accs,
            baseline_label=baseline_label,
            result_label=result_label,
        )

        if alpha_selection == "per_task":
            print("\nSelected test-time alpha by task:")
            for item, r_a, b_a in zip(per_task, selected_alpha_by_task, selected_baseline_alpha_by_task, strict=True):
                print(f"  {item['task']}: rebase={r_a:.3f}  baseline={b_a:.3f}")

        saved_merged_path: str | None = None
        if cfg.get("save_merged"):
            print(
                "save_merged was requested, but task-independent alpha mode does not produce a single merged checkpoint; skipping save."
            )

        final_summary = {
            "imagenet_ood": ood_evaluator.summary() if ood_evaluator is not None else None,
            "suite": suite_name,
            "tasks": tasks,
            "method": method.name,
            "method_label": method_label,
            "alpha_selection": alpha_selection,
            "best_alpha": float(best_alpha),
            "best_baseline_alpha": float(best_baseline_alpha),
            "baseline_label": baseline_label,
            "metric_definitions": {
                "absolute_accuracy": "top-1 accuracy in [0, 1] (rebased/transported at the rebased's own best alpha)",
                "baseline_accuracy": "untransported baseline top-1 at the baseline's own best alpha",
                "normalized_accuracy_ratio": (
                    "absolute_accuracy (at rebased best alpha) / baseline_accuracy (at baseline best alpha); "
                    "each stream independently optimizes alpha on the alpha-search split"
                ),
                "normalized_accuracy_ratio_display": (
                    "ratio (decimal, not a percentage); values above 1.0 indicate the rebased/transported "
                    "model exceeds the untransported baseline; report as a decimal ratio, never multiplied by 100"
                ),
            },
            "test_results": {
                # Explicit names prevent a table exporter from treating a ratio as raw accuracy.
                "per_task_baseline_accuracy": {
                    item["task"]: float(baseline_test_accs[i]) for i, item in enumerate(per_task)
                },
                "per_task_absolute_accuracy": {
                    item["task"]: float(rebase_test_accs[i]) for i, item in enumerate(per_task)
                },
                "per_task_normalized_accuracy_ratio": {
                    item["task"]: float(norm_accs[i]) for i, item in enumerate(per_task)
                },
                "per_task_baseline": {item["task"]: float(baseline_test_accs[i]) for i, item in enumerate(per_task)},
                "per_task_rebased": {item["task"]: float(rebase_test_accs[i]) for i, item in enumerate(per_task)},
                "per_task_norm": {item["task"]: float(norm_accs[i]) for i, item in enumerate(per_task)},
                "avg_rebased": float(sum(rebase_test_accs) / len(rebase_test_accs)),
                "avg_norm": float(sum(norm_accs) / len(norm_accs)),
            },
            "selected_alpha_by_task": {item["task"]: float(selected_alpha_by_task[i]) for i, item in enumerate(per_task)},
            "selected_baseline_alpha_by_task": {
                item["task"]: float(selected_baseline_alpha_by_task[i]) for i, item in enumerate(per_task)
            },
            "block_extension_target_dataset_eval": block_extension_eval_rows,
            "transported_artifacts": transported_artifacts,
            "transport_timings": transport_timings,
            "saved_merged_path": saved_merged_path,
        }
        cfd_diagnostics = {
            task: prepared["diagnostics"]
            for task, prepared in steer_prepared_by_task.items()
            if prepared["stage_2_strategy"] == "closed_form_distillation"
        }
        if cfd_diagnostics:
            final_summary["closed_form_distillation"] = cfd_diagnostics
        run_logger.log_summary(final_summary)
        run_logger.finish("success")
    except Exception as exc:
        finish_with_error(run_logger, exc)
        raise


if __name__ == "__main__":
    main()
