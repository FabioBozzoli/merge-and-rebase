"""Held-out evaluation on EliSchwartz/imagenet-sample-images (one image/class)."""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import replace
from pathlib import Path


def sample_manifest(root: str | Path) -> list[tuple[Path, int]]:
    """ImageNet-1K class indices follow lexicographically sorted WordNet IDs.

    Require the complete sample to avoid silently shifting indices when a file
    is missing. Names after the synset are display labels, never class targets.
    """
    paths = sorted(Path(root).glob("*.JPEG"))
    synsets = [p.name.split("_", 1)[0] for p in paths]
    if len(paths) != 1000 or len(set(synsets)) != 1000:
        raise ValueError(f"Expected 1000 images with unique synsets in {root}; found {len(paths)} images.")
    if any(re.fullmatch(r"n\d{8}", s) is None for s in synsets):
        raise ValueError("Expected filenames nXXXXXXXX_label.JPEG.")
    return [(p, i) for i, p in enumerate(paths)]


class ImageNetSample:
    def __init__(self, manifest, preprocess):
        self.manifest = manifest
        self.preprocess = preprocess

    def __len__(self):
        return len(self.manifest)

    def __getitem__(self, index):
        from PIL import Image

        path, label = self.manifest[index]
        with Image.open(path) as image:
            return self.preprocess(image.convert("RGB")), label


class ImageNetSampleEvaluator:
    """Use fixed pretrained text heads and each architecture's own preprocessing."""

    def __init__(self, root, source, target, source_cfg, target_cfg, *, batch_size, num_workers, device,
                 feature_cache_dir=None):
        from open_clip.zero_shot_metadata import IMAGENET_CLASSNAMES
        from torch.utils.data import DataLoader

        from ..data.templates import get_templates

        self.manifest = sample_manifest(Path(root).expanduser())
        self.device = device
        self.feature_cache_dir = Path(feature_cache_dir) if feature_cache_dir else None
        if self.feature_cache_dir is not None and device != "cpu":
            raise ValueError("ImageNet pooled-feature caching is restricted to CPU evaluation.")
        self.configs = {"a": source_cfg, "b": target_cfg}
        self.loaders = {}
        self.heads = {}
        for name, clf, cfg in (("a", source, source_cfg), ("b", target, target_cfg)):
            self.loaders[name] = DataLoader(
                ImageNetSample(self.manifest, clf.preprocess), batch_size=batch_size,
                shuffle=False, num_workers=num_workers,
            )
            previous = clf._zs_text_features, clf._zs_text_fingerprint
            try:
                head_cfg = replace(cfg, prompt_templates=get_templates("ImageNet"))
                cached_head = self._cpu_cached_head(head_cfg, list(IMAGENET_CLASSNAMES), clf.normalize)
                if cached_head is None:
                    clf.build_zeroshot_text_features(
                        list(IMAGENET_CLASSNAMES), head_cfg, cache_dir="src/.cache/zs_cache",
                    )
                    cached_head = clf._zs_text_features
                self.heads[name] = cached_head
            finally:
                clf._zs_text_features, clf._zs_text_fingerprint = previous
        self.baselines = {"a_pretrained": self.score(source, "a"), "b_pretrained": self.score(target, "b")}
        self.results = {}

    def _cpu_cached_head(self, cfg, classnames, normalize):
        if self.feature_cache_dir is None:
            return None
        import torch

        from ..models.openclip_classifier import _cfg_to_stable_dict

        expected = _cfg_to_stable_dict(cfg)
        expected.pop("device", None)
        expected["dtype"] = expected.get("dtype") or "fp32"
        for path in sorted(Path("src/.cache/zs_cache").glob("zs_text_*.pt")):
            obj = torch.load(path, map_location="cpu", weights_only=False)
            meta = obj.get("meta", {})
            actual = dict(meta.get("cfg", {}))
            actual.pop("device", None)
            actual["dtype"] = actual.get("dtype") or "fp32"
            if actual == expected and meta.get("classnames") == classnames and meta.get("normalize") == normalize:
                print(f"ImageNet: using fixed text head on CPU from {path}", flush=True)
                return obj["feats"].cpu()
        return None

    def _pooled(self, clf, architecture, checkpoint=None):
        import torch

        from ..models.openclip_classifier import _cfg_to_stable_dict

        identity = None
        if checkpoint is not None:
            path = Path(checkpoint).resolve()
            stat = path.stat()
            identity = [str(path), stat.st_size, stat.st_mtime_ns]
        metadata = {
            "version": 1, "device": "cpu", "config": _cfg_to_stable_dict(self.configs[architecture]),
            "checkpoint": identity, "preprocess": re.sub(r"0x[0-9a-fA-F]+", "<address>", repr(clf.preprocess)),
            "images": [[str(p.resolve()), label, p.stat().st_size, p.stat().st_mtime_ns] for p, label in self.manifest],
        }
        key = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
        cache = self.feature_cache_dir / f"{key}.pt"
        if cache.exists():
            obj = torch.load(cache, map_location="cpu", weights_only=False)
            if obj.get("metadata") != metadata:
                raise ValueError(f"ImageNet CPU cache metadata mismatch: {cache}")
            return obj["features"], obj["labels"]
        # Reuse CPU caches produced before function addresses were canonicalized.
        for candidate in self.feature_cache_dir.glob("*.pt"):
            obj = torch.load(candidate, map_location="cpu", weights_only=False)
            previous = dict(obj.get("metadata", {}))
            previous["preprocess"] = re.sub(r"0x[0-9a-fA-F]+", "<address>", previous.get("preprocess", ""))
            if previous == metadata:
                return obj["features"], obj["labels"]
        features, labels = [], []
        clf.to("cpu").eval()
        print(f"ImageNet: encoding {architecture} on CPU ({checkpoint or 'pretrained'})", flush=True)
        with torch.no_grad():
            for index, (images, targets) in enumerate(self.loaders[architecture]):
                features.append(torch.nn.functional.normalize(clf.model.encode_image(images.cpu()), dim=-1).cpu())
                labels.append(targets.cpu())
                if index % 10 == 0:
                    print(f"ImageNet CPU encoding batch {index + 1}/{len(self.loaders[architecture])}", flush=True)
        features, labels = torch.cat(features), torch.cat(labels)
        self.feature_cache_dir.mkdir(parents=True, exist_ok=True)
        temporary = cache.with_suffix(f".{os.getpid()}.tmp")
        torch.save({"metadata": metadata, "features": features, "labels": labels}, temporary)
        os.replace(temporary, cache)
        return features, labels

    def _target_blocks(self, clf, prepared):
        """Cache the same raw block activations captured by the live steering context."""
        import torch
        from ..models.openclip_classifier import _cfg_to_stable_dict
        from ..rebase.methods.steer import _activation_capture_for_visual, _complete_captured_activations

        metadata = {
            "version": 1, "kind": "target_blocks", "device": "cpu",
            "config": _cfg_to_stable_dict(self.configs["b"]),
            "granularity": prepared["block_granularity"], "pooling": prepared.get("token_pooling", "mean"),
            "batch_size": getattr(self.loaders["b"], "batch_size", None),
            "preprocess": re.sub(r"0x[0-9a-fA-F]+", "<address>", repr(clf.preprocess)),
            "images": [[str(p.resolve()), y, p.stat().st_size, p.stat().st_mtime_ns] for p, y in self.manifest],
        }
        key = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
        memory = getattr(self, "_block_cache", {})
        if key in memory:
            return memory[key]
        cache = self.feature_cache_dir / f"blocks_{key}.pt"
        if cache.exists():
            obj = torch.load(cache, map_location="cpu", weights_only=False)
            if obj["metadata"] != metadata:
                raise ValueError(f"ImageNet block cache metadata mismatch: {cache}")
            data = obj["data"]
        else:
            print("ImageNet: encoding target blocks on CPU once", flush=True)
            capture, final_ids, count = _activation_capture_for_visual(
                clf.model.visual, metadata["granularity"], metadata["pooling"])
            features, labels = [], []
            blocks = {b: [] for b in range(count)}
            clf.to("cpu").eval()
            with torch.no_grad():
                for index, (images, targets) in enumerate(self.loaders["b"]):
                    with capture:
                        out = torch.nn.functional.normalize(clf.model.encode_image(images.cpu()), dim=-1)
                    acts = _complete_captured_activations(capture, final_output=out, final_ids=final_ids, expected_blocks=count)
                    features.append(out.cpu()); labels.append(targets.cpu())
                    for b, value in acts.items():
                        blocks[b].append(value.cpu())
                    if index % 10 == 0:
                        print(f"ImageNet block encoding batch {index + 1}", flush=True)
            data = {"features": torch.cat(features), "labels": torch.cat(labels),
                    "blocks": {b: torch.cat(v) for b, v in blocks.items()}}
            cache.parent.mkdir(parents=True, exist_ok=True)
            temporary = cache.with_suffix(f".{os.getpid()}.tmp")
            torch.save({"metadata": metadata, "data": data}, temporary)
            os.replace(temporary, cache)
        memory[key] = data
        self._block_cache = memory
        return data

    def _feature_top1(self, features, labels, architecture):
        import torch

        with torch.no_grad():
            logits = torch.nn.functional.normalize(features, dim=-1) @ self.heads[architecture].cpu().T
            return int((logits.argmax(-1) == labels).sum()) / int(labels.numel())

    def score(self, clf, architecture, checkpoint=None):
        if getattr(self, "feature_cache_dir", None) is not None:
            features, labels = self._pooled(clf, architecture, checkpoint)
            return self._feature_top1(features, labels, architecture)
        return clf.top1_with_text_features(
            self.loaders[architecture], device=self.device,
            text_features=self.heads[architecture], expected_num_classes=1000,
        )

    def evaluate_task(self, task, source_finetuned, target, prepared, *, alpha, source_checkpoint=None):
        from ..rebase.methods.steer import steer_correction_context

        if prepared.get("correction_space", "feature") != "feature":
            raise ValueError("ImageNet OOD evaluation requires a feature-space correction.")
        if prepared.get("eval_basis_mismatch"):
            raise ValueError("ImageNet OOD evaluation requires feature caches matching the live target backbone.")
        row = dict(self.baselines)
        if getattr(self, "feature_cache_dir", None) is not None:
            if prepared["stage_2_strategy"] not in {"global_ridge", "global_mlp", "block_ridge", "concat_ridge", "joint_block_ridge"}:
                raise ValueError("Unsupported predictor for ImageNet CPU feature caching.")
            if source_checkpoint is None:
                raise ValueError("A finetuned ImageNet cache requires the source checkpoint identity.")
            import torch

            row["a_finetuned"] = self.score(source_finetuned, "a", source_checkpoint)
            if prepared.get("needs_target_blocks"):
                data = self._target_blocks(target, prepared)
                features, labels = data["features"], data["labels"]
                activations = {"global": features, "blocks": data["blocks"]}
            else:
                features, labels = self._pooled(target, "b")
                activations = {"global": features}
            with torch.no_grad():
                predictor = prepared.get("cached_correction_fn", prepared["correction_fn"])
                correction = predictor(activations)
                corrected = features + float(alpha) * correction.to(features)
                row["b_rebased"] = self._feature_top1(corrected, labels, "b")
                if "total_target_coefficient" in prepared:
                    total = (features.double() @ prepared["total_target_coefficient"]).to(features)
                    head = self.heads["b"].cpu()
                    row["ood_correction_max_difference"] = float((correction - total).abs().max())
                    row["ood_prediction_disagreements"] = int((
                        (torch.nn.functional.normalize(corrected, dim=-1) @ head.T).argmax(-1)
                        != (torch.nn.functional.normalize(features + alpha * total, dim=-1) @ head.T).argmax(-1)
                    ).sum())
                    for key in ("summed_target_coefficient_max_error", "total_target_correction_max_difference",
                                "id_prediction_disagreements"):
                        row[key] = prepared["diagnostics"][key]

            self.results[task] = row
            return row
        row["a_finetuned"] = self.score(source_finetuned, "a")
        with steer_correction_context(target, prepared, alpha=alpha):
            row["b_rebased"] = self.score(target, "b")
        self.results[task] = row
        return row

    def summary(self):
        return {
            "dataset": "imagenet-sample-images", "num_images": len(self.manifest),
            "metric": "top1_accuracy", "accuracy_range": [0, 1],
            "protocol": "Held-out images; fixed pretrained ImageNet zero-shot text heads; no ImageNet fitting or alpha selection.",
            "manifest": [{"file": p.name, "label": label} for p, label in self.manifest],
            "per_task": self.results,
        }
