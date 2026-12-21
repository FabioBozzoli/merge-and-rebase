from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from merge_and_rebase.data.text_loaders import NLIExample, NLITaskData, build_nli_tokenized_loader
from merge_and_rebase.eval import text_rebase
from merge_and_rebase.rebase.methods import theseus as theseus_mod
from merge_and_rebase.rebase.registry import get_method, list_methods
from merge_and_rebase.rebase.text import (
    TextEncoderShim,
    alias_inputs_loader,
    attach_local_labels,
    balanced_indices,
    block_index_of,
    block_modules,
    head_intermediate_linears,
    num_residual_blocks,
    steer_text_correction_context,
    text_param_filter,
    text_parameter_blocks,
)
from merge_and_rebase.rebase.text.steer_text import _head_as_identity

transformers = pytest.importorskip("transformers")

VOCAB = 64
EOS = 1
PAD = 0
NUM_LABELS = 3


# --------------------------------------------------------------------------
# Tiny in-memory models and data
# --------------------------------------------------------------------------


def _tiny_t5(d_model: int = 32, num_layers: int = 2, seed: int = 0):
    from transformers import T5Config, T5ForSequenceClassification

    torch.manual_seed(seed)
    config = T5Config(
        vocab_size=VOCAB,
        d_model=d_model,
        d_ff=2 * d_model,
        d_kv=8,
        num_layers=num_layers,
        num_decoder_layers=num_layers,
        num_heads=2,
        num_labels=NUM_LABELS,
        pad_token_id=PAD,
        eos_token_id=EOS,
        decoder_start_token_id=PAD,
        dropout_rate=0.0,
    )
    return T5ForSequenceClassification(config).eval()


def _tiny_qwen(hidden_size: int = 32, num_layers: int = 2, seed: int = 0):
    from transformers import Qwen2Config, Qwen2ForSequenceClassification

    torch.manual_seed(seed)
    config = Qwen2Config(
        vocab_size=VOCAB,
        hidden_size=hidden_size,
        intermediate_size=2 * hidden_size,
        num_hidden_layers=num_layers,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_labels=NUM_LABELS,
        pad_token_id=PAD,
        max_position_embeddings=64,
    )
    return Qwen2ForSequenceClassification(config).eval()


class _DictDataset(Dataset):
    """Fixed-length tokenized batches: ids in [2, VOCAB) plus a trailing eos.

    T5ForSequenceClassification requires exactly one eos per row, and Qwen finds
    the pooled position via pad_token_id, so ids 0 and 1 are reserved.
    """

    def __init__(self, n: int, length: int = 6, seed: int = 0, classes: int = 2) -> None:
        g = torch.Generator().manual_seed(seed)
        self.input_ids = torch.randint(2, VOCAB, (n, length), generator=g)
        self.input_ids[:, -1] = EOS
        self.attention_mask = torch.ones_like(self.input_ids)
        # Local labels 0..classes-1, each class guaranteed present many times.
        self.local = torch.arange(n) % classes
        # Head-space labels: a two-way task on a three-way head uses {0, 2}.
        self.head_class_ids = [0, 2] if classes == 2 else list(range(classes))
        self.labels = torch.tensor([self.head_class_ids[int(y)] for y in self.local])

    def __len__(self) -> int:
        return self.input_ids.shape[0]

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": self.labels[idx],
        }


def _collate(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    return {key: torch.stack([b[key] for b in batch]) for key in batch[0]}


def _loader(dataset: _DictDataset, batch_size: int = 4) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=_collate)


def _text_loaders(n: int = 16, seed: int = 0) -> SimpleNamespace:
    train, test = _DictDataset(n, seed=seed), _DictDataset(n, seed=seed + 1)
    return SimpleNamespace(
        train=_loader(train),
        test=_loader(test),
        local_labels={"train": train.local.tolist(), "test": test.local.tolist()},
        mask_class=sorted(set(train.head_class_ids)),
    )


# --------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------


def test_steer_text_registered() -> None:
    assert "steer_text" in list_methods()
    assert get_method("steer_text").name == "steer_text"


def test_unsupported_methods_are_named_with_a_reason() -> None:
    for name in ("transfusion", "steer", "bico_gradin"):
        assert name in text_rebase._UNSUPPORTED_METHODS
        assert len(text_rebase._UNSUPPORTED_METHODS[name]) > 40


class _RecordingTokenizer:
    """Fake tokenizer recording the exact positional args it was called with."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def __call__(self, *args, **kwargs):
        self.calls.append(args)
        n = len(args[0])
        return {"input_ids": [[0]] * n, "attention_mask": [[1]] * n}

    def pad(self, features, return_tensors=None):  # pragma: no cover - not exercised here
        raise NotImplementedError


def _tiny_snli_task_data() -> NLITaskData:
    return NLITaskData(
        task="snli",
        examples=[NLIExample(premise="a cat sits", hypothesis="an animal rests", label=0)],
        labels=["entailment", "neutral", "contradiction"],
        label_texts=["entailment", "neutral", "contradiction"],
        meta={},
    )


def test_build_nli_tokenized_loader_defaults_to_pair_encoding() -> None:
    tokenizer = _RecordingTokenizer()
    build_nli_tokenized_loader(task_data=_tiny_snli_task_data(), tokenizer=tokenizer, max_length=32)
    assert len(tokenizer.calls) == 1
    (premises, hypotheses) = tokenizer.calls[0]
    assert premises == ["a cat sits"]
    assert hypotheses == ["an animal rests"]


def test_build_nli_tokenized_loader_applies_a_single_string_template() -> None:
    # A checkpoint fine-tuned on "premise: X hypothesis: Y" as one string
    # performs at chance under the default pair encoding (see
    # scripts/probe_nli_input_format.py) -- this is the fix.
    tokenizer = _RecordingTokenizer()
    build_nli_tokenized_loader(
        task_data=_tiny_snli_task_data(),
        tokenizer=tokenizer,
        max_length=32,
        premise_hypothesis_template="premise: {premise} hypothesis: {hypothesis}",
    )
    assert len(tokenizer.calls) == 1
    (texts,) = tokenizer.calls[0]
    assert texts == ["premise: a cat sits hypothesis: an animal rests"]


def test_is_full_model_reference_distinguishes_whole_models_from_delta_files(tmp_path) -> None:
    # A full HF Hub checkpoint (e.g. varun-v-rao/t5-base-snli): no local file,
    # has a slash, no weight-file extension.
    assert text_rebase._is_full_model_reference("varun-v-rao/t5-base-snli")
    # A local delta file living alongside a shared base -- even one that
    # happens to contain a slash in its path -- is never a full model.
    local = tmp_path / "sub" / "full_best_ep.pt"
    local.parent.mkdir()
    local.write_bytes(b"not a real checkpoint, just needs to exist")
    assert not text_rebase._is_full_model_reference(str(local))
    # A hub-style path string that ends in a weight extension is a filename,
    # not a bare repo id, even though it wasn't found on disk.
    assert not text_rebase._is_full_model_reference("someorg/somerepo/full_best_ep.pt")
    # No slash at all: neither shape.
    assert not text_rebase._is_full_model_reference("full_best_ep.pt")


def test_is_full_model_reference_accepts_a_local_transformers_directory(tmp_path) -> None:
    """A converted checkpoint directory must take the full-model path.

    Before this, an existing path short-circuited to False and the directory
    was handed to ``torch.load``, which cannot read one.
    """
    converted = tmp_path / "converted"
    converted.mkdir()
    (converted / "model.safetensors").write_bytes(b"weights")
    # No config.json yet: an ordinary directory of files is not a model.
    assert not text_rebase._is_full_model_reference(str(converted))

    (converted / "config.json").write_text('{"model_type": "t5"}')
    assert text_rebase._is_full_model_reference(str(converted))


def test_model_tag_separates_cache_namespaces_by_model_kind() -> None:
    """steer_text's feature cache is keyed by the tags alone, and the two kinds
    pool different things under identical base ids."""
    from merge_and_rebase.models.text_lm import TextBuildConfig

    def tag(kind: str) -> str:
        return text_rebase._model_tag(
            TextBuildConfig(model_name_or_path="google/t5-v1_1-base", model_kind=kind)
        )

    # The historical default keeps its path, so existing caches stay valid.
    assert tag("sequence_classification") == "google__t5-v1_1-base"
    assert tag("encoder_classification") != tag("sequence_classification")
    assert "encoder_classification" in tag("encoder_classification")


# --------------------------------------------------------------------------
# val/test carve
# --------------------------------------------------------------------------


def _fake_task_data(n: int, task: str = "rte") -> NLITaskData:
    return NLITaskData(
        task=task,
        examples=[NLIExample(premise=f"p{i}", hypothesis=f"h{i}", label=i % 2) for i in range(n)],
        labels=["entailment", "contradiction"],
        label_texts=["entailment", "contradiction"],
        meta={"task": task},
    )


def test_val_test_carve_is_disjoint_and_reproducible(monkeypatch) -> None:
    def fake_build(*, task, split, max_samples=None):  # noqa: ARG001
        return _fake_task_data(50 if split == "train" else 100, task=task)

    monkeypatch.setattr(text_rebase, "build_nli_task_data", fake_build)

    splits = text_rebase._build_task_splits(
        task="rte", eval_split="test", val_fraction=0.2, max_train_samples=None, max_eval_samples=None
    )
    val_ids = {ex.premise for ex in splits["val"].examples}
    test_ids = {ex.premise for ex in splits["test"].examples}

    assert len(val_ids) == 20
    assert len(test_ids) == 80
    assert not (val_ids & test_ids), "val and test must be disjoint (no leakage into the alpha search)"
    assert len(splits["train"].examples) == 50

    again = text_rebase._build_task_splits(
        task="rte", eval_split="test", val_fraction=0.2, max_train_samples=None, max_eval_samples=None
    )
    assert [ex.premise for ex in again["val"].examples] == [ex.premise for ex in splits["val"].examples]


def test_val_fraction_that_carves_nothing_is_rejected(monkeypatch) -> None:
    monkeypatch.setattr(text_rebase, "build_nli_task_data", lambda **kw: _fake_task_data(10))
    with pytest.raises(ValueError, match="carves"):
        text_rebase._build_task_splits(
            task="rte", eval_split="test", val_fraction=0.01, max_train_samples=None, max_eval_samples=None
        )


# --------------------------------------------------------------------------
# Adapters
# --------------------------------------------------------------------------


def test_shim_exposes_the_hf_model_under_theseus_module_lookup() -> None:
    model = _tiny_t5()
    shim = TextEncoderShim(model, pad_token_id=PAD)

    assert theseus_mod._visual_module(shim) is model
    # Hook keys must line up with the state-dict / delta keyspace, otherwise
    # theseus._precompute_transforms silently matches nothing.
    module_names = {n for n, _ in model.named_modules() if n}
    for key in model.state_dict():
        assert key.rsplit(".", 1)[0] in module_names

    # No fused OpenCLIP attention -> the qkv split/merge path stays a no-op.
    assert theseus_mod._has_fused_mha(model) is False


def test_shim_encode_image_and_forward_both_run() -> None:
    model = _tiny_t5()
    shim = TextEncoderShim(model, pad_token_id=PAD)
    dataset = _DictDataset(4)
    batch = _collate([dataset[i] for i in range(4)])

    with torch.no_grad():
        logits = shim.encode_image(batch["input_ids"])
        direct = shim(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
    assert logits.shape == (4, NUM_LABELS)
    assert direct.shape == (4, NUM_LABELS)


def test_alias_inputs_loader_is_extractable_by_theseus() -> None:
    loader = alias_inputs_loader(_loader(_DictDataset(8)))
    batch = next(iter(loader))
    assert "inputs" in batch
    extracted = theseus_mod._extract_model_inputs(batch)
    assert torch.equal(extracted, batch["input_ids"])
    # _iter_random_dataset_batches needs all three of these.
    assert loader.dataset is not None and loader.batch_size == 4 and callable(loader.collate_fn)


def test_attach_local_labels_enables_class_balanced_calibration() -> None:
    dataset = _DictDataset(16, classes=2)
    attach_local_labels(dataset, dataset.local.tolist())

    labels = theseus_mod._dataset_labels(dataset)
    assert labels is not None
    assert torch.equal(labels, dataset.local)

    picked = theseus_mod._class_balanced_indices(dataset, shots_per_class=3, seed=0)
    assert picked.numel() == 6
    assert sorted(int(dataset.local[i]) for i in picked.tolist()) == [0, 0, 0, 1, 1, 1]


def test_attach_local_labels_rejects_wrong_length() -> None:
    dataset = _DictDataset(8)
    with pytest.raises(ValueError, match="entries but dataset has"):
        attach_local_labels(dataset, [0, 1, 0])


def test_head_space_labels_would_break_class_balanced_calibration() -> None:
    """Guards the reason attach_local_labels insists on local ids."""
    dataset = _DictDataset(16, classes=2)
    attach_local_labels(dataset, dataset.labels.tolist())  # head space {0, 2}: class 1 is empty
    with pytest.raises(ValueError, match="only has 0 examples"):
        theseus_mod._class_balanced_indices(dataset, shots_per_class=2, seed=0)


def test_balanced_indices_is_per_class_and_capped() -> None:
    labels = [0] * 10 + [1] * 3
    picked = balanced_indices(labels, per_class=5, seed=0)
    assert sum(1 for i in picked if labels[i] == 0) == 5
    assert sum(1 for i in picked if labels[i] == 1) == 3


def test_text_param_filter_drops_the_head_and_non_float_buffers() -> None:
    keep = text_param_filter(exclude_head=True)
    assert keep("encoder.block.0.layer.0.SelfAttention.q.weight", torch.zeros(4, 4))
    assert not keep("classification_head.out_proj.weight", torch.zeros(3, 4))
    assert not keep("score.weight", torch.zeros(3, 4))
    assert not keep("encoder.embed_positions.position_ids", torch.zeros(4))
    assert not keep("something.int_buffer", torch.zeros(4, dtype=torch.long))

    keep_all = text_param_filter(exclude_head=False)
    assert keep_all("score.weight", torch.zeros(3, 4))


# --------------------------------------------------------------------------
# Block map
# --------------------------------------------------------------------------


def test_block_map_t5_covers_encoder_then_decoder() -> None:
    model = _tiny_t5(num_layers=2)
    # T5ForSequenceClassification nests the stacks under `transformer.`, which is
    # exactly why the patterns are not anchored at the start of the name.
    assert block_index_of("transformer.encoder.block.1.layer.0.SelfAttention.q.weight") == ("encoder", 1)
    assert block_index_of("transformer.decoder.block.0.layer.1.EncDecAttention.q.weight") == ("decoder", 0)
    assert block_index_of("transformer.shared.weight") is None

    assert num_residual_blocks(model) == 4  # 2 encoder + 2 decoder
    modules = block_modules(model)
    assert len(modules) == 4
    assert modules[0] is model.transformer.encoder.block[0]
    assert modules[2] is model.transformer.decoder.block[0]

    block_ids, num_blocks = text_parameter_blocks(model)
    assert num_blocks == 5  # 4 residual + 1 output block
    assert len(block_ids) == len(list(model.named_parameters()))
    assert max(block_ids) == 4
    by_name = dict(zip([n for n, _ in model.named_parameters()], block_ids, strict=True))
    assert by_name["transformer.shared.weight"] == 0  # embeddings fold into block 0
    assert by_name["classification_head.out_proj.weight"] == 4  # head -> output block


def test_block_map_qwen_decoder_only() -> None:
    model = _tiny_qwen(num_layers=3)
    assert block_index_of("model.layers.2.self_attn.q_proj.weight") == ("layers", 2)
    assert num_residual_blocks(model) == 3
    assert block_modules(model)[1] is model.model.layers[1]

    block_ids, num_blocks = text_parameter_blocks(model)
    assert num_blocks == 4
    by_name = dict(zip([n for n, _ in model.named_parameters()], block_ids, strict=True))
    assert by_name["model.embed_tokens.weight"] == 0
    assert by_name["score.weight"] == 3


# --------------------------------------------------------------------------
# Pooled feature extraction
# --------------------------------------------------------------------------


@pytest.mark.parametrize("factory,dim", [(_tiny_t5, 32), (_tiny_qwen, 32)])
def test_head_as_identity_yields_the_pooled_feature(factory, dim) -> None:
    model = factory()
    dataset = _DictDataset(4)
    batch = _collate([dataset[i] for i in range(4)])
    kwargs = {"input_ids": batch["input_ids"], "attention_mask": batch["attention_mask"]}

    with torch.no_grad():
        before = model(**kwargs).logits
        with _head_as_identity(model) as head:
            pooled = model(**kwargs).logits
        after = model(**kwargs).logits

    assert before.shape == (4, NUM_LABELS)
    assert pooled.shape == (4, dim), "with the head swapped out, logits are the head's input"
    assert torch.allclose(after, before), "the head must be restored on exit"

    # The swap is exact: re-applying the head reproduces the real logits.
    expected = pooled @ head.weight.T + (head.bias if head.bias is not None else 0.0)
    assert torch.allclose(expected, before, atol=1e-4)


def test_head_intermediate_linears_flags_t5s_untrained_dense_layer() -> None:
    # T5ForSequenceClassification's head is dense -> tanh -> out_proj; `dense`
    # has no pretrained weights (always randomly initialized), so a nearest-mean
    # head built on its output is class means of a random rotation of the
    # model's real representation unless dense is neutralized first.
    model = _tiny_t5()
    intermediate = head_intermediate_linears(model)
    assert [name for name, _ in intermediate] == ["classification_head.dense"]
    dense = intermediate[0][1]
    assert dense.weight.shape == (dense.weight.shape[0], dense.weight.shape[0]), "must be square to neutralize to identity"


def test_head_intermediate_linears_empty_for_a_bare_decoder_only_head() -> None:
    # Qwen/Llama-style sequence classification heads are a single Linear
    # straight on the pooled feature -- nothing to neutralize.
    model = _tiny_qwen()
    assert head_intermediate_linears(model) == []


# --------------------------------------------------------------------------
# Methods end to end
# --------------------------------------------------------------------------


def _delta_between(model_a, model_b) -> dict[str, torch.Tensor]:
    keep = text_param_filter(exclude_head=True)
    sd_a, sd_b = model_a.state_dict(), model_b.state_dict()
    return {
        k: (sd_b[k].float() - sd_a[k].float())
        for k in sd_a
        if k in sd_b and sd_a[k].shape == sd_b[k].shape and keep(k, sd_a[k])
    }


def test_gradfix_runs_unmodified_on_a_text_model() -> None:
    from merge_and_rebase.models.grad_recipes import seq_classification_recipe

    base, tuned = _tiny_t5(seed=0), _tiny_t5(seed=1)
    delta = _delta_between(base, tuned)
    assert delta, "expected a non-empty delta"

    method = get_method("gradfix")
    prepared = method.prepare(
        target_model=base,
        target_dataloader=_loader(_DictDataset(8)),
        recipe=seq_classification_recipe(device="cpu", mask_class=[0, 2]),
        device="cpu",
        vote="mean",
    )
    assert prepared, "gradient signs should not be empty"

    out = method.transport(
        source_base=base.state_dict(),
        target_base=base.state_dict(),
        delta=delta,
        prepared=prepared,
        mask_mode="normal",
    )
    assert set(out) == set(delta)
    for key, value in out.items():
        assert value.shape == delta[key].shape
        # "normal" masking only ever zeroes entries, never changes magnitude.
        assert torch.all((value == 0) | (value == delta[key]))


@pytest.mark.parametrize("method_name", ["theseus", "bico"])
def test_theseus_and_bico_transport_across_widths(method_name) -> None:
    from merge_and_rebase.models.grad_recipes import seq_classification_recipe

    source_base, source_tuned = _tiny_t5(d_model=32, seed=0), _tiny_t5(d_model=32, seed=1)
    target_base = _tiny_t5(d_model=48, seed=2)
    delta = _delta_between(source_base, source_tuned)
    target_sd = {k: v.float() for k, v in target_base.state_dict().items()}

    source_loader = alias_inputs_loader(_loader(_DictDataset(8, seed=0)))
    target_loader = alias_inputs_loader(_loader(_DictDataset(8, seed=0)))

    method = get_method(method_name)
    kwargs = {
        "source_model": TextEncoderShim(source_base, PAD),
        "target_model": TextEncoderShim(target_base, PAD),
        "source_dataloader": source_loader,
        "target_dataloader": target_loader,
        "target_base": target_sd,
        "delta": delta,
        "device": "cpu",
        "seq_align": "interpolate",
        "num_batches": 1,
        "patch_qkv": False,
        "verbose": False,
        "show_progress": False,
    }
    if method_name == "bico":
        recipe = seq_classification_recipe(device="cpu", mask_class=[0, 2])
        kwargs["source_recipe"] = recipe
        kwargs["target_recipe"] = recipe

    prepared = method.prepare(**kwargs)
    assert prepared["activation_registry"], "no activations were collected through the shim"
    assert prepared["transforms_by_key"], "no per-layer transforms were computed"

    out = method.transport(
        source_base={k: v.float() for k, v in source_base.state_dict().items()},
        target_base=target_sd,
        delta=delta,
        prepared=prepared,
        verbose=False,
        show_progress=False,
    )
    assert out, "transport produced no keys"
    for key, value in out.items():
        # Transported deltas must live in the *target*'s shapes, not the source's.
        assert value.shape == target_sd[key].shape
        assert torch.isfinite(value).all()


def _tiny_t5_encoder(d_model: int = 32, num_layers: int = 2, seed: int = 0):
    """The encoder-only classifier the T5 grid actually runs.

    Not the same model as _tiny_t5: no decoder, a single Linear head, and every
    parameter named `transformer.encoder.block.N...`. That prefix is the whole
    point -- theseus keys its activation registry by module name and matches it
    against the delta's keys, so a naming mismatch would silently transport
    nothing at all.
    """
    from transformers import T5Config

    from merge_and_rebase.rebase.text.encoder_classifier import T5EncoderForSequenceClassification

    torch.manual_seed(seed)
    config = T5Config(
        vocab_size=VOCAB,
        d_model=d_model,
        d_ff=2 * d_model,
        d_kv=8,
        num_layers=num_layers,
        num_heads=2,
        num_labels=NUM_LABELS,
        pad_token_id=PAD,
        eos_token_id=EOS,
        dropout_rate=0.0,
    )
    return T5EncoderForSequenceClassification(config).eval()


def _cuda_runs() -> bool:
    """True only if CUDA kernels actually execute here.

    torch.cuda.is_available() is not enough: a visible device whose compute
    capability the installed torch has no kernel image for reports True and then
    raises on the first real op (this cluster's login node exposes exactly that).
    """
    if not torch.cuda.is_available():
        return False
    try:
        torch.ones(8, 8, device="cuda").sum().item()
    except Exception:
        return False
    return True


def _theseus_transport(source_base, source_tuned, target_base, *, n=16, **params):
    """prepare() + transport() through the text shim, with everything else fixed."""
    delta = _delta_between(source_base, source_tuned)
    target_sd = {k: v.float() for k, v in target_base.state_dict().items()}
    method = get_method("theseus")
    prepared = method.prepare(
        source_model=TextEncoderShim(source_base, PAD),
        target_model=TextEncoderShim(target_base, PAD),
        source_dataloader=alias_inputs_loader(_loader(_DictDataset(n, seed=0))),
        target_dataloader=alias_inputs_loader(_loader(_DictDataset(n, seed=0))),
        target_base=target_sd,
        delta=delta,
        device="cpu",
        seq_align="interpolate",
        patch_qkv=False,
        verbose=False,
        show_progress=False,
        **params,
    )
    out = method.transport(
        source_base={k: v.float() for k, v in source_base.state_dict().items()},
        target_base=target_sd,
        delta=delta,
        prepared=prepared,
        verbose=False,
        show_progress=False,
    )
    return prepared, out, target_sd


def test_theseus_transports_an_encoder_classifier() -> None:
    # model_kind="encoder_classification" had never run through theseus: every
    # existing config and test uses T5ForSequenceClassification, which has a
    # decoder and different parameter names.
    source_base, source_tuned = _tiny_t5_encoder(d_model=32, seed=0), _tiny_t5_encoder(d_model=32, seed=1)
    target_base = _tiny_t5_encoder(d_model=48, seed=2)
    _, out, target_sd = _theseus_transport(source_base, source_tuned, target_base, num_batches=4)

    for key, value in out.items():
        assert value.shape == target_sd[key].shape, key
        assert torch.isfinite(value).all(), key

    # The assertion that matters. _apply_transforms_to_visual_delta writes a zero
    # tensor for any key it could not transport -- a shape mismatch, a missing
    # transform, a device mismatch -- and only logs a warning. "transport produced
    # keys" is therefore satisfied just as well by transporting nothing, so the
    # encoder blocks have to be checked for actual content.
    blocks = [
        k
        for k in out
        if ".encoder.block." in k and out[k].ndim == 2 and "relative_attention_bias" not in k
    ]
    assert blocks, "no encoder block matrices in the transported delta"
    dead = [k for k in blocks if not out[k].any()]
    assert not dead, f"encoder blocks transported as all-zero: {dead[:5]}"

    # Embeddings are the deliberate exception, and there are two of them. adapters'
    # runtime patch skips nn.Embedding when registering hooks, because T5's
    # relative-position bias captures a tensor whose last dimension is the batch's
    # token count rather than a hidden size, which breaks the cross-batch covariance
    # accumulation outright. Both therefore get no transform and are zeroed on
    # purpose -- note relative_attention_bias is 2-D and lives under .encoder.block.,
    # so it looks exactly like a weight matrix that failed to transport.
    zeroed = ["transformer.shared.weight"]
    zeroed += [k for k in out if "relative_attention_bias" in k]
    for key in zeroed:
        assert not out[key].any(), f"{key} was expected to be zeroed (no hook, no transform)"


def test_theseus_float32_compute_tracks_the_float64_default() -> None:
    source_base, source_tuned = _tiny_t5_encoder(d_model=32, seed=0), _tiny_t5_encoder(d_model=32, seed=1)
    target_base = _tiny_t5_encoder(d_model=48, seed=2)

    _, ref, _ = _theseus_transport(source_base, source_tuned, target_base, num_batches=4)
    prepared32, got, _ = _theseus_transport(
        source_base, source_tuned, target_base, num_batches=4, compute_dtype="float32"
    )

    assert prepared32["compute_dtype"] == "float32"
    assert prepared32["compute_device"] == "cpu"
    assert set(got) == set(ref)

    # Deliberately NOT asserting that the two transported deltas are close.
    # _compute_procrustes_map_from_cov returns `u @ v_h` -- the singular *values* are
    # discarded, so every direction enters the map with equal weight however weakly
    # the data determined it. Wherever the spectrum is near-degenerate the singular
    # vectors are ill-determined, and two precisions can land on different, equally
    # valid, minimizers. On this tiny random pair that alone moves the transported
    # delta by tens of percent, and no tolerance would make such a comparison
    # meaningful. What *is* well-posed is that both maps solve the same problem:
    # they must be orthogonal, and they must produce a usable delta. Whether float32
    # costs accuracy on the real pair is an empirical question about real
    # activations, answered by running one grid cell both ways, not here.
    for key, transform in prepared32["transforms_by_key"].items():
        for name in ("t_in", "t_out"):
            tensor = getattr(transform, name)
            if tensor is None:
                continue
            gram = tensor @ tensor.T
            eye = torch.eye(gram.shape[0], dtype=gram.dtype)
            assert torch.allclose(gram, eye, atol=1e-4), f"{key}.{name} is not orthogonal under float32"
    assert any(v.any() for v in got.values()), "the float32 path transported everything as zero"
    assert all(torch.isfinite(v).all() for v in got.values())


def test_theseus_transforms_are_returned_on_the_cpu() -> None:
    # _apply_transforms_to_visual_delta computes `delta.float().cpu() @ t_in`, so a
    # transform left on an accelerator raises RuntimeError there -- which is caught,
    # logged, and replaced with a zero delta. Landing on the CPU is what makes
    # compute_device="cuda" safe, so assert it rather than trusting it.
    source_base, source_tuned = _tiny_t5_encoder(d_model=32, seed=0), _tiny_t5_encoder(d_model=32, seed=1)
    target_base = _tiny_t5_encoder(d_model=48, seed=2)
    device = "cuda" if _cuda_runs() else "cpu"
    prepared, out, _ = _theseus_transport(
        source_base, source_tuned, target_base, num_batches=4, compute_device=device, compute_dtype="float32"
    )
    for key, transform in prepared["transforms_by_key"].items():
        for name in ("t_in", "t_out"):
            tensor = getattr(transform, name)
            if tensor is not None:
                assert tensor.device.type == "cpu", f"{key}.{name} came back on {tensor.device}"
    assert any(v.any() for v in out.values()), "everything transported as zero"


def test_theseus_rejects_an_unknown_compute_dtype() -> None:
    source_base, source_tuned = _tiny_t5_encoder(d_model=32, seed=0), _tiny_t5_encoder(d_model=32, seed=1)
    target_base = _tiny_t5_encoder(d_model=48, seed=2)
    with pytest.raises(ValueError, match="compute_dtype"):
        _theseus_transport(source_base, source_tuned, target_base, num_batches=1, compute_dtype="bfloat8")


# --------------------------------------------------------------------------
# steer_text
# --------------------------------------------------------------------------


def _steer_prepare(tmp_path, **overrides):
    source_pre = _tiny_t5(d_model=32, seed=0)
    source_ft = _tiny_t5(d_model=32, seed=1)
    target = _tiny_t5(d_model=48, seed=2)

    params = {
        "feature_regime": "standard",
        "stage_2_strategy": "global_ridge",
        "few_shot": 4,
        "feature_cache_dir": str(tmp_path / "cache"),
        "seed": 0,
        "verbose": False,
    }
    params.update(overrides)

    prepared = get_method("steer_text").prepare(
        llm_source=SimpleNamespace(model=source_ft),
        llm_source_pretrained=SimpleNamespace(model=source_pre),
        llm_target=SimpleNamespace(model=target),
        source_loaders=_text_loaders(),
        target_loaders=_text_loaders(),
        task="rte",
        mask_class=[0, 2],
        device="cpu",
        source_tag="src",
        target_tag="tgt",
        **params,
    )
    return prepared, target


def test_steer_text_prepare_fits_and_caches(tmp_path) -> None:
    prepared, _ = _steer_prepare(tmp_path)
    assert callable(prepared["correction_fn"])
    for key in ("stage0_test_acc", "stage1_test_acc", "stage2_test_acc"):
        assert 0.0 <= prepared["diagnostics"][key] <= 1.0

    cache = tmp_path / "cache" / "src_to_tgt" / "rte" / "standard"
    assert (cache / "train" / "features_A.pt").exists()
    assert (cache / "test" / "features_B.pt").exists()

    # A second call must reuse the cache rather than recompute.
    again, _ = _steer_prepare(tmp_path)
    assert again["diagnostics"] == prepared["diagnostics"]


def test_steer_text_prepare_supports_standard_stage1_ridge(tmp_path) -> None:
    prepared, _ = _steer_prepare(
        tmp_path,
        stage1_regularization_mode="standard",
        stage1_lambda=1.0,
    )
    assert prepared["stage1_regularization_mode"] == "standard"
    assert prepared["diagnostics"]["stage1_regularization_mode"] == "standard"
    assert prepared["diagnostics"]["stage1_kept_rank"] == prepared["diagnostics"]["stage1_rank"]


def test_steer_text_never_produces_a_weight_delta(tmp_path) -> None:
    prepared, _ = _steer_prepare(tmp_path)
    assert get_method("steer_text").transport(
        source_base={}, target_base={}, delta={"a": torch.zeros(2)}, prepared=prepared
    ) == {}


def test_steer_text_correction_shifts_logits_and_restores(tmp_path) -> None:
    prepared, target = _steer_prepare(tmp_path)
    _, head = text_rebase_head(target)

    dataset = _DictDataset(4)
    batch = _collate([dataset[i] for i in range(4)])
    kwargs = {"input_ids": batch["input_ids"], "attention_mask": batch["attention_mask"]}
    llm = SimpleNamespace(model=target)

    with torch.no_grad():
        with _head_as_identity(target):
            pooled = target(**kwargs).logits
        baseline = target(**kwargs).logits
        with steer_text_correction_context(llm, prepared, alpha=2.0):
            corrected = target(**kwargs).logits
        restored = target(**kwargs).logits

    correction = 2.0 * prepared["correction_fn"]({"global": pooled})
    expected = baseline + correction @ head.weight.T
    assert torch.allclose(corrected, expected, atol=1e-4)
    assert torch.allclose(restored, baseline), "the hook must be removed on exit"

    with torch.no_grad(), steer_text_correction_context(llm, prepared, alpha=0.0):
        assert torch.allclose(target(**kwargs).logits, baseline, atol=1e-6)


def test_steer_text_rejects_contradictory_params(tmp_path) -> None:
    with pytest.raises(ValueError, match="block_ridge requires feature_regime='linear'"):
        _steer_prepare(tmp_path, stage_2_strategy="block_ridge")
    with pytest.raises(ValueError, match="exactly one of few_shot or total_support_examples"):
        _steer_prepare(tmp_path, few_shot=None)
    with pytest.raises(ValueError, match="require a block-based strategy"):
        _steer_prepare(tmp_path, block_source="attention")


def test_attention_granularity_captures_before_attention_output_projection() -> None:
    from merge_and_rebase.rebase.text.steer_text import _TextBlockCapture, block_attention_out_projections

    model = _tiny_t5(seed=0)
    batch = _collate([_DictDataset(4)[i] for i in range(4)])
    batch["attention_mask"][:, :2] = 0
    raw: dict[int, torch.Tensor] = {}
    projections = block_attention_out_projections(model)
    hooks = [
        projection.register_forward_pre_hook(
            lambda _module, inputs, block_id=block_id: raw.__setitem__(block_id, inputs[0])
        )
        for block_id, projection in enumerate(projections)
    ]

    with torch.no_grad(), _TextBlockCapture(model, source="attention") as capture:
        capture.attention_mask = batch["attention_mask"]
        model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    for hook in hooks:
        hook.remove()

    assert set(capture.activations) == set(raw) == set(range(len(projections)))
    for block_id, hidden in raw.items():
        assert torch.allclose(
            capture.activations[block_id],
            _masked_mean_for_test(hidden, batch["attention_mask"]),
            atol=1e-6,
        )


def _masked_mean_for_test(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.to(dtype=hidden.dtype, device=hidden.device).unsqueeze(-1)
    return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)


def test_steer_text_attention_granularity_is_cached_and_used_live(tmp_path) -> None:
    from merge_and_rebase.rebase.text.steer_text import _TextBlockCapture

    # Seed the expensive linear/JVP split with shape-correct tensors. This test
    # targets the alternate B-side capture and live integration; the linearizer
    # itself is covered separately.
    generator = torch.Generator().manual_seed(123)
    cache = tmp_path / "cache" / "src_to_tgt" / "rte" / "linear"
    labels = torch.tensor([0, 2] * 8)
    for split in ("train", "test"):
        split_dir = cache / split
        split_dir.mkdir(parents=True)
        tensors = {
            "features_A": torch.randn(16, 32, generator=generator),
            "delta_A": torch.randn(16, 32, generator=generator),
            "delta_A_blocks": torch.randn(16, 5, 32, generator=generator),
            "features_B": torch.randn(16, 48, generator=generator),
            "features_B_blocks": {
                block_id: torch.randn(16, 48, generator=generator) for block_id in range(5)
            },
            "y_A": labels,
        }
        for name, value in tensors.items():
            torch.save(value, split_dir / f"{name}.pt")

    prepared, target = _steer_prepare(
        tmp_path,
        feature_regime="linear",
        stage_2_strategy="block_ridge",
        block_source="attention",
    )
    for split in ("train", "test"):
        assert (cache / split / "features_B_blocks_src-attention_pool-mean.pt").exists()
    assert prepared["block_source"] == "attention"

    _, head = text_rebase_head(target)
    batch = _collate([_DictDataset(4)[i] for i in range(4)])
    kwargs = {"input_ids": batch["input_ids"], "attention_mask": batch["attention_mask"]}
    with torch.no_grad():
        with _head_as_identity(target), _TextBlockCapture(
            target, source="attention"
        ) as capture:
            capture.attention_mask = batch["attention_mask"]
            pooled = target(**kwargs).logits
        blocks = dict(capture.activations)
        blocks[len(capture.modules)] = pooled
        baseline = target(**kwargs).logits
        with steer_text_correction_context(SimpleNamespace(model=target), prepared, alpha=1.0):
            corrected = target(**kwargs).logits

    expected = baseline + prepared["correction_fn"]({"global": pooled, "blocks": blocks}) @ head.weight.T
    assert torch.allclose(corrected, expected, atol=1e-4)


def test_steer_text_rejects_block_options_it_would_ignore(tmp_path) -> None:
    with pytest.raises(ValueError, match="require a block-based strategy"):
        _steer_prepare(tmp_path, block_pooling="unitnorm")
    with pytest.raises(ValueError, match="require a block-based strategy"):
        _steer_prepare(tmp_path, block_feature_preprocessing="zscore")
    with pytest.raises(ValueError, match="joint_ridge requires feature_regime='linear'"):
        _steer_prepare(tmp_path, stage_2_strategy="joint_ridge")
    with pytest.raises(ValueError, match="block_pooling must be one of"):
        _steer_prepare(tmp_path, feature_regime="linear", stage_2_strategy="joint_ridge", block_pooling="max")


def test_block_final_norms_follow_each_blocks_own_stack() -> None:
    from merge_and_rebase.rebase.text.steer_text import block_final_norms, block_modules

    model = _tiny_t5(seed=0)
    norms = block_final_norms(model)
    assert len(norms) == len(block_modules(model)) == 4  # 2 encoder + 2 decoder blocks
    assert all(n is model.transformer.encoder.final_layer_norm for n in norms[:2])
    assert all(n is model.transformer.decoder.final_layer_norm for n in norms[2:])


@pytest.mark.parametrize("pooling", ["mean", "unitnorm", "rmsnorm"])
def test_block_capture_pools_normalized_tokens(pooling) -> None:
    from merge_and_rebase.rebase.text.encoder_classifier import masked_mean
    from merge_and_rebase.rebase.text.steer_text import _TextBlockCapture, block_final_norms, block_modules

    model = _tiny_t5(seed=0)
    batch = _collate([_DictDataset(4)[i] for i in range(4)])
    batch["attention_mask"][:, :2] = 0  # padding must be excluded from the mean
    raw: dict[int, torch.Tensor] = {}
    hooks = [
        m.register_forward_hook(lambda _m, _i, out, b=b: raw.__setitem__(b, out[0] if isinstance(out, tuple) else out))
        for b, m in enumerate(block_modules(model))
    ]
    with torch.no_grad(), _TextBlockCapture(model, pooling=pooling) as capture:
        capture.attention_mask = batch["attention_mask"]
        model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    for h in hooks:
        h.remove()

    norms = block_final_norms(model)
    for b, h in raw.items():
        if pooling == "unitnorm":
            h = h / h.norm(dim=-1, keepdim=True)
        elif pooling == "rmsnorm":
            h = norms[b](h)
        assert torch.allclose(capture.activations[b], masked_mean(h, batch["attention_mask"]), atol=1e-6)


def _block_fit_inputs(tmp_path, prepared):
    """What block/joint ridge fit on, rebuilt from the cache and the run's artifacts."""
    from merge_and_rebase.rebase.methods.steer import _cache_split_dir, _load_cached_split

    art = prepared["artifacts"]
    splits = {
        s: _load_cached_split(
            _cache_split_dir(str(tmp_path / "cache"), "src", "tgt", "rte", "linear", s),
            need_source_blocks=True,
            need_target_blocks=True,
        )
        for s in ("train", "test")
    }
    sel = art["selected"]
    total = splits["train"]["delta_A"].double()[sel] @ art["stage1_logit_map"].T @ art["stage1_pinv_w_b"].T
    per_block = splits["train"]["delta_A_blocks"].double()[sel] @ art["stage1_logit_map"].T @ art["stage1_pinv_w_b"].T
    blocks = {s: {int(b): v.double() for b, v in d["features_B_blocks"].items()} for s, d in splits.items()}
    return sel, total, per_block, blocks


def test_steer_text_block_ridge_defaults_are_the_plain_per_block_fit(tmp_path) -> None:
    from merge_and_rebase.rebase.methods.steer import _fit_block_ridge, _predict_block_ridge

    prepared, _ = _steer_prepare(tmp_path, feature_regime="linear", stage_2_strategy="block_ridge")
    state = prepared["artifacts"]["stage2_state"]
    assert state["bias"] is None and state["block_pooling"] == "mean"
    sel, _, per_block, blocks = _block_fit_inputs(tmp_path, prepared)
    # tiny T5: source and target both have 4 residual blocks, so no grouping happens
    expected = _fit_block_ridge(
        {b: v[sel] for b, v in blocks["train"].items()}, per_block, selected=torch.arange(sel.numel()),
        regularization=1.0, mode="independent",
    )
    for got, want in zip(state["coefficients"], expected, strict=True):
        assert torch.allclose(got, want)
    got = prepared["correction_fn"]({"global": blocks["test"][4], "blocks": blocks["test"]})
    assert torch.allclose(got, _predict_block_ridge(expected, blocks["test"]).to(got.dtype))


@pytest.mark.parametrize("preprocessing", ["none", "zscore"])
def test_steer_text_joint_ridge_is_one_ridge_on_normalized_concatenated_blocks(tmp_path, preprocessing) -> None:
    from merge_and_rebase.rebase.methods.steer import _ridge

    prepared, _ = _steer_prepare(
        tmp_path, feature_regime="linear", stage_2_strategy="joint_ridge", ridge_lambda=0.3,
        block_feature_preprocessing=preprocessing,
    )
    sel, total, _, blocks = _block_fit_inputs(tmp_path, prepared)
    xs = {b: v[sel] for b, v in blocks["train"].items()}
    xt = dict(blocks["test"])
    if preprocessing == "zscore":
        for b in xs:
            mu, sd = xs[b].mean(0), xs[b].std(0)
            sd = sd.clamp_min(1e-2 * float(sd.median()))
            xs[b], xt[b] = (xs[b] - mu) / sd, (xt[b] - mu) / sd
    scales = [float(xs[b].square().sum(1).mean().sqrt()) for b in range(len(xs))]
    z_s = torch.cat([xs[b] / scales[b] for b in range(len(xs))], dim=1)
    z_t = torch.cat([xt[b] / scales[b] for b in range(len(xt))], dim=1)
    mean = total.mean(0) if preprocessing == "zscore" else torch.zeros(total.shape[1], dtype=total.dtype)
    expected = z_t @ _ridge(z_s, total - mean, 0.3) + mean

    got = prepared["correction_fn"]({"global": blocks["test"][4], "blocks": blocks["test"]})
    assert torch.allclose(got.double(), expected, atol=1e-5)
    assert prepared["artifacts"]["stage2_state"]["kind"] == "joint_ridge"


@pytest.mark.parametrize("mode", ["independent", "smoothed_residual"])
def test_steer_text_block_ridge_zscore_is_folded_exactly(tmp_path, mode) -> None:
    from merge_and_rebase.rebase.methods.steer import _fit_block_ridge

    prepared, _ = _steer_prepare(
        tmp_path, feature_regime="linear", stage_2_strategy="block_ridge", block_feature_preprocessing="zscore",
        block_ridge_lambda_scaling="trace", ridge_lambda=0.1, block_ridge_mode=mode, rho=1.0,
    )
    sel, _, per_block, blocks = _block_fit_inputs(tmp_path, prepared)
    xs, xt = {}, {}
    for b, v in blocks["train"].items():
        mu, sd = v[sel].mean(0), v[sel].std(0)
        sd = sd.clamp_min(1e-2 * float(sd.median()))
        xs[b], xt[b] = (v[sel] - mu) / sd, (blocks["test"][b] - mu) / sd
    intercepts = per_block.mean(0)
    coefs = _fit_block_ridge(xs, per_block - intercepts, selected=torch.arange(sel.numel()), regularization=0.1,
                             mode=mode, rho=1.0, regularization_scaling="trace")
    expected = sum(xt[b] @ c for b, c in enumerate(coefs)) + intercepts.sum(0)

    got = prepared["correction_fn"]({"global": blocks["test"][4], "blocks": blocks["test"]})
    assert torch.allclose(got.double(), expected, atol=1e-5)


def test_steer_text_pooled_blocks_are_cached_apart_and_used_live(tmp_path) -> None:
    from merge_and_rebase.rebase.text.steer_text import _TextBlockCapture

    mean_run, _ = _steer_prepare(tmp_path, feature_regime="linear", stage_2_strategy="joint_ridge")
    base = tmp_path / "cache" / "src_to_tgt" / "rte" / "linear"
    before = torch.load(base / "train" / "features_B_blocks.pt")

    prepared, target = _steer_prepare(
        tmp_path, feature_regime="linear", stage_2_strategy="joint_ridge", block_pooling="unitnorm"
    )
    for split in ("train", "test"):
        assert (base / split / "features_B_blocks_pool-unitnorm.pt").exists()
    after = torch.load(base / "train" / "features_B_blocks.pt")
    assert all(torch.equal(before[b], after[b]) for b in before), "the mean-pooled cache must be left untouched"
    assert prepared["block_pooling"] == "unitnorm"
    assert prepared["diagnostics"]["stage2_test_acc"] is not None
    assert not all(
        torch.allclose(a, b) for a, b in zip(
            mean_run["artifacts"]["stage2_state"]["coefficients"], prepared["artifacts"]["stage2_state"]["coefficients"]
        )
    ), "unitnorm pooling must change what the ridge sees"

    # Live: the hook must pool the blocks with unitnorm, exactly as the fit did.
    _, head = text_rebase_head(target)
    batch = _collate([_DictDataset(4)[i] for i in range(4)])
    kwargs = {"input_ids": batch["input_ids"], "attention_mask": batch["attention_mask"]}
    with torch.no_grad():
        with _head_as_identity(target), _TextBlockCapture(target, pooling="unitnorm") as capture:
            capture.attention_mask = batch["attention_mask"]
            pooled = target(**kwargs).logits
        blocks = dict(capture.activations)
        blocks[len(capture.modules)] = pooled
        baseline = target(**kwargs).logits
        with steer_text_correction_context(SimpleNamespace(model=target), prepared, alpha=1.0):
            corrected = target(**kwargs).logits
    expected = baseline + prepared["correction_fn"]({"global": pooled, "blocks": blocks}) @ head.weight.T
    assert torch.allclose(corrected, expected, atol=1e-4)


@pytest.mark.parametrize("pooling", ["mean", "unitnorm"])
def test_block_capture_attention_source_reads_the_input_of_the_output_projection(pooling) -> None:
    from merge_and_rebase.rebase.text.encoder_classifier import masked_mean
    from merge_and_rebase.rebase.text.steer_text import _TextBlockCapture, block_modules

    model = _tiny_t5(seed=0)
    batch = _collate([_DictDataset(4)[i] for i in range(4)])
    batch["attention_mask"][:, :2] = 0
    raw: dict[int, torch.Tensor] = {}
    projections = [b.get_submodule("layer.0.SelfAttention.o") for b in block_modules(model)]
    hooks = [o.register_forward_pre_hook(lambda _m, inp, b=b: raw.__setitem__(b, inp[0])) for b, o in enumerate(projections)]
    with torch.no_grad(), _TextBlockCapture(model, pooling=pooling, source="attention") as capture:
        capture.attention_mask = batch["attention_mask"]
        model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    for h in hooks:
        h.remove()
    assert set(capture.activations) == set(raw) == set(range(len(projections)))
    for b, h in raw.items():
        if pooling == "unitnorm":
            h = h / h.norm(dim=-1, keepdim=True)
        assert torch.allclose(capture.activations[b], masked_mean(h, batch["attention_mask"]), atol=1e-6)
    with pytest.raises(ValueError, match="undefined for attention outputs"):
        _TextBlockCapture(model, pooling="rmsnorm", source="attention")


def test_steer_text_attention_source_is_cached_apart_and_used_live(tmp_path) -> None:
    from merge_and_rebase.rebase.text.steer_text import _TextBlockCapture

    _steer_prepare(tmp_path, feature_regime="linear", stage_2_strategy="block_ridge")
    base = tmp_path / "cache" / "src_to_tgt" / "rte" / "linear"
    before = torch.load(base / "train" / "features_B_blocks.pt")

    prepared, target = _steer_prepare(
        tmp_path, feature_regime="linear", stage_2_strategy="block_ridge", block_source="attention",
        block_ridge_lambda_scaling="trace", ridge_lambda=0.1, block_ridge_mode="smoothed_residual", rho=1.0,
    )
    for split in ("train", "test"):
        assert (base / split / "features_B_blocks_src-attention_pool-mean.pt").exists()
    after = torch.load(base / "train" / "features_B_blocks.pt")
    assert all(torch.equal(before[b], after[b]) for b in before), "the residual cache must be left untouched"
    assert prepared["block_source"] == "attention"
    assert prepared["artifacts"]["stage2_state"]["block_source"] == "attention"

    # A second run reads the cache and reproduces the fit exactly.
    again, _ = _steer_prepare(
        tmp_path, feature_regime="linear", stage_2_strategy="block_ridge", block_source="attention",
        block_ridge_lambda_scaling="trace", ridge_lambda=0.1, block_ridge_mode="smoothed_residual", rho=1.0,
    )
    for a, b in zip(prepared["artifacts"]["stage2_state"]["coefficients"],
                    again["artifacts"]["stage2_state"]["coefficients"], strict=True):
        assert torch.equal(a, b)
    assert again["diagnostics"] == prepared["diagnostics"]

    # Live: the hook must capture attention outputs, exactly as the fit's features were.
    _, head = text_rebase_head(target)
    batch = _collate([_DictDataset(4)[i] for i in range(4)])
    kwargs = {"input_ids": batch["input_ids"], "attention_mask": batch["attention_mask"]}
    with torch.no_grad():
        with _head_as_identity(target), _TextBlockCapture(target, source="attention") as capture:
            capture.attention_mask = batch["attention_mask"]
            pooled = target(**kwargs).logits
        blocks = dict(capture.activations)
        blocks[len(capture.modules)] = pooled
        baseline = target(**kwargs).logits
        with steer_text_correction_context(SimpleNamespace(model=target), prepared, alpha=1.0):
            corrected = target(**kwargs).logits
    expected = baseline + prepared["correction_fn"]({"global": pooled, "blocks": blocks}) @ head.weight.T
    assert torch.allclose(corrected, expected, atol=1e-4)


# ---------------------------------------------------------------------------
# target_block_pooling="segments": premise/hypothesis-split block regressors
# ---------------------------------------------------------------------------


class _PairDictDataset(Dataset):
    """Pair-encoded rows: ``premise <eos> hypothesis <eos>``, fixed length, no padding.

    Twin of ``_DictDataset`` (single segment, one trailing eos) but laid out the
    way ``build_nli_tokenized_loader`` pair-encodes premise/hypothesis, which
    ``target_block_pooling="segments"`` needs to locate the two segments.
    """

    def __init__(self, n: int, premise_len: int = 3, hyp_len: int = 2, seed: int = 0, classes: int = 2) -> None:
        g = torch.Generator().manual_seed(seed)
        premise = torch.randint(2, VOCAB, (n, premise_len), generator=g)
        hypothesis = torch.randint(2, VOCAB, (n, hyp_len), generator=g)
        eos_col = torch.full((n, 1), EOS, dtype=torch.long)
        self.input_ids = torch.cat([premise, eos_col, hypothesis, eos_col], dim=1)
        self.attention_mask = torch.ones_like(self.input_ids)
        self.local = torch.arange(n) % classes
        self.head_class_ids = [0, 2] if classes == 2 else list(range(classes))
        self.labels = torch.tensor([self.head_class_ids[int(y)] for y in self.local])

    def __len__(self) -> int:
        return self.input_ids.shape[0]

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": self.labels[idx],
        }


def _pair_text_loaders(n: int = 16, seed: int = 0) -> SimpleNamespace:
    train, test = _PairDictDataset(n, seed=seed), _PairDictDataset(n, seed=seed + 1)
    return SimpleNamespace(
        train=_loader(train),
        test=_loader(test),
        local_labels={"train": train.local.tolist(), "test": test.local.tolist()},
        mask_class=sorted(set(train.head_class_ids)),
    )


def _steer_prepare_encoder(tmp_path, *, target_loaders=None, target_layers: int = 2, **overrides):
    """``_steer_prepare`` twin for an encoder-only target (the only architecture
    ``target_block_pooling="segments"`` accepts), with pair-encoded loaders by
    default so the premise/hypothesis boundary actually exists."""
    source_pre = _tiny_t5_encoder(d_model=32, seed=0)
    source_ft = _tiny_t5_encoder(d_model=32, seed=1)
    target = _tiny_t5_encoder(d_model=48, num_layers=target_layers, seed=2)

    params = {
        "feature_regime": "linear",
        "stage_2_strategy": "block_ridge",
        "few_shot": 4,
        "feature_cache_dir": str(tmp_path / "cache"),
        "seed": 0,
        "verbose": False,
    }
    params.update(overrides)

    prepared = get_method("steer_text").prepare(
        llm_source=SimpleNamespace(model=source_ft),
        llm_source_pretrained=SimpleNamespace(model=source_pre),
        llm_target=SimpleNamespace(model=target),
        source_loaders=_pair_text_loaders(),
        target_loaders=target_loaders if target_loaders is not None else _pair_text_loaders(),
        task="rte",
        mask_class=[0, 2],
        device="cpu",
        source_tag="src_enc",
        target_tag="tgt_enc",
        **params,
    )
    return prepared, target


def test_target_block_pooling_rejects_a_decoder_having_target(tmp_path) -> None:
    """A decoder block never sees the encoder's premise/hypothesis sequence."""
    with pytest.raises(ValueError, match="encoder-only target"):
        _steer_prepare(
            tmp_path, feature_regime="linear", stage_2_strategy="block_ridge", target_block_pooling="segments"
        )


def test_target_block_pooling_rejects_non_default_block_pooling(tmp_path) -> None:
    with pytest.raises(ValueError, match="requires block_pooling='mean'"):
        _steer_prepare(
            tmp_path, feature_regime="linear", stage_2_strategy="block_ridge",
            target_block_pooling="segments", block_pooling="unitnorm",
        )


def test_target_block_pooling_segments_composes_with_attention_source(tmp_path) -> None:
    """segments + block_source='attention' recomputes B's attention blocks under their
    own segment-pooled cache file, leaving both the plain attention cache and the
    residual "linear" split (features_A/delta_A/etc, which do not depend on B's block
    source at all) untouched -- unlike block_source='residual', where segments changes
    the *primary* split's own residual blocks and needs a whole separate cache dir."""
    from merge_and_rebase.rebase.text.steer_text import _TextBlockCapture

    _steer_prepare_encoder(tmp_path, block_source="attention", block_ridge_lambda_scaling="trace", ridge_lambda=0.1)
    base = tmp_path / "cache" / "src_enc_to_tgt_enc" / "rte" / "linear"
    before_split = torch.load(base / "train" / "features_A.pt")
    before_attn = torch.load(base / "train" / "features_B_blocks_src-attention_pool-mean.pt")

    prepared, target = _steer_prepare_encoder(
        tmp_path, target_block_pooling="segments", block_source="attention",
        block_ridge_lambda_scaling="trace", ridge_lambda=0.1,
    )
    for split in ("train", "test"):
        assert (base / split / "features_B_blocks_src-attention_pool-mean_segpool.pt").exists()
    assert torch.equal(before_split, torch.load(base / "train" / "features_A.pt")), (
        "the A-side jvp split must not be recomputed under a decorated cache key"
    )
    after_attn = torch.load(base / "train" / "features_B_blocks_src-attention_pool-mean.pt")
    assert all(torch.equal(before_attn[b], after_attn[b]) for b in before_attn), (
        "the plain (non-segment-pooled) attention cache must be left untouched"
    )
    assert prepared["target_block_pooling"] == "segments"
    assert prepared["block_source"] == "attention"

    # Every block is 3x the plain attention source's own width (num_heads*d_kv, not
    # necessarily d_model -- see block_attention_out_projections).
    segpool_train = torch.load(base / "train" / "features_B_blocks_src-attention_pool-mean_segpool.pt")
    for b, v in segpool_train.items():
        assert v.shape[-1] == 3 * before_attn[b].shape[-1]

    # Live: the hook must segment-pool the *attention* blocks, exactly as the fit did.
    _, head = text_rebase_head(target)
    batch = _collate([_PairDictDataset(4)[i] for i in range(4)])
    kwargs = {"input_ids": batch["input_ids"], "attention_mask": batch["attention_mask"]}
    with torch.no_grad():
        with _head_as_identity(target), _TextBlockCapture(target, source="attention", segment_pooling=True) as capture:
            capture.attention_mask = batch["attention_mask"]
            capture.input_ids = batch["input_ids"]
            pooled = target(**kwargs).logits
        blocks = dict(capture.activations)
        blocks[len(capture.modules)] = pooled
        baseline = target(**kwargs).logits
        with steer_text_correction_context(SimpleNamespace(model=target), prepared, alpha=1.0):
            corrected = target(**kwargs).logits
    expected = baseline + prepared["correction_fn"]({"global": pooled, "blocks": blocks}) @ head.weight.T
    assert torch.allclose(corrected, expected, atol=1e-4)


def test_target_block_pooling_rejects_joint_ridge(tmp_path) -> None:
    with pytest.raises(ValueError, match="joint_ridge with logit_distill"):
        _steer_prepare(
            tmp_path, feature_regime="linear", stage_2_strategy="joint_ridge", target_block_pooling="segments"
        )


def test_target_block_pooling_rejects_a_row_with_a_single_eos(tmp_path) -> None:
    """A single-segment (one-eos) target row has no hypothesis boundary to split at."""
    with pytest.raises(ValueError, match="fewer than 2 EOS"):
        _steer_prepare_encoder(tmp_path, target_block_pooling="segments", target_loaders=_text_loaders())


def test_block_capture_segment_pooling_matches_the_pair_split() -> None:
    from merge_and_rebase.rebase.text.encoder_classifier import segment_pooled
    from merge_and_rebase.rebase.text.steer_text import _TextBlockCapture

    model = _tiny_t5_encoder(seed=0)
    batch = _collate([_PairDictDataset(4)[i] for i in range(4)])
    raw: dict[int, torch.Tensor] = {}
    hooks = [
        m.register_forward_hook(lambda _m, _i, out, b=b: raw.__setitem__(b, out[0] if isinstance(out, tuple) else out))
        for b, m in enumerate(block_modules(model))
    ]
    with torch.no_grad(), _TextBlockCapture(model, segment_pooling=True) as capture:
        capture.attention_mask = batch["attention_mask"]
        capture.input_ids = batch["input_ids"]
        model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    for h in hooks:
        h.remove()

    assert set(capture.activations) == set(raw)
    for b, h in raw.items():
        expected = segment_pooled(h, batch["attention_mask"], batch["input_ids"], EOS)
        assert torch.allclose(capture.activations[b], expected, atol=1e-6)
        assert capture.activations[b].shape[-1] == 3 * h.shape[-1]

    with pytest.raises(ValueError, match="pooling='mean' only"):
        _TextBlockCapture(model, pooling="unitnorm", segment_pooling=True)


def test_steer_text_segment_pooled_blocks_are_cached_apart_and_used_live(tmp_path) -> None:
    from merge_and_rebase.rebase.text.steer_text import _TextBlockCapture

    _steer_prepare_encoder(tmp_path, block_ridge_lambda_scaling="trace", ridge_lambda=0.1)
    base_global = tmp_path / "cache" / "src_enc_to_tgt_enc" / "rte" / "linear"
    base_segpool = tmp_path / "cache" / "src_enc_to_tgt_enc" / "rte" / "linear__segpool"
    before = torch.load(base_global / "train" / "features_B_blocks.pt")

    prepared, target = _steer_prepare_encoder(
        tmp_path, target_block_pooling="segments", block_ridge_lambda_scaling="trace", ridge_lambda=0.1,
    )
    for split in ("train", "test"):
        assert (base_segpool / split / "features_B_blocks.pt").exists()
    after = torch.load(base_global / "train" / "features_B_blocks.pt")
    assert all(torch.equal(before[b], after[b]) for b in before), "the global-pooled cache must be left untouched"
    assert prepared["target_block_pooling"] == "segments"
    assert prepared["artifacts"]["stage2_state"]["target_block_pooling"] == "segments"

    # Residual blocks are 3D wide (premise/hypothesis/global); the output block stays D.
    segpool_train = torch.load(base_segpool / "train" / "features_B_blocks.pt")
    num_residual = len(segpool_train) - 1
    d_model = 48
    for b in range(num_residual):
        assert segpool_train[b].shape[-1] == 3 * d_model
    assert segpool_train[num_residual].shape[-1] == d_model

    # Live: the hook must segment-pool the blocks exactly as the fit did.
    _, head = text_rebase_head(target)
    batch = _collate([_PairDictDataset(4)[i] for i in range(4)])
    kwargs = {"input_ids": batch["input_ids"], "attention_mask": batch["attention_mask"]}
    with torch.no_grad():
        with _head_as_identity(target), _TextBlockCapture(target, segment_pooling=True) as capture:
            capture.attention_mask = batch["attention_mask"]
            capture.input_ids = batch["input_ids"]
            pooled = target(**kwargs).logits
        blocks = dict(capture.activations)
        blocks[len(capture.modules)] = pooled
        baseline = target(**kwargs).logits
        with steer_text_correction_context(SimpleNamespace(model=target), prepared, alpha=1.0):
            corrected = target(**kwargs).logits
    expected = baseline + prepared["correction_fn"]({"global": pooled, "blocks": blocks}) @ head.weight.T
    assert torch.allclose(corrected, expected, atol=1e-4)


def test_block_group_strategy_last_keeps_only_the_deepest_block_of_each_group(tmp_path) -> None:
    """A 4-layer target grouped down to A's 2 blocks: 'concat' yields 6D regressors under
    segment pooling (blocks 2g and 2g+1 side by side); 'last' keeps only block 2g+1's 3D."""
    from merge_and_rebase.rebase.methods.steer import _predict_block_ridge
    from merge_and_rebase.rebase.text.steer_text import _TextBlockCapture

    kwargs = dict(
        target_block_pooling="segments", target_layers=4, block_ridge_lambda_scaling="trace", ridge_lambda=0.1
    )
    concat_run, _ = _steer_prepare_encoder(tmp_path, block_group_strategy="concat", **kwargs)
    last_run, target = _steer_prepare_encoder(tmp_path, block_group_strategy="last", **kwargs)

    d_model = 48
    num_groups = concat_run["num_source_blocks"] - 1
    concat_coefs = concat_run["artifacts"]["stage2_state"]["coefficients"]
    last_coefs = last_run["artifacts"]["stage2_state"]["coefficients"]
    assert last_run["artifacts"]["stage2_state"]["block_group_strategy"] == "last"
    for g in range(num_groups):
        assert concat_coefs[g].shape[0] == 6 * d_model
        assert last_coefs[g].shape[0] == 3 * d_model
    assert last_coefs[num_groups].shape[0] == d_model  # the output block is never grouped

    # correction_fn == the fit's coefficients applied to the deepest block of each pair only.
    base = tmp_path / "cache" / "src_enc_to_tgt_enc" / "rte" / "linear__segpool"
    test_blocks = {int(b): v.double() for b, v in torch.load(base / "test" / "features_B_blocks.pt").items()}
    grouped = {g: test_blocks[2 * g + 1] for g in range(num_groups)}
    grouped[num_groups] = test_blocks[len(test_blocks) - 1]
    got = last_run["correction_fn"]({"global": test_blocks[len(test_blocks) - 1], "blocks": test_blocks})
    assert torch.allclose(got.double(), _predict_block_ridge(last_coefs, grouped), atol=1e-6)

    # Live: the hook applies the same grouping as the fit.
    _, head = text_rebase_head(target)
    batch = _collate([_PairDictDataset(4)[i] for i in range(4)])
    kw = {"input_ids": batch["input_ids"], "attention_mask": batch["attention_mask"]}
    with torch.no_grad():
        with _head_as_identity(target), _TextBlockCapture(target, segment_pooling=True) as capture:
            capture.attention_mask = batch["attention_mask"]
            capture.input_ids = batch["input_ids"]
            pooled = target(**kw).logits
        blocks = dict(capture.activations)
        blocks[len(capture.modules)] = pooled
        baseline = target(**kw).logits
        with steer_text_correction_context(SimpleNamespace(model=target), last_run, alpha=1.0):
            corrected = target(**kw).logits
    expected = baseline + last_run["correction_fn"]({"global": pooled, "blocks": blocks}) @ head.weight.T
    assert torch.allclose(corrected, expected, atol=1e-4)


def test_steer_text_correction_context_raises_without_input_ids(tmp_path) -> None:
    """Defensive guard: the hook must not silently fall back to global pooling."""
    prepared, target = _steer_prepare_encoder(tmp_path, target_block_pooling="segments")
    batch = _collate([_PairDictDataset(4)[i] for i in range(4)])
    with torch.no_grad(), steer_text_correction_context(SimpleNamespace(model=target), prepared, alpha=1.0):
        with pytest.raises(RuntimeError, match="needs input_ids"):
            target(inputs_embeds=target.get_input_embeddings()(batch["input_ids"]), attention_mask=batch["attention_mask"])


def test_steer_text_detects_an_unloaded_checkpoint(tmp_path) -> None:
    same = _tiny_t5(seed=0)
    with pytest.raises(ValueError, match="identical to the pretrained"):
        get_method("steer_text").prepare(
            llm_source=SimpleNamespace(model=same),
            llm_source_pretrained=SimpleNamespace(model=same),
            llm_target=SimpleNamespace(model=_tiny_t5(d_model=48, seed=2)),
            source_loaders=_text_loaders(),
            target_loaders=_text_loaders(),
            task="rte",
            device="cpu",
            few_shot=4,
            feature_cache_dir=str(tmp_path / "cache"),
            verbose=False,
        )


def text_rebase_head(model):
    from merge_and_rebase.rebase.text import head_linear

    return head_linear(model)


def test_neutralize_intermediate_head_layers_makes_t5s_dense_an_identity() -> None:
    from merge_and_rebase.rebase.text import neutralize_intermediate_head_layers

    model = _tiny_t5(seed=0)
    dense = model.classification_head.dense
    assert not torch.equal(dense.weight, torch.eye(dense.weight.shape[0]))

    written = neutralize_intermediate_head_layers(model)

    assert torch.equal(dense.weight, torch.eye(dense.weight.shape[0]))
    assert torch.equal(dense.bias, torch.zeros_like(dense.bias))
    # The written tensors are what a task-head payload must carry to restore
    # this same space at injection time.
    assert set(written) == {"classification_head.dense.weight", "classification_head.dense.bias"}


def test_neutralize_intermediate_head_layers_is_a_noop_without_one() -> None:
    from merge_and_rebase.rebase.text import neutralize_intermediate_head_layers

    assert neutralize_intermediate_head_layers(_tiny_qwen(seed=0)) == {}


def test_train_linear_probe_head_starts_from_the_head_already_in_the_model() -> None:
    """It must not re-initialize the head: steer_text's correction is fit via
    pinv(w_b) against the head that is live at prepare() time, so a fresh draw
    here would discard the readout the correction only works through."""
    from merge_and_rebase.rebase.text import train_linear_probe_head

    model = _tiny_t5(seed=0)
    loaders = _text_loaders(n=8, seed=0)

    marker = torch.full_like(model.classification_head.out_proj.weight, 0.123)
    with torch.no_grad():
        model.classification_head.out_proj.weight.copy_(marker)

    # lr=0 -> Adam applies no update, so anything that changed came from a reset.
    train_linear_probe_head(model, loaders.train, device="cpu", mask_class=loaders.mask_class, lr=0.0, steps=1)

    assert torch.equal(model.classification_head.out_proj.weight, marker)


def test_train_linear_probe_head_fits_a_few_shot_support_set() -> None:
    from merge_and_rebase.rebase.text import train_linear_probe_head

    model = _tiny_t5(seed=0)
    loaders = _text_loaders(n=12, seed=0)  # classes=2 default -> head_class_ids [0, 2]

    original_backbone = {n: p.clone() for n, p in model.named_parameters() if "classification_head" not in n}
    original_dense = {n: p.clone() for n, p in model.named_parameters() if "classification_head.dense" in n}
    original_out_proj = {n: p.clone() for n, p in model.named_parameters() if "classification_head.out_proj" in n}

    trained = train_linear_probe_head(
        model,
        loaders.train,
        device="cpu",
        mask_class=loaders.mask_class,
        lr=0.05,
        steps=50,
        eval_loaders={"support": loaders.train},
    )

    # Backbone must stay untouched -- only the head's final linear is ever trained.
    for n, p in model.named_parameters():
        if "classification_head" not in n:
            assert torch.equal(p, original_backbone[n])
    # T5's intermediate layer (dense) must ALSO stay untouched: steer_text's cached
    # features/correction are fit against that exact draw, so resetting it here
    # would invalidate them (see the function's docstring).
    for n, p in model.named_parameters():
        if n in original_dense:
            assert torch.equal(p, original_dense[n])
    # out_proj (the actual linear probe) must have moved from its starting point.
    assert any(not torch.equal(p, original_out_proj[n]) for n, p in model.named_parameters() if n in original_out_proj)
    # requires_grad is restored to its pre-call state (a fresh model: all True).
    assert all(p.requires_grad for p in model.parameters())
    # Returned dict contains exactly out_proj's own qualified parameter names/shapes
    # -- NOT dense, which was never touched.
    assert set(trained) == set(original_out_proj)
    for n, p in original_out_proj.items():
        assert trained[n].shape == p.shape

    # It should have actually fit the tiny few-shot set (near-perfect train accuracy).
    model.eval()
    idx = torch.tensor(loaders.mask_class, dtype=torch.long)
    correct, total = 0, 0
    with torch.no_grad():
        for batch in loaders.train:
            logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
            pred = idx[logits.index_select(dim=1, index=idx).argmax(dim=-1)]
            correct += int((pred == batch["labels"]).sum())
            total += int(batch["labels"].numel())
    assert correct / total >= 0.9


@pytest.mark.parametrize("dropout", [False, True])
def test_train_linear_probe_head_dropout_switch_sets_the_backbone_mode(dropout: bool) -> None:
    """dropout=False must keep every Dropout in eval mode for the whole probe loop.

    Recorded from the Dropout modules themselves rather than from `model.training`,
    because what matters is what the frozen backbone's features saw. The True case
    pins the legacy default, which older linear-probe configs rely on to reproduce.
    """
    from merge_and_rebase.rebase.text import train_linear_probe_head

    model = _tiny_t5_encoder(seed=0)
    loaders = _text_loaders(n=12, seed=0)
    seen: list[bool] = []
    dropouts = [m for m in model.modules() if isinstance(m, torch.nn.Dropout)]
    assert dropouts, "the tiny encoder should carry the same Dropout modules as t5-large"
    handles = [m.register_forward_pre_hook(lambda mod, _args: seen.append(mod.training)) for m in dropouts]
    try:
        train_linear_probe_head(
            model, loaders.train, device="cpu", mask_class=loaders.mask_class, lr=0.05, steps=2, dropout=dropout,
        )
    finally:
        for h in handles:
            h.remove()

    assert seen
    assert set(seen) == {dropout}
    assert not model.training  # always handed back in eval(), whichever path ran


def test_train_linear_probe_head_feature_cache_matches_recomputing() -> None:
    """Caching the head's inputs must change the cost, not the result.

    A frozen backbone in eval() returns the same features every epoch, so the two
    paths differ only in how often they compute them -- if this drifts, the cache is
    pairing features with the wrong labels or missing the steer correction hook.
    """
    from merge_and_rebase.rebase.text import train_linear_probe_head

    kwargs = dict(device="cpu", lr=0.05, steps=5, dropout=False)
    model_a, loaders_a = _tiny_t5_encoder(seed=0), _text_loaders(n=12, seed=0)
    cached = train_linear_probe_head(
        model_a, loaders_a.train, mask_class=loaders_a.mask_class, cache_features=True, **kwargs
    )
    model_b, loaders_b = _tiny_t5_encoder(seed=0), _text_loaders(n=12, seed=0)
    recomputed = train_linear_probe_head(
        model_b, loaders_b.train, mask_class=loaders_b.mask_class, cache_features=False, **kwargs
    )

    assert set(cached) == set(recomputed)
    for name, tensor in cached.items():
        torch.testing.assert_close(tensor, recomputed[name], rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------------------
# RoBERTa as the *target* (T5 source): model kind, attention path, segments, cache reuse
# ---------------------------------------------------------------------------

RB_BOS, RB_PAD, RB_EOS = 0, 1, 2


def _tiny_roberta_encoder(hidden: int = 48, num_layers: int = 2, seed: int = 0):
    from transformers import RobertaConfig

    from merge_and_rebase.rebase.text.encoder_classifier import RobertaEncoderForSequenceClassification

    torch.manual_seed(seed)
    config = RobertaConfig(
        vocab_size=VOCAB, hidden_size=hidden, num_hidden_layers=num_layers, num_attention_heads=2,
        intermediate_size=2 * hidden, max_position_embeddings=40, pad_token_id=RB_PAD, bos_token_id=RB_BOS,
        eos_token_id=RB_EOS, num_labels=NUM_LABELS, hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0,
    )
    return RobertaEncoderForSequenceClassification(config).eval()


class _RobertaPairDataset(Dataset):
    """``<s> premise </s></s> hypothesis </s>`` rows, the same examples/labels as ``_PairDictDataset``."""

    def __init__(self, n: int, premise_len: int = 3, hyp_len: int = 2, seed: int = 0, classes: int = 2,
                 label_shift: int = 0) -> None:
        g = torch.Generator().manual_seed(seed + 100)
        col = lambda v: torch.full((n, 1), v, dtype=torch.long)  # noqa: E731
        premise = torch.randint(3, VOCAB, (n, premise_len), generator=g)
        hypothesis = torch.randint(3, VOCAB, (n, hyp_len), generator=g)
        self.input_ids = torch.cat([col(RB_BOS), premise, col(RB_EOS), col(RB_EOS), hypothesis, col(RB_EOS)], dim=1)
        self.attention_mask = torch.ones_like(self.input_ids)
        self.local = (torch.arange(n) + label_shift) % classes
        self.head_class_ids = [0, 2] if classes == 2 else list(range(classes))
        self.labels = torch.tensor([self.head_class_ids[int(y)] for y in self.local])

    def __len__(self) -> int:
        return self.input_ids.shape[0]

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {"input_ids": self.input_ids[idx], "attention_mask": self.attention_mask[idx], "labels": self.labels[idx]}


def _roberta_pair_loaders(n: int = 16, seed: int = 0, label_shift: int = 0) -> SimpleNamespace:
    train, test = _RobertaPairDataset(n, seed=seed, label_shift=label_shift), _RobertaPairDataset(n, seed=seed + 1, label_shift=label_shift)
    return SimpleNamespace(
        train=_loader(train), test=_loader(test),
        local_labels={"train": train.local.tolist(), "test": test.local.tolist()},
        mask_class=sorted(set(train.head_class_ids)),
    )


def _steer_prepare_roberta(tmp_path, *, target_loaders=None, target_tag="tgt_rob", **overrides):
    """T5-encoder source (own tokenization) -> tiny RoBERTa target (its own tokenization)."""
    source_pre = _tiny_t5_encoder(d_model=32, seed=0)
    source_ft = _tiny_t5_encoder(d_model=32, seed=1)
    target = _tiny_roberta_encoder(hidden=48, seed=2)
    params = {
        "feature_regime": "linear", "stage_2_strategy": "block_ridge", "few_shot": 4,
        "feature_cache_dir": str(tmp_path / "cache"), "seed": 0, "verbose": False,
    }
    params.update(overrides)
    prepared = get_method("steer_text").prepare(
        llm_source=SimpleNamespace(model=source_ft),
        llm_source_pretrained=SimpleNamespace(model=source_pre),
        llm_target=SimpleNamespace(model=target),
        source_loaders=_pair_text_loaders(),
        target_loaders=target_loaders if target_loaders is not None else _roberta_pair_loaders(),
        task="rte", mask_class=[0, 2], device="cpu", source_tag="src_enc", target_tag=target_tag, **params,
    )
    return prepared, target


def test_roberta_attention_source_reads_the_input_of_attention_output_dense() -> None:
    from merge_and_rebase.rebase.text.encoder_classifier import masked_mean
    from merge_and_rebase.rebase.text.steer_text import _TextBlockCapture, block_modules

    model = _tiny_roberta_encoder(seed=0)
    batch = _collate([_RobertaPairDataset(4)[i] for i in range(4)])
    raw: dict[int, torch.Tensor] = {}
    projections = [b.get_submodule("attention.output.dense") for b in block_modules(model)]
    hooks = [o.register_forward_pre_hook(lambda _m, inp, b=b: raw.__setitem__(b, inp[0])) for b, o in enumerate(projections)]
    with torch.no_grad(), _TextBlockCapture(model, source="attention") as capture:
        capture.attention_mask = batch["attention_mask"]
        model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    for h in hooks:
        h.remove()
    assert set(capture.activations) == set(raw) == set(range(len(projections)))
    for b, h in raw.items():
        assert torch.allclose(capture.activations[b], masked_mean(h, batch["attention_mask"]), atol=1e-6)


def test_roberta_segment_pooling_uses_the_roberta_layout() -> None:
    from merge_and_rebase.rebase.text.encoder_classifier import segment_pooled
    from merge_and_rebase.rebase.text.steer_text import _TextBlockCapture, block_modules

    model = _tiny_roberta_encoder(seed=0)
    batch = _collate([_RobertaPairDataset(4)[i] for i in range(4)])
    raw: dict[int, torch.Tensor] = {}
    hooks = [
        m.register_forward_hook(lambda _m, _i, out, b=b: raw.__setitem__(b, out[0] if isinstance(out, tuple) else out))
        for b, m in enumerate(block_modules(model))
    ]
    with torch.no_grad(), _TextBlockCapture(model, segment_pooling=True) as capture:
        capture.attention_mask, capture.input_ids = batch["attention_mask"], batch["input_ids"]
        model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    for h in hooks:
        h.remove()
    assert (capture.separator_eos, capture.bos_token_id, capture.eos_token_id) == (2, RB_BOS, RB_EOS)
    for b, h in raw.items():
        expected = segment_pooled(h, batch["attention_mask"], batch["input_ids"], RB_EOS, separator_eos=2, bos_token_id=RB_BOS)
        assert torch.allclose(capture.activations[b], expected, atol=1e-6)
        assert capture.activations[b].shape[-1] == 3 * h.shape[-1]


def test_segment_pooling_refuses_an_unknown_pair_layout() -> None:
    from transformers import BertConfig, BertModel

    from merge_and_rebase.rebase.text.steer_text import _TextBlockCapture

    bert = BertModel(BertConfig(vocab_size=VOCAB, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                                intermediate_size=32, eos_token_id=2))
    with pytest.raises(ValueError, match="pair-encoding layout"):
        _TextBlockCapture(bert, segment_pooling=True)


@pytest.mark.parametrize(
    "overrides",
    [
        {"block_source": "attention", "target_block_pooling": "segments"},
        {"block_source": "attention"},
        {"block_source": "residual"},
        {"block_source": "residual", "target_block_pooling": "segments"},
        {"stage_2_strategy": "global_ridge"},
        {"stage_2_strategy": "global_mlp", "mlp_epochs": 3},
    ],
    ids=["attn+segments", "attn+global", "residual+global", "residual+segments", "global_ridge", "global_mlp"],
)
def test_steer_text_runs_on_a_roberta_target(tmp_path, overrides) -> None:
    prepared, target = _steer_prepare_roberta(tmp_path, block_ridge_lambda_scaling="trace" if overrides.get("stage_2_strategy", "block_ridge") == "block_ridge" else "none", ridge_lambda=0.1, **overrides)
    assert all(v == v for v in prepared["diagnostics"].values())
    batch = _collate([_RobertaPairDataset(4)[i] for i in range(4)])
    kw = {"input_ids": batch["input_ids"], "attention_mask": batch["attention_mask"]}
    with torch.no_grad():
        baseline = target(**kw).logits
        with steer_text_correction_context(SimpleNamespace(model=target), prepared, alpha=1.0):
            corrected = target(**kw).logits
    assert torch.isfinite(corrected).all() and not torch.allclose(corrected, baseline)


def test_roberta_attention_segments_live_matches_the_fit(tmp_path) -> None:
    from merge_and_rebase.rebase.text.steer_text import _TextBlockCapture

    prepared, target = _steer_prepare_roberta(
        tmp_path, block_source="attention", target_block_pooling="segments", block_ridge_lambda_scaling="trace",
        ridge_lambda=0.1, block_ridge_mode="smoothed_residual", rho=0.9,
    )
    _, head = text_rebase_head(target)
    batch = _collate([_RobertaPairDataset(4)[i] for i in range(4)])
    kw = {"input_ids": batch["input_ids"], "attention_mask": batch["attention_mask"]}
    with torch.no_grad():
        with _head_as_identity(target), _TextBlockCapture(target, source="attention", segment_pooling=True) as capture:
            capture.attention_mask, capture.input_ids = batch["attention_mask"], batch["input_ids"]
            pooled = target(**kw).logits
        blocks = dict(capture.activations)
        blocks[len(capture.modules)] = pooled
        baseline = target(**kw).logits
        with steer_text_correction_context(SimpleNamespace(model=target), prepared, alpha=1.0):
            corrected = target(**kw).logits
    expected = baseline + prepared["correction_fn"]({"global": pooled, "blocks": blocks}) @ head.weight.T
    assert torch.allclose(corrected, expected, atol=1e-4)


def test_reuse_source_features_takes_the_source_side_from_another_targets_cache(tmp_path, monkeypatch) -> None:
    """The A side (jvp per block) is target-independent: a RoBERTa run reuses a T5 target's copy of it
    and computes only B's side."""
    from merge_and_rebase.rebase.text import steer_text as st

    _steer_prepare_encoder(tmp_path)  # fills src_enc_to_tgt_enc/rte/linear with the full split (T5 target)
    old = tmp_path / "cache" / "src_enc_to_tgt_enc" / "rte" / "linear"
    new = tmp_path / "cache" / "src_enc_to_tgt_rob" / "rte" / "linear"

    def _boom(**_kwargs):
        raise AssertionError("the source-side jvp pass must not run when the source side is reused")

    monkeypatch.setattr(st, "_collect_linear_split", _boom)
    prepared, _ = _steer_prepare_roberta(tmp_path, reuse_source_features_from="tgt_enc")

    for split in ("train", "test"):
        for name in ("features_A", "delta_A", "delta_A_blocks", "y_A"):
            assert torch.equal(torch.load(old / split / f"{name}.pt"), torch.load(new / split / f"{name}.pt")), name
        blocks = torch.load(new / split / "features_B_blocks.pt")
        assert len(blocks) == 3 and all(v.shape[-1] == 48 for v in blocks.values())  # 2 layers + output, RoBERTa width
    assert 0.0 <= prepared["diagnostics"]["stage2_test_acc"] <= 1.0

    # The new pair is self-sufficient afterwards: a second run needs neither the old cache nor the option.
    again, _ = _steer_prepare_roberta(tmp_path)
    assert again["diagnostics"] == prepared["diagnostics"]


def test_reuse_source_features_guards(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="not found"):
        _steer_prepare_roberta(tmp_path, reuse_source_features_from="no_such_target")
    with pytest.raises(ValueError, match="own target tag"):
        _steer_prepare_roberta(tmp_path, reuse_source_features_from="tgt_rob")

    _steer_prepare_encoder(tmp_path)
    with pytest.raises(ValueError, match="do not line up"):
        _steer_prepare_roberta(
            tmp_path, reuse_source_features_from="tgt_enc", target_tag="tgt_rob_shifted",
            target_loaders=_roberta_pair_loaders(label_shift=1),
        )


# --------------------------------------------------------------------------
# theseus across families: T5 encoder -> RoBERTa
# --------------------------------------------------------------------------


def test_t5_to_roberta_module_names_cover_the_six_matrices_only() -> None:
    from merge_and_rebase.rebase.text import t5_to_roberta_module_name as rename

    p = "transformer.encoder.block.3.layer."
    assert rename(p + "0.SelfAttention.q") == "roberta.encoder.layer.3.attention.self.query"
    assert rename(p + "0.SelfAttention.k") == "roberta.encoder.layer.3.attention.self.key"
    assert rename(p + "0.SelfAttention.v") == "roberta.encoder.layer.3.attention.self.value"
    assert rename(p + "0.SelfAttention.o") == "roberta.encoder.layer.3.attention.output.dense"
    assert rename(p + "1.DenseReluDense.wi") == "roberta.encoder.layer.3.intermediate.dense"
    assert rename(p + "1.DenseReluDense.wo") == "roberta.encoder.layer.3.output.dense"
    for other in (p + "0.layer_norm", p + "0.SelfAttention.relative_attention_bias", "transformer.shared",
                  "transformer.encoder.final_layer_norm", "classification_head.dense", "transformer.encoder"):
        assert rename(other) is None, other


def test_t5_delta_remap_keeps_weights_of_the_six_matrices() -> None:
    from merge_and_rebase.rebase.text import remap_t5_delta_to_roberta

    source = _tiny_t5_encoder(d_model=32, num_layers=2, seed=0)
    delta = {k: torch.ones_like(v) for k, v in source.state_dict().items()}
    remapped = remap_t5_delta_to_roberta(delta)

    assert len(remapped) == 2 * 6
    target_names = set(_tiny_roberta_encoder(hidden=32, num_layers=2).state_dict())
    assert set(remapped) <= target_names
    assert all(k.endswith(".weight") for k in remapped)


def test_renamed_view_reports_target_names_and_keeps_the_forward() -> None:
    from merge_and_rebase.rebase.text import t5_to_roberta_module_name

    model = _tiny_t5_encoder(d_model=32, num_layers=2, seed=0)
    shim = TextEncoderShim(model, PAD, module_rename=t5_to_roberta_module_name)
    names = [n for n, _ in shim.visual.named_modules() if n]

    assert len(names) == 12 and all(n.startswith("roberta.encoder.layer.") for n in names)
    batch = next(iter(_loader(_DictDataset(4, seed=0))))
    plain = TextEncoderShim(model, PAD).encode_image(batch["input_ids"])
    assert torch.allclose(shim.encode_image(batch["input_ids"]), plain)


def test_theseus_transports_t5_deltas_into_roberta() -> None:
    from merge_and_rebase.rebase.text import remap_t5_delta_to_roberta, t5_to_roberta_module_name

    source_base, source_tuned = _tiny_t5_encoder(d_model=32, seed=0), _tiny_t5_encoder(d_model=32, seed=1)
    target = _tiny_roberta_encoder(hidden=48, seed=2)
    target_sd = {k: v.float() for k, v in target.state_dict().items()}
    delta = remap_t5_delta_to_roberta(_delta_between(source_base, source_tuned))
    method = get_method("theseus")
    prepared = method.prepare(
        source_model=TextEncoderShim(source_base, PAD, module_rename=t5_to_roberta_module_name),
        target_model=TextEncoderShim(target, RB_PAD),
        source_dataloader=alias_inputs_loader(_loader(_DictDataset(16, seed=0))),
        target_dataloader=alias_inputs_loader(_loader(_RobertaPairDataset(16, seed=0))),
        target_base=target_sd, delta=delta, device="cpu", seq_align="interpolate", patch_qkv=False,
        verbose=False, show_progress=False,
    )
    out = method.transport(
        source_base={k: v.float() for k, v in source_base.state_dict().items()},
        target_base=target_sd, delta=delta, prepared=prepared, verbose=False, show_progress=False,
    )

    assert set(out) == set(delta) and len(out) == 2 * 6
    for key, value in out.items():
        assert value.shape == target_sd[key].shape, key
        # a key theseus could not pair comes back as zeros with only a log line
        assert value.any(), f"{key} was transported as all-zero"

    # without the renaming nothing is paired: every layer is silently transported as zero
    unpaired = method.prepare(
        source_model=TextEncoderShim(source_base, PAD),
        target_model=TextEncoderShim(target, RB_PAD),
        source_dataloader=alias_inputs_loader(_loader(_DictDataset(16, seed=0))),
        target_dataloader=alias_inputs_loader(_loader(_RobertaPairDataset(16, seed=0))),
        target_base=target_sd, delta=delta, device="cpu", seq_align="interpolate", patch_qkv=False,
        verbose=False, show_progress=False,
    )
    assert all(t.kind == "weight" and t.t_in is None for t in unpaired["transforms_by_key"].values())


# ---------------------------------------------------------------------------
# global_input_pooling="segments": global_ridge / global_mlp read B's [p; h; g]
# ---------------------------------------------------------------------------


def _live_global_segments_check(prepared, target, batch) -> None:
    """Live corrected logits == baseline + correction_fn({global, global_segments}) @ W_B^T."""
    from merge_and_rebase.rebase.text.encoder_classifier import pool_features

    _, head = text_rebase_head(target)
    kw = {"input_ids": batch["input_ids"], "attention_mask": batch["attention_mask"]}
    with torch.no_grad():
        with _head_as_identity(target):
            pooled = target(**kw).logits
        hidden = target.base_model(**kw).last_hidden_state
        segments = pool_features(hidden, batch["attention_mask"], batch["input_ids"], target.config, "segments")
        baseline = target(**kw).logits
        with steer_text_correction_context(SimpleNamespace(model=target), prepared, alpha=1.0):
            corrected = target(**kw).logits
        restored = target(**kw).logits
    correction = prepared["correction_fn"]({"global": pooled, "global_segments": segments})
    assert correction.shape == pooled.shape, "the regressor reads 3D but corrects the D-dim feature"
    assert torch.allclose(corrected, baseline + correction @ head.weight.T, atol=1e-4)
    assert not torch.allclose(corrected, baseline)
    assert torch.allclose(restored, baseline), "the hooks must be removed on exit"


@pytest.mark.parametrize("strategy", ["global_ridge", "global_mlp"])
@pytest.mark.parametrize("regime", ["standard", "linear"])
def test_global_input_segments_on_a_t5_encoder_target(tmp_path, strategy, regime) -> None:
    extra = {"mlp_epochs": 3} if strategy == "global_mlp" else {}
    _steer_prepare_encoder(tmp_path, feature_regime=regime, stage_2_strategy=strategy, **extra)
    split_dir = tmp_path / "cache" / "src_enc_to_tgt_enc" / "rte" / regime
    before = {s: torch.load(split_dir / s / "features_B.pt") for s in ("train", "test")}

    prepared, target = _steer_prepare_encoder(
        tmp_path, feature_regime=regime, stage_2_strategy=strategy, global_input_pooling="segments", **extra
    )
    d_model = 48
    assert prepared["global_input_pooling"] == "segments"
    state = prepared["artifacts"]["stage2_state"]
    assert state["input_pooling"] == "segments"
    if strategy == "global_ridge":
        assert tuple(state["coefficient"].shape) == (3 * d_model, d_model)
    else:
        assert state["input_dim"] == 3 * d_model and state["output_dim"] == d_model
    for s in ("train", "test"):
        cached = torch.load(split_dir / s / "features_B_output_segpool.pt")
        assert cached.shape[-1] == 3 * d_model
        assert torch.equal(before[s], torch.load(split_dir / s / "features_B.pt")), "the split cache is reused untouched"
        assert torch.allclose(cached[:, 2 * d_model :], before[s], atol=1e-5)

    _live_global_segments_check(prepared, target, _collate([_PairDictDataset(4)[i] for i in range(4)]))


@pytest.mark.parametrize("strategy", ["global_ridge", "global_mlp"])
def test_global_input_segments_on_a_roberta_target(tmp_path, strategy) -> None:
    extra = {"mlp_epochs": 3} if strategy == "global_mlp" else {}
    prepared, target = _steer_prepare_roberta(
        tmp_path, feature_regime="standard", stage_2_strategy=strategy, global_input_pooling="segments", **extra
    )
    assert all(v == v for v in prepared["diagnostics"].values())
    _live_global_segments_check(prepared, target, _collate([_RobertaPairDataset(4)[i] for i in range(4)]))


def test_global_input_segments_default_is_unchanged(tmp_path) -> None:
    a, _ = _steer_prepare_encoder(tmp_path / "a", feature_regime="standard", stage_2_strategy="global_ridge")
    b, _ = _steer_prepare_encoder(
        tmp_path / "b", feature_regime="standard", stage_2_strategy="global_ridge", global_input_pooling="global"
    )
    assert torch.equal(a["artifacts"]["stage2_state"]["coefficient"], b["artifacts"]["stage2_state"]["coefficient"])
    assert a["diagnostics"] == b["diagnostics"]


def test_global_input_segments_rejections(tmp_path) -> None:
    with pytest.raises(ValueError, match="only applies to global_ridge and global_mlp"):
        _steer_prepare_encoder(tmp_path, global_input_pooling="segments")  # block_ridge
    with pytest.raises(ValueError, match="global_input_pooling must be one of"):
        _steer_prepare_encoder(tmp_path, stage_2_strategy="global_ridge", global_input_pooling="cls")
    with pytest.raises(ValueError, match="encoder-only target"):
        _steer_prepare(tmp_path, global_input_pooling="segments")  # T5ForSequenceClassification target


def test_steer_text_rejects_a_segments_head_target(tmp_path, monkeypatch) -> None:
    """Stage 1 and the correction live on the D-dim pooled feature; a 3D head is another feature space."""
    original = _tiny_t5_encoder

    def _segments_target(d_model: int = 32, num_layers: int = 2, seed: int = 0):
        model = original(d_model=d_model, num_layers=num_layers, seed=seed)
        model.config.feature_pooling = "segments"
        return model

    monkeypatch.setitem(globals(), "_tiny_t5_encoder", _segments_target)
    with pytest.raises(ValueError, match="head reads the global pooled feature"):
        _steer_prepare_encoder(tmp_path, feature_regime="standard", stage_2_strategy="global_ridge")


def test_reconcile_global_third_patches_a_few_rows_and_rejects_many() -> None:
    from merge_and_rebase.rebase.text.steer_text import _reconcile_global_third

    torch.manual_seed(0)
    n, d = 1000, 8
    f = torch.randn(n, d)
    seg = torch.cat([torch.randn(n, d), torch.randn(n, d), f.clone()], dim=1)
    assert _reconcile_global_third(seg, f, "train", verbose=False) is seg  # all rows agree: untouched

    drifted = seg.clone()
    drifted[[3, 7], 2 * d :] += 0.5  # 2/1000 rows: within the tolerated share
    out = _reconcile_global_third(drifted, f, "train", verbose=False)
    assert torch.equal(out[:, 2 * d :], f) and torch.equal(out[:, : 2 * d], drifted[:, : 2 * d])

    drifted[:20, 2 * d :] += 0.5  # 20/1000 rows: the caches do not describe the same rows
    with pytest.raises(ValueError, match="differs from the cached features_B on"):
        _reconcile_global_third(drifted, f, "train", verbose=False)


@pytest.mark.parametrize("pairing,seed", [("reversed", None), ("random", 3)])
def test_steer_text_block_ridge_block_pairing_repairs_targets(tmp_path, pairing, seed) -> None:
    from merge_and_rebase.rebase.methods.steer import _block_pairing_permutation, _fit_block_ridge

    common = dict(feature_regime="linear", stage_2_strategy="block_ridge", block_ridge_mode="smoothed_residual", rho=0.9)
    default, _ = _steer_prepare(tmp_path, **common)
    identity, _ = _steer_prepare(tmp_path, block_pairing="identity", **common)
    for x, y in zip(default["artifacts"]["stage2_state"]["coefficients"], identity["artifacts"]["stage2_state"]["coefficients"]):
        assert torch.equal(x, y)
    assert "block_pairing" not in default["diagnostics"]

    prepared, _ = _steer_prepare(tmp_path, block_pairing=pairing, block_pairing_seed=seed, **common)
    sel, _, per_block, blocks = _block_fit_inputs(tmp_path, prepared)
    perm = _block_pairing_permutation(per_block.shape[1], pairing, seed)
    assert prepared["diagnostics"]["block_pairing_perm"] == perm.tolist()
    expected = _fit_block_ridge(
        {b: v[sel] for b, v in blocks["train"].items()}, per_block[:, perm], selected=torch.arange(sel.numel()),
        regularization=1.0, mode="smoothed_residual", rho=0.9,
    )
    for got, want in zip(prepared["artifacts"]["stage2_state"]["coefficients"], expected, strict=True):
        assert torch.allclose(got, want)

    with pytest.raises(ValueError, match="block_pairing"):
        _steer_prepare(tmp_path, block_pairing="random", **common)
    with pytest.raises(ValueError, match="block_pairing"):
        _steer_prepare(tmp_path, block_pairing="reversed")


def test_steer_text_logit_distill_fits_the_logit_residual(tmp_path) -> None:
    """stage1_mode='logit_distill' (linear probe distillation, opt-in): L = ridge(H_B, E) with
    E = H_A^ft W_A^T - H_B W_B^T on the support set; the live correction adds exactly x_B L to B's logits."""
    for scaling in ("none", "trace"):
        prepared, target = _steer_prepare(
            tmp_path, stage1_mode="logit_distill", ridge_lambda=0.2, global_ridge_lambda_scaling=scaling
        )
        art = prepared["artifacts"]
        assert art["stage1_logit_map"] is None and prepared["diagnostics"]["stage1_mode"] == "logit_distill"
        cache = tmp_path / "cache" / "src_to_tgt" / "rte" / "standard" / "train"
        f_a, delta_a, f_b = (torch.load(cache / f"{n}.pt").double() for n in ("features_A", "delta_A", "features_B"))
        sel = art["selected"]
        residual = (f_a + delta_a)[sel] @ art["w_a"].T - f_b[sel] @ art["w_b"].T
        h_b = f_b[sel]
        lam = 0.2 * (float(h_b.square().sum()) / h_b.shape[0] if scaling == "trace" else 1.0)
        assert prepared["diagnostics"]["global_ridge_lambda_effective"] == pytest.approx(lam)
        want_l = h_b.T @ torch.linalg.solve(h_b @ h_b.T + lam * torch.eye(h_b.shape[0], dtype=h_b.dtype), residual)
        coef = art["stage2_state"]["coefficient"]
        assert torch.allclose(coef @ art["w_b"].T, want_l, atol=1e-6)

        dataset = _DictDataset(4)
        batch = _collate([dataset[i] for i in range(4)])
        kwargs = {"input_ids": batch["input_ids"], "attention_mask": batch["attention_mask"]}
        with torch.no_grad():
            with _head_as_identity(target):
                pooled = target(**kwargs).logits
            baseline = target(**kwargs).logits
            with steer_text_correction_context(SimpleNamespace(model=target), prepared, alpha=1.0):
                corrected = target(**kwargs).logits
        assert torch.allclose(corrected - baseline, (pooled.double() @ want_l).to(corrected.dtype), atol=1e-4)

    default, _ = _steer_prepare(tmp_path)
    assert "stage1_mode" not in default and default["artifacts"]["stage1_logit_map"] is not None
    with pytest.raises(ValueError, match="logit_distill"):
        _steer_prepare(tmp_path, stage1_mode="logit_distill", stage_2_strategy="global_mlp")
    with pytest.raises(ValueError, match="global_ridge_lambda_scaling"):
        _steer_prepare(tmp_path, global_ridge_lambda_scaling="trace")


def _lpd_joint_expected(cache_split, art, blocks_train, blocks_test, lam):
    """One ridge on B's blocks (each divided by the root of its support mean squared row norm, concatenated) against
    the support-set logit residual E = (f_A + delta_A) W_A^T - f_B W_B^T mapped through pinv(W_B)."""
    from merge_and_rebase.rebase.methods.steer import _ridge

    f_a, delta_a, f_b = (torch.load(cache_split / "train" / f"{n}.pt").double() for n in ("features_A", "delta_A", "features_B"))
    sel = art["selected"]
    residual = (f_a + delta_a)[sel] @ art["w_a"].T - f_b[sel] @ art["w_b"].T
    target = residual @ art["stage1_pinv_w_b"].T
    xs = {b: v[sel] for b, v in blocks_train.items()}
    scales = [float(xs[b].square().sum(1).mean().sqrt()) for b in range(len(xs))]
    z_s = torch.cat([xs[b] / scales[b] for b in range(len(xs))], dim=1)
    z_t = torch.cat([blocks_test[b] / scales[b] for b in range(len(xs))], dim=1)
    return z_t @ _ridge(z_s, target, lam)


def test_steer_text_logit_distill_joint_ridge_regresses_the_logit_residual_on_all_blocks(tmp_path) -> None:
    """stage1_mode='logit_distill' + joint_ridge: same target as the global-feature LPD (Stage 1 skipped), but the
    ridge input is the concatenation of all of B's blocks."""
    prepared, _ = _steer_prepare(
        tmp_path, feature_regime="linear", stage_2_strategy="joint_ridge", stage1_mode="logit_distill", ridge_lambda=0.3
    )
    art = prepared["artifacts"]
    assert art["stage1_logit_map"] is None and art["stage2_state"]["kind"] == "joint_ridge"
    assert prepared["diagnostics"]["stage1_mode"] == "logit_distill" and prepared["diagnostics"]["lpd_input"] == "concat_blocks"
    base = tmp_path / "cache" / "src_to_tgt" / "rte" / "linear"
    blocks = {s: {int(b): v.double() for b, v in torch.load(base / s / "features_B_blocks.pt").items()} for s in ("train", "test")}
    expected = _lpd_joint_expected(base, art, blocks["train"], blocks["test"], 0.3)
    got = prepared["correction_fn"]({"global": blocks["test"][max(blocks["test"])], "blocks": blocks["test"]})
    assert torch.allclose(got.double(), expected, atol=1e-5)

    # The global-feature LPD stays available; the joint variant rejects the global_ridge-only lambda scaling.
    plain, _ = _steer_prepare(tmp_path, feature_regime="linear", stage1_mode="logit_distill", ridge_lambda=0.3)
    assert plain["diagnostics"]["lpd_input"] == "final_feature"
    with pytest.raises(ValueError, match="global_ridge_lambda_scaling"):
        _steer_prepare(
            tmp_path, feature_regime="linear", stage_2_strategy="joint_ridge", stage1_mode="logit_distill",
            global_ridge_lambda_scaling="trace",
        )
    with pytest.raises(ValueError, match="logit_distill"):
        _steer_prepare(tmp_path, feature_regime="linear", stage_2_strategy="block_ridge", stage1_mode="logit_distill")


def test_steer_text_logit_distill_joint_ridge_with_attention_segments_live_matches_the_fit(tmp_path) -> None:
    """LPD + joint_ridge on B's segment-pooled attention blocks ([premise; hypothesis; global] per block): the fit
    reads the segment-pooled cache, and the live hook pools the same way. Without LPD, joint_ridge + segments is
    still rejected (test_target_block_pooling_rejects_joint_ridge)."""
    from merge_and_rebase.rebase.text.steer_text import _TextBlockCapture

    prepared, target = _steer_prepare_encoder(
        tmp_path, stage_2_strategy="joint_ridge", stage1_mode="logit_distill", ridge_lambda=0.3,
        block_source="attention", target_block_pooling="segments",
    )
    assert prepared["target_block_pooling"] == "segments" and prepared["block_source"] == "attention"
    art = prepared["artifacts"]
    base = tmp_path / "cache" / "src_enc_to_tgt_enc" / "rte" / "linear"
    blocks = {}
    for split in ("train", "test"):
        seg = {int(b): v.double() for b, v in torch.load(base / split / "features_B_blocks_src-attention_pool-mean_segpool.pt").items()}
        seg[len(seg)] = torch.load(base / split / "features_B.pt").double()  # last block: B's pooled output feature
        blocks[split] = seg
    expected = _lpd_joint_expected(base, art, blocks["train"], blocks["test"], 0.3)
    got = prepared["correction_fn"]({"global": blocks["test"][max(blocks["test"])], "blocks": blocks["test"]})
    assert torch.allclose(got.double(), expected, atol=1e-5)

    _, head = text_rebase_head(target)
    batch = _collate([_PairDictDataset(4)[i] for i in range(4)])
    kwargs = {"input_ids": batch["input_ids"], "attention_mask": batch["attention_mask"]}
    with torch.no_grad():
        with _head_as_identity(target), _TextBlockCapture(target, source="attention", segment_pooling=True) as capture:
            capture.attention_mask = batch["attention_mask"]
            capture.input_ids = batch["input_ids"]
            pooled = target(**kwargs).logits
        live_blocks = dict(capture.activations)
        live_blocks[len(capture.modules)] = pooled
        baseline = target(**kwargs).logits
        with steer_text_correction_context(SimpleNamespace(model=target), prepared, alpha=1.0):
            corrected = target(**kwargs).logits
    want = baseline + prepared["correction_fn"]({"global": pooled, "blocks": live_blocks}) @ head.weight.T
    assert torch.allclose(corrected, want, atol=1e-4)
