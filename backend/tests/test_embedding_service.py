"""Unit tests for the AFT-011 production embedding service.

The shared fake tokenizer and encoder (``embedding_fakes``) stand in for real
models: nothing is downloaded and no model library is imported. The fake
models are described with the real pinned models' values (module stack,
pooling, tokenizer hash), so the golden fingerprints below are the real ones;
``test_embedding_service_integration.py`` checks that against the cached
models.
"""

import dataclasses
import json
import logging
import os
import re
import sys
import types

import numpy as np
import pytest
from embedding_fakes import (
    DIM,
    FakeBertTokenizer,
    FakeEncoder,
    FakeTokenizer,
    _bag_of_words,
)
from test_contextual import contextual
from test_segmentation import one_chapter

from backend.embedding_experiments.inputs import prepare_inputs
from backend.embeddings import (
    DOCUMENT_INPUT,
    MODELS,
    EmbeddingConfigError,
    EmbeddingInputError,
    EmbeddingService,
    EmbeddingSpace,
    EmbeddingValidationError,
    InputTooLongError,
    ModelLoadError,
    document_input,
)
from backend.embeddings import models as models_module
from backend.embeddings import service as service_module
from backend.embeddings.models import (
    LoadedModel,
    describe_model,
    tokenizer_definition_sha256,
)
from backend.ingestion.contextual import build_embedding_text
from backend.ingestion.schema import text_sha256

BGE = MODELS["bge-small"]
INSTRUCTION = BGE.query_prompt
_MODULES = (
    "sentence_transformers.base.modules.transformer.Transformer",
    "sentence_transformers.sentence_transformer.modules.pooling.Pooling",
    "sentence_transformers.base.modules.normalize.Normalize",
)
# How the fake encoder imitates each pinned model (pooling, lower-casing).
FAKE_CONFIG = {
    "bge-small": {"pooling_mode": "cls", "do_lower_case": True},
    "minilm": {"pooling_mode": "mean", "do_lower_case": False},
}
# Fingerprints of the fake-model spaces (schema aft-011-embedding-space/2) at
# each model's default sequence limit (BGE 512, MiniLM 256). They differ from
# the real ones only through the tokenizer hash (the fake tokenizer has its
# own definition); the real fingerprints are checked in
# test_embedding_service_integration.py.
FAKE_GOLDEN = {
    "bge-small": "b3a4c7b61f87ff81ee8ba23df4e2793ce9f20637304bde828b152f3f7a68b7a0",
    "minilm": "5dd9be80179a6b5b16b91a2e7e5fb02ce0193f2b63e0cc7a8237d51f9412b3a5",
}
# MiniLM at an explicit 512 tokens (the AFT-010 r04 setting).
FAKE_MINILM_512 = "3ba14a04ec4c76314329c0c04b836f4465344aaf3d72ca8ac79c980c06a3139c"
# fingerprint.model of AFT-010 run r07 (data/processed/experiments/aft-010.report.json).
R07_MODEL_SIGNATURE = {
    "model_id": "BAAI/bge-small-en-v1.5",
    "revision": "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
    "seq_len": 512,
    "tokenizer": "BertTokenizer",
    "do_lower_case": True,
    "query_prompt": "Represent this sentence for searching relevant passages: ",
    "document_prompt": "",
    "normalize_embeddings": True,
    "dimensions": 384,
    "dtype": "float32",
}
SECRET = "zebracorn"  # a word that must never reach logs or error messages
MARKDOWN = (
    "## Drills\n\n"
    "# 1. TURN AND LUNGE\n\n"
    "The turn and lunge starts in the straddle stance. On count 1 turn left.\n\n"
    "# 2. HIGH JUMPER\n\n"
    "The high jumper starts in the forward leaning stance. Swing and jump."
)


# --- helpers ------------------------------------------------------------------


class RecordingEncoder(FakeEncoder):
    """Records every encode call: method, inputs and keyword arguments."""

    def __init__(self, **config) -> None:
        super().__init__(**config)
        self.calls: list[tuple[str, object, dict]] = []

    def encode_document(self, texts, **kwargs):
        self.calls.append(("document", list(texts), kwargs))
        return super().encode_document(texts, **kwargs)

    def encode_query(self, query, **kwargs):
        self.calls.append(("query", query, kwargs))
        return super().encode_query(query, **kwargs)


def loaded(key: str = "bge-small", model=None, **changes) -> LoadedModel:
    """A ``LoadedModel`` described from its live (fake) model, as load_model does."""
    spec = MODELS[key]
    model = model or RecordingEncoder(**FAKE_CONFIG[key])
    live = describe_model(model)
    base = LoadedModel(
        spec=spec,
        model=model,
        tokenizer_name=live.tokenizer_name,
        vocab_size=live.vocab_size,
        do_lower_case=live.do_lower_case,
        max_position_embeddings=live.max_position_embeddings,
        dimensions=live.dimensions,
        load_seconds=0.01,
        modules=live.modules,
        pooling=dict(live.pooling),
        tokenizer_sha256=live.tokenizer_sha256,
        truncation_side=live.truncation_side,
        padding_side=live.padding_side,
    )
    return dataclasses.replace(base, **changes)


def make(key: str = "bge-small", model=None, **kwargs) -> EmbeddingService:
    return EmbeddingService(loaded(key, model), **kwargs)


def words(n: int) -> str:
    return " ".join(["drill"] * n)


@pytest.fixture(scope="module")
def chunks():
    return contextual(one_chapter(MARKDOWN))[1].chunks


def contents_chunk(chunk):
    """A schema-valid contents-class chunk with dot leaders (hashes updated)."""
    text = "Turn and lunge ........ 1-1"
    embedding_text = "Contents\n\n" + text
    return dataclasses.replace(
        chunk,
        text=text,
        text_sha256=text_sha256(text),
        content_class="contents",
        chapter=None,  # front-matter contents belong to no chapter
        embedding_text=embedding_text,
        embedding_text_sha256=text_sha256(embedding_text),
        context_chars=len(embedding_text) - len(text),
    )


@pytest.fixture(autouse=True)
def isolated_offline_state(monkeypatch):
    """Offline mode is process-wide; these tests must not depend on whether an
    earlier test (or the shell) enabled it. Tests of it patch these again."""
    monkeypatch.setattr(service_module, "apply_offline_mode", lambda: None)
    monkeypatch.setattr(service_module, "offline_mode_active", lambda: False)


# --- model lifecycle and offline loading --------------------------------------


def test_model_is_loaded_once_and_reused():
    encoder = RecordingEncoder()
    calls = []

    def loader(spec, *, offline):
        calls.append((spec.key, offline))
        return loaded(spec.key, encoder)

    service = EmbeddingService.load(offline=False, loader=loader)
    service.embed_document("The rower exercise.")
    service.embed_documents(["Push-ups.", "The recovery drill."])
    service.embed_query("What improves flexibility?")
    assert calls == [("bge-small", False)]
    assert [c[0] for c in encoder.calls] == ["document", "document", "query"]
    assert not hasattr(service, "model")  # the model object is not exposed


def test_offline_load_applies_offline_mode_before_loading(monkeypatch):
    order = []
    monkeypatch.setattr(
        service_module, "apply_offline_mode", lambda: order.append("offline")
    )

    def loader(spec, *, offline):
        order.append(("load", offline))
        return loaded(spec.key)

    EmbeddingService.load(loader=loader)  # offline is the default
    assert order == ["offline", ("load", True)]


def test_offline_mode_after_an_online_hub_import_is_a_config_error(monkeypatch):
    def online():
        raise RuntimeError("offline mode requested after huggingface_hub was imported")

    monkeypatch.setattr(service_module, "apply_offline_mode", online)
    with pytest.raises(EmbeddingConfigError, match="HF_HUB_OFFLINE=1"):
        EmbeddingService.load(loader=lambda spec, *, offline: loaded(spec.key))


def _fake_hub(monkeypatch, *, offline: bool) -> None:
    hub = types.SimpleNamespace(constants=types.SimpleNamespace(HF_HUB_OFFLINE=offline))
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setattr(
        service_module, "apply_offline_mode", models_module.apply_offline_mode
    )


@pytest.mark.parametrize("previous", [None, "0", ""])
def test_rejected_offline_mode_leaves_the_environment_unchanged(monkeypatch, previous):
    names = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
    for name in names:
        if previous is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, previous)
    before = {name: os.environ.get(name) for name in names}
    _fake_hub(monkeypatch, offline=False)  # the Hub was imported online
    calls = []
    with pytest.raises(EmbeddingConfigError, match="HF_HUB_OFFLINE=1"):
        EmbeddingService.load(loader=lambda spec, *, offline: calls.append(spec))
    assert {name: os.environ.get(name) for name in names} == before
    assert calls == []  # nothing was loaded


def test_accepted_offline_mode_sets_both_variables(monkeypatch):
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.delenv(name, raising=False)
    _fake_hub(monkeypatch, offline=True)
    service = EmbeddingService.load(loader=lambda spec, *, offline: loaded(spec.key))
    assert os.environ["HF_HUB_OFFLINE"] == os.environ["TRANSFORMERS_OFFLINE"] == "1"
    assert service.model_key == "bge-small"


# --- sequence limit -----------------------------------------------------------


def test_sequence_limit_defaults_to_each_models_own_configured_limit(caplog):
    caplog.set_level(logging.WARNING)

    def load(key, **kwargs):
        return EmbeddingService.load(
            key,
            offline=False,
            loader=lambda spec, *, offline: loaded(spec.key),
            **kwargs,
        )

    assert load("bge-small").seq_len == 512
    assert make("bge-small").seq_len == 512
    minilm = load("minilm")
    assert minilm.seq_len == make("minilm").seq_len == 256
    assert minilm.space.seq_len == 256
    assert "exceeds the model's configured default" not in caplog.text
    explicit = load("minilm", seq_len=512)  # AFT-010 r04: allowed, with a warning
    assert explicit.seq_len == 512 and explicit.fingerprint == FAKE_MINILM_512
    assert "exceeds the model's configured default of 256" in caplog.text
    with pytest.raises(EmbeddingConfigError, match="seq_len"):
        load("minilm", seq_len=513)  # beyond the model's positions


def test_online_load_after_offline_mode_is_a_clear_config_error(monkeypatch):
    monkeypatch.setattr(service_module, "offline_mode_active", lambda: True)
    calls = []
    with pytest.raises(EmbeddingConfigError, match="separate process"):
        EmbeddingService.load(
            offline=False, loader=lambda spec, *, offline: calls.append(spec)
        )
    assert calls == []


def test_load_failure_is_actionable_and_hides_library_details():
    def loader(spec, *, offline):
        raise OSError(f"/home/user/.cache/token={SECRET} not found")

    with pytest.raises(ModelLoadError) as info:
        EmbeddingService.load(loader=loader)
    message = str(info.value)
    assert "BAAI/bge-small-en-v1.5@5c38ec7c405e" in message
    assert "offline" in message and "README" in message and "OSError" in message
    assert SECRET not in message and ".cache" not in message
    assert info.value.__cause__ is None and info.value.__suppress_context__


def test_architecture_mismatch_from_the_loader_stays_a_config_error():
    def loader(spec, *, offline):
        raise EmbeddingConfigError("loaded model has 768 dimensions")

    with pytest.raises(EmbeddingConfigError, match="768"):
        EmbeddingService.load(loader=loader)


# --- native batching, ordering and prompts ------------------------------------


def test_documents_are_encoded_in_one_native_batch_call_without_instruction():
    encoder = RecordingEncoder()
    texts = [f"Exercise number {i} of the drill." for i in range(20)]
    vectors = make(model=encoder).embed_documents(texts)
    assert vectors.shape == (20, DIM) and vectors.dtype == np.float32
    assert len(encoder.calls) == 1
    kind, inputs, kwargs = encoder.calls[0]
    assert (kind, inputs) == ("document", texts)  # no text-side prefix
    assert kwargs["prompt"] == "" and kwargs["batch_size"] == 16
    assert kwargs["normalize_embeddings"] is True
    assert kwargs["convert_to_numpy"] is True


def test_batch_rows_keep_input_order():
    service = make()
    texts = ["The rower.", "Push-ups.", "The recovery drill improves flexibility."]
    batch = service.embed_documents(texts)
    singles = np.stack([service.embed_document(t) for t in texts])
    np.testing.assert_array_equal(batch, singles)
    np.testing.assert_array_equal(service.embed_documents(texts[::-1]), batch[::-1])


@pytest.mark.parametrize("key", ["bge-small", "minilm"])
def test_query_instruction_is_applied_exactly_once(key):
    encoder = RecordingEncoder()
    service = make(key, encoder)
    query = "What exercise improves flexibility?"
    vector = service.embed_query(query)
    [(kind, text, kwargs)] = encoder.calls
    prompt = MODELS[key].query_prompt
    assert (kind, text, kwargs["prompt"]) == ("query", query, prompt)
    np.testing.assert_array_equal(vector, _bag_of_words(prompt + query))
    assert vector.shape == (DIM,)


@pytest.mark.parametrize(
    "query",
    [
        INSTRUCTION + "What is the rower?",
        "  represent this sentence for searching relevant passages: rower",
    ],
)
def test_query_that_already_contains_the_instruction_is_rejected(query):
    encoder = RecordingEncoder()
    with pytest.raises(EmbeddingInputError, match="already starts"):
        make(model=encoder).embed_query(query)
    assert encoder.calls == []


# --- input validation ---------------------------------------------------------


@pytest.mark.parametrize(
    ("kind", "fits"),
    [("document", 14), ("query", 7)],  # 16 tokens: 2 special (+ 7 instruction words)
)
def test_token_budget_boundary_counts_special_tokens_and_instruction(kind, fits):
    service = make(seq_len=16)
    embed = service.embed_documents if kind == "document" else service.embed_query
    arg = (lambda t: [t]) if kind == "document" else (lambda t: t)
    assert service.count_tokens(words(fits), kind=kind) == 16
    embed(arg(words(fits)))  # exactly at the limit: accepted
    with pytest.raises(InputTooLongError) as info:
        embed(arg(words(fits + 1)))
    assert (info.value.size, info.value.limit, info.value.unit) == (17, 16, "tokens")


def test_oversized_input_in_a_batch_is_named_by_index_and_nothing_is_encoded():
    encoder = RecordingEncoder()
    service = make(model=encoder, seq_len=16)
    with pytest.raises(InputTooLongError) as info:
        service.embed_documents(["fine", f"{SECRET} " * 20, "fine"])
    assert info.value.index == 1
    assert SECRET not in str(info.value)
    assert encoder.calls == []


class SpyTokenizer(FakeTokenizer):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def __call__(self, texts, **kwargs):
        self.calls += 1
        return super().__call__(texts, **kwargs)


def test_character_guard_rejects_huge_input_before_tokenizing():
    encoder = RecordingEncoder()
    encoder.tokenizer = SpyTokenizer()
    service = make(model=encoder)
    encoder.tokenizer.calls = 0  # ignore the construction probes
    with pytest.raises(InputTooLongError) as info:
        service.embed_documents(["x" * (service_module.MAX_INPUT_CHARS + 1)])
    assert info.value.unit == "characters"
    assert encoder.tokenizer.calls == 0 and encoder.calls == []


def test_count_tokens_applies_the_character_guard_before_tokenizing():
    encoder = RecordingEncoder()
    encoder.tokenizer = SpyTokenizer()
    service = make(model=encoder)
    limit = service_module.MAX_INPUT_CHARS
    at_limit = (words(limit // 6) + " " + SECRET)[:limit].ljust(limit, "x")
    assert len(at_limit) == limit
    encoder.tokenizer.calls = 0
    # Within the character guard, counting works even past the token budget.
    assert service.count_tokens(at_limit) > service.seq_len
    assert encoder.tokenizer.calls == 1
    for kind in ("document", "query"):
        with pytest.raises(InputTooLongError) as info:
            service.count_tokens(at_limit + "x", kind=kind)
        assert (info.value.size, info.value.limit) == (limit + 1, limit)
        assert info.value.unit == "characters"
        assert SECRET not in str(info.value)
    assert encoder.tokenizer.calls == 1  # the oversized inputs were never tokenized
    assert service.count_tokens("") == 2  # empty text is countable: [CLS] [SEP]


@pytest.mark.parametrize("bad", [None, 3, b"bytes", ["text"]])
def test_count_tokens_rejects_non_strings(bad):
    with pytest.raises(TypeError, match="must be str"):
        make().count_tokens(bad)


@pytest.mark.parametrize("text", ["", " ", "\n\t "])
@pytest.mark.parametrize("kind", ["document", "query"])
def test_empty_and_whitespace_inputs_are_rejected(text, kind):
    service = make()
    with pytest.raises(EmbeddingInputError, match="input 0 is empty"):
        if kind == "document":
            service.embed_document(text)
        else:
            service.embed_query(text)


@pytest.mark.parametrize(
    "call",
    [
        lambda s: s.embed_documents("a single string"),
        lambda s: s.embed_documents(b"bytes"),
        lambda s: s.embed_documents(None),
        lambda s: s.embed_documents(["ok", 3]),
        lambda s: s.embed_document(None),
        lambda s: s.embed_query(b"bytes"),
        lambda s: s.embed_chunks(["raw text is not a chunk"]),
        lambda s: s.count_tokens(42),
    ],
)
def test_invalid_input_types_are_rejected(call):
    encoder = RecordingEncoder()
    with pytest.raises(TypeError):
        call(make(model=encoder))
    assert encoder.calls == []


def test_empty_batch_returns_an_empty_matrix_without_calling_the_model():
    encoder = RecordingEncoder()
    vectors = make(model=encoder).embed_documents([])
    assert vectors.shape == (0, DIM) and vectors.dtype == np.float32
    assert encoder.calls == []


@pytest.mark.parametrize(
    "settings",
    [
        {"seq_len": 0},
        {"seq_len": 513},
        {"seq_len": True},
        {"seq_len": "512"},
        {"batch_size": 0},
        {"batch_size": 257},
        {"batch_size": 1.5},
        {"batch_size": False},
    ],
)
def test_invalid_settings_are_rejected_before_loading(settings):
    calls = []

    def loader(spec, *, offline):
        calls.append(spec)
        return loaded(spec.key)

    with pytest.raises(EmbeddingConfigError):
        EmbeddingService.load(offline=False, loader=loader, **settings)
    with pytest.raises(EmbeddingConfigError):
        make(**settings)
    assert calls == []


def test_unknown_model_is_rejected():
    with pytest.raises(EmbeddingConfigError, match="unknown model"):
        EmbeddingService.load("all-mpnet", loader=lambda spec, *, offline: None)


# --- output validation --------------------------------------------------------


def _bad(vectors):
    class Bad(FakeEncoder):
        def encode_document(self, texts, **kwargs):
            return vectors(len(texts))

        def encode_query(self, query, **kwargs):
            result = vectors(1)
            return result[0] if len(result) == 1 else result  # 2-D: not a query

    return Bad()


def _unit(n):
    return np.tile(_bag_of_words("drill"), (n, 1))


@pytest.mark.parametrize(
    "vectors",
    [
        lambda n: _unit(n + 1),  # wrong row count
        lambda n: _unit(n)[:, :100],  # wrong dimension
        lambda n: _unit(n).astype(np.float64),
        lambda n: np.full((n, DIM), np.nan, dtype=np.float32),
        lambda n: np.full((n, DIM), np.inf, dtype=np.float32),
        lambda n: np.zeros((n, DIM), dtype=np.float32),
        lambda n: np.ones((n, DIM), dtype=np.float32),  # not normalized
    ],
)
def test_invalid_model_output_is_rejected(vectors):
    service = make(model=_bad(vectors))
    with pytest.raises(EmbeddingValidationError):
        service.embed_documents(["one", "two"])
    with pytest.raises(EmbeddingValidationError):
        service.embed_query("one")


# --- configuration integrity --------------------------------------------------


@pytest.mark.parametrize(
    ("change", "field"),
    [
        (lambda e: setattr(e, "max_seq_length", 256), "max_seq_length"),
        (lambda e: setattr(e.tokenizer, "truncation_side", "left"), "truncation_side"),
        (lambda e: setattr(e.tokenizer, "padding_side", "left"), "padding_side"),
        (lambda e: setattr(e.modules[0], "do_lower_case", False), "do_lower_case"),
        (lambda e: e.modules[1].config.update(pooling_mode="mean"), "pooling"),
        (lambda e: e.modules.pop(), "modules"),
    ],
)
def test_model_changed_after_construction_is_refused(change, field):
    encoder = RecordingEncoder()
    service = make(model=encoder)
    assert encoder.max_seq_length == 512  # set once by the service
    change(encoder)  # someone else changes the shared model
    with pytest.raises(EmbeddingConfigError, match=field):
        service.embed_documents(["The rower."])
    with pytest.raises(EmbeddingConfigError, match=field):
        service.embed_query("What is the rower?")
    assert encoder.calls == []


def test_replaced_tokenizer_with_the_same_properties_is_refused():
    encoder = RecordingEncoder()
    service = make(model=encoder)
    before = describe_model(encoder)
    encoder.tokenizer = FakeBertTokenizer()  # a different object, same definition
    assert describe_model(encoder) == before  # every described property matches
    for use in (
        lambda: service.count_tokens("The rower."),
        lambda: service.embed_documents(["The rower."]),
        lambda: service.embed_query("What is the rower?"),
    ):
        with pytest.raises(EmbeddingConfigError, match="tokenizer"):
            use()
    assert encoder.calls == []


class _CountsPromptTwice(FakeEncoder):
    def preprocess(self, texts, prompt=None, **kwargs):
        return super().preprocess(texts, prompt=(prompt or "") * 2, **kwargs)


class _TruncatesEarly(FakeEncoder):
    def preprocess(self, texts, prompt=None, **kwargs):
        features = super().preprocess(texts, prompt=prompt, **kwargs)
        return {"input_ids": features["input_ids"][:, : self.max_seq_length - 1]}


@pytest.mark.parametrize(
    ("encoder", "message"),
    [
        (_CountsPromptTwice, "tokenize differently"),
        (_TruncatesEarly, "truncates below"),
    ],
)
def test_token_budget_must_agree_with_the_encoder(encoder, message):
    model = encoder()
    with pytest.raises(EmbeddingConfigError, match=message):
        make(model=model)
    assert model.max_seq_length == 256  # a failed construction changes nothing


@pytest.mark.parametrize(
    "changes",
    [
        {"modules": ()},
        {"pooling": {}},
        {"tokenizer_sha256": "f" * 64},  # stale: copied from another model
        {"do_lower_case": False},
        {"dimensions": 768},
    ],
)
def test_recorded_description_must_match_the_live_model(changes):
    model = RecordingEncoder()
    with pytest.raises(EmbeddingConfigError, match="does not match") as info:
        EmbeddingService(loaded(model=model, **changes))
    assert next(iter(changes)) in str(info.value)
    assert model.max_seq_length == 256


def test_model_without_pooling_cannot_be_identified():
    encoder = RecordingEncoder()
    encoder.modules = [encoder.modules[0], encoder.modules[2]]
    with pytest.raises(EmbeddingConfigError, match="pooling"):
        make(model=encoder)


def test_non_cosine_similarity_is_refused():
    encoder = RecordingEncoder()
    encoder.similarity_fn_name = "dot"
    with pytest.raises(EmbeddingConfigError, match="not cosine"):
        make(model=encoder)


# --- embedding space and fingerprint ------------------------------------------


@pytest.mark.parametrize("key", ["bge-small", "minilm"])
def test_fingerprint_is_stable_and_matches_the_recorded_space(key):
    first, second = make(key), make(key)
    assert first.fingerprint == second.fingerprint == FAKE_GOLDEN[key]
    assert first.space.to_dict()["document_input"] == DOCUMENT_INPUT
    assert first.space.to_dict()["schema"] == "aft-011-embedding-space/2"


@pytest.mark.parametrize(
    "change",
    [
        {"model_id": "BAAI/bge-base-en-v1.5"},
        {"revision": "0" * 40},
        {"modules": _MODULES[:2]},
        {
            "pooling": (
                ("embedding_dimension", 384),
                ("include_prompt", True),
                ("pooling_mode", "mean"),
            )
        },
        {"dimensions": 768},
        {"dtype": "float16"},
        {"normalize_embeddings": False},
        {"similarity": "dot"},
        {"seq_len": 256},
        {"truncation": "allowed"},
        {"tokenizer": "BertTokenizerFast"},
        {"tokenizer_sha256": "f" * 64},
        {"vocab_size": 30000},
        {"do_lower_case": False},
        {"truncation_side": "left"},
        {"padding_side": "left"},
        {"query_prompt": ""},
        {"document_prompt": "passage: "},
        {"document_input": "raw-text"},
        {"normalization_version": "2"},
        {"schema": "aft-011-embedding-space/1"},  # the previous schema
    ],
)
def test_every_space_setting_changes_the_fingerprint(change):
    space = make().space
    assert dataclasses.replace(space, **change).fingerprint != space.fingerprint


def test_same_dimension_does_not_mean_compatible_and_aft010_signature_matches():
    bge, minilm = make("bge-small"), make("minilm")
    assert bge.dimensions == minilm.dimensions == 384
    assert bge.fingerprint != minilm.fingerprint
    assert dataclasses.asdict(bge.space.model_signature()) == R07_MODEL_SIGNATURE
    assert isinstance(bge.space, EmbeddingSpace)


# --- document input contract --------------------------------------------------


def test_embed_chunks_uses_the_aft010_normalized_contract(chunks):
    encoder = RecordingEncoder()
    vectors = make(model=encoder).embed_chunks(chunks)
    [(_, inputs, _)] = encoder.calls
    assert inputs == prepare_inputs(chunks, "normalized")
    assert vectors.shape == (len(chunks), DIM)


def test_contents_chunks_are_normalized_and_records_are_unchanged(chunks):
    chunk = contents_chunk(chunks[0])
    before = dataclasses.astuple(chunk)
    encoder = RecordingEncoder()
    make(model=encoder).embed_chunks([chunk])
    assert encoder.calls[0][1] == ["Contents\n\nTurn and lunge   1-1"]
    assert document_input(chunk) == "Contents\n\nTurn and lunge   1-1"
    assert dataclasses.astuple(chunk) == before


def _with_context(chunk, context: str):
    """The chunk with another context prefix, hashes and length consistent."""
    text = context + chunk.text
    return dataclasses.replace(
        chunk,
        embedding_text=text,
        embedding_text_sha256=text_sha256(text),
        context_chars=len(context),
    )


@pytest.mark.parametrize(
    "tamper",
    [
        lambda c: dataclasses.replace(c, embedding_text=c.embedding_text + " extra"),
        lambda c: dataclasses.replace(c, text=c.text.upper()),
        lambda c: dataclasses.replace(
            c,
            embedding_text="context only",
            embedding_text_sha256=text_sha256("context only"),
        ),
        lambda c: _with_context(c, "A\nB\nC\nD\n\n"),  # four context lines
        lambda c: _with_context(c, "Context without blank line\n"),
        lambda c: _with_context(c, "Doc\n\n"),  # chapter line missing
        lambda c: dataclasses.replace(c, context_chars=c.context_chars + 1),
    ],
)
def test_chunks_whose_input_contract_cannot_be_verified_are_rejected(chunks, tamper):
    encoder = RecordingEncoder()
    with pytest.raises(EmbeddingInputError, match=re.escape(chunks[0].chunk_id)):
        make(model=encoder).embed_chunks([tamper(chunks[0])])
    assert encoder.calls == []


@pytest.mark.parametrize(
    "line",
    ["Chapter 10", "Chapter 11: Rowing", "Chapter 12: Drills", "Chapter 1: Drills"],
)
def test_chapter_line_must_match_the_chunks_chapter_exactly(chunks, line):
    chunk = chunks[0]
    assert (chunk.chapter.number, chunk.chapter.title) == (1, None)
    document_line = chunk.embedding_text.split("\n", 1)[0]
    assert document_input(_with_context(chunk, f"{document_line}\nChapter 1\n\n"))
    wrong = _with_context(chunk, f"{document_line}\n{line}\n\n")  # hashes recomputed
    with pytest.raises(EmbeddingInputError, match="template v1"):
        document_input(wrong)


# --- no text in logs or errors ------------------------------------------------


def test_logs_and_errors_never_contain_input_text(caplog):
    caplog.set_level(logging.DEBUG)
    service = EmbeddingService.load(
        offline=False, loader=lambda spec, *, offline: loaded(spec.key), seq_len=16
    )
    service.embed_documents([f"The {SECRET} drill."])
    service.embed_query(f"What is the {SECRET}?")
    errors = []
    for bad in ([f"{SECRET} " * 30], [" "]):
        with pytest.raises(EmbeddingInputError) as info:
            service.embed_documents(bad)
        errors.append(str(info.value))
    assert caplog.records  # something was logged
    assert SECRET not in caplog.text
    assert not any(SECRET in e for e in errors)


# --- AFT-011 C15-C21 ------------------------------------------------------------


def test_tokenizer_hash_ignores_runtime_state_and_tracks_the_definition():
    definition = FakeTokenizer.definition
    base = tokenizer_definition_sha256(json.dumps(definition))
    runtime = {"truncation": {"max_length": 16}, "padding": {"strategy": "Fixed"}}
    reordered = json.dumps(dict(reversed(list(definition.items()))), indent=2)
    assert tokenizer_definition_sha256(json.dumps({**definition, **runtime})) == base
    assert tokenizer_definition_sha256(reordered) == base  # key order, whitespace
    for change in (
        {"normalizer": {"type": "BertNormalizer", "lowercase": False}},
        {"model": {"type": "WordLevel", "vocab": "fake-30523"}},
        {"post_processor": {"type": "TemplateProcessing", "single": "$A [SEP]"}},
        {"added_tokens": [{"content": "[NEW]", "special": True}]},
    ):
        assert tokenizer_definition_sha256(json.dumps({**definition, **change})) != base
    with pytest.raises(EmbeddingConfigError, match="not a JSON object"):
        tokenizer_definition_sha256("fake whitespace tokenizer v1")


def test_fingerprint_is_stable_after_the_tokenizer_has_been_used():
    model = loaded()  # described fresh, as load_model does
    encoder = model.model
    fresh = describe_model(encoder)
    encoder.encode_document(["warm-up"], prompt="")  # e.g. the AFT-010 runner
    encoder.encode_query("warm-up", prompt="")
    encoder.tokenizer.use(16)  # any other padding/truncation state
    runtime = dict(encoder.tokenizer.runtime)
    assert describe_model(encoder) == fresh
    assert encoder.tokenizer.runtime == runtime  # hashing changed nothing
    service = EmbeddingService(model)  # a used LoadedModel is still accepted
    service.embed_documents(["The rower."])
    assert service.fingerprint == make().fingerprint == FAKE_GOLDEN["bge-small"]
    assert EmbeddingService(model).fingerprint == service.fingerprint


@pytest.mark.parametrize(
    ("publication", "title"),
    [
        ("ATP 9-99", "Holistic Health\nand Fitness"),  # multi-line title
        (None, "  "),  # whitespace-only document line
        ("ATP 9-99", " Fitness  Drills "),
    ],
)
@pytest.mark.parametrize("chapter_title", [None, "Conditioning\nDrills"])
def test_template_v1_output_with_unusual_metadata_is_accepted(
    chunks, publication, title, chapter_title
):
    chunk = chunks[0]
    chapter = dataclasses.replace(chunk.chapter, title=chapter_title)
    for chunk_chapter in (chapter, None):
        embedding_text = build_embedding_text(
            publication_number=publication,
            title=title,
            chapter=chunk_chapter,
            heading_path=chunk.heading_path,
            text=chunk.text,
        )
        built = dataclasses.replace(
            chunk,
            chapter=chunk_chapter,
            embedding_text=embedding_text,
            embedding_text_sha256=text_sha256(embedding_text),
            context_chars=len(embedding_text) - len(chunk.text),
        )
        assert document_input(built) == embedding_text  # not contents: unchanged
        if chunk_chapter is not None:  # the chapter number is still enforced
            wrong = dataclasses.replace(chunk_chapter, number=10)
            other = build_embedding_text(
                publication_number=publication,
                title=title,
                chapter=wrong,
                heading_path=chunk.heading_path,
                text=chunk.text,
            )
            with pytest.raises(EmbeddingInputError, match="template v1"):
                document_input(_with_context(built, other[: -len(chunk.text)]))


def test_whitespace_only_chunk_without_context_is_rejected_by_id(chunks):
    blank = "  \n "
    chunk = dataclasses.replace(
        chunks[0],
        text=blank,
        text_sha256=text_sha256(blank),
        chapter=None,
        whitespace_only=True,
        embedding_text=blank,
        embedding_text_sha256=text_sha256(blank),
        context_chars=0,
    )
    encoder = RecordingEncoder()
    with pytest.raises(EmbeddingInputError) as info:
        make(model=encoder).embed_chunks([chunks[1], chunk, chunks[1]])
    message = str(info.value)
    assert "chunk 1" in message and chunk.chunk_id in message
    assert "before embed_chunks" in message
    assert encoder.calls == []  # nothing skipped, nothing encoded


@pytest.mark.parametrize("side", ["truncation_side", "padding_side"])
@pytest.mark.parametrize("value", ["", None, "center"])
def test_missing_or_invalid_tokenizer_sides_are_rejected(side, value):
    encoder = RecordingEncoder()
    setattr(encoder.tokenizer, side, value)
    with pytest.raises(EmbeddingConfigError, match=side):
        EmbeddingService(loaded(model=encoder))


def test_too_small_sequence_limit_explains_the_minimum_input():
    with pytest.raises(EmbeddingConfigError) as info:
        make("minilm", seq_len=2)
    message = str(info.value)
    assert "special tokens, no prompt, and one word of content" in message
    assert "needs 3 tokens" in message and "prompt alone" not in message
    with pytest.raises(EmbeddingConfigError, match="smallest query input"):
        make("bge-small", seq_len=8)  # the instruction does not fit
    assert make("minilm", seq_len=3).embed_document("word").shape == (DIM,)
