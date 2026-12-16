"""Fake tokenizer and encoder shared by the embedding tests (AFT-010, AFT-011).

No model library is imported. The tokenizer splits on whitespace and adds
[CLS] and [SEP]; the encoder returns deterministic unit-length bag-of-words
vectors, and reproduces the sentence-transformers calls the code relies on:
``encode_document``/``encode_query`` with an explicit prompt (plain
concatenation), ``preprocess`` (the encoder's own, truncating tokenization),
``get_embedding_dimension``, ``max_seq_length``, and the module stack
(transformer, pooling, normalize, with the real modules' qualified names) that
``backend.embeddings.models.describe_model`` reads.
"""

import dataclasses
import hashlib
import json
import re
import types
from typing import Any

import numpy as np

from backend.embeddings.models import MODELS, LoadedModel, describe_model

DIM = MODELS["minilm"].dimensions


class FakeTokenizer:
    """Whitespace words plus [CLS] and [SEP]; a fast tokenizer with offsets."""

    is_fast = True
    truncation_side = "right"
    padding_side = "right"
    # The serialized definition (like tokenizers' JSON). ``runtime`` stands in
    # for the truncation and padding state that real encode calls overwrite.
    definition: dict[str, Any] = {
        "version": "1.0",
        "normalizer": {"type": "BertNormalizer", "lowercase": True},
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": {"type": "TemplateProcessing", "single": "[CLS] $A [SEP]"},
        "model": {"type": "WordLevel", "vocab": "fake-30522"},
    }

    def __init__(self) -> None:
        self.runtime: dict[str, Any] = {"truncation": None, "padding": None}

    def __len__(self) -> int:
        return 30522

    @property
    def backend_tokenizer(self) -> Any:
        """Serializes the definition with the current runtime state, as
        ``tokenizers.Tokenizer.to_str()`` does."""
        return types.SimpleNamespace(
            to_str=lambda: json.dumps({**self.definition, **self.runtime})
        )

    def use(self, max_length: int) -> None:
        """What transformers' set_truncation_and_padding does on encode."""
        self.runtime = {
            "truncation": {"max_length": max_length, "strategy": "LongestFirst"},
            "padding": {"strategy": "BatchLongest"},
        }

    def words(self, text: str) -> list[tuple[int, int]]:
        return [m.span() for m in re.finditer(r"\S+", text)]

    def __call__(
        self,
        texts,
        *,
        add_special_tokens,
        truncation,
        max_length=None,
        return_offsets_mapping=False,
    ):
        assert add_special_tokens is True  # special tokens are always counted
        if not return_offsets_mapping:  # token counts: never truncated
            assert truncation is False
            return {"input_ids": [[0] * (len(self.words(t)) + 2) for t in texts]}
        spans = self.words(texts)
        if truncation:
            spans = spans[: max_length - 2]  # right side, like BERT
        return {"offset_mapping": [(0, 0), *spans, (0, 0)]}


def _bag_of_words(text: str) -> np.ndarray:
    vector = np.zeros(DIM, dtype=np.float32)
    for word in text.lower().replace(".", " ").split():
        vector[int(hashlib.sha256(word.encode()).hexdigest(), 16) % DIM] += 1.0
    vector[0] += 1e-3  # never all-zero
    return vector / np.linalg.norm(vector)


class FakeBertTokenizer(FakeTokenizer):
    """Reports its class name as ``BertTokenizer``, like the real models'."""


FakeBertTokenizer.__name__ = "BertTokenizer"


def _module_class(qualified: str, **attributes: Any) -> type:
    """A class whose qualified name is a real sentence-transformers module's."""
    module, _, name = qualified.rpartition(".")
    return type(name, (), {"__module__": module, "__qualname__": name, **attributes})


Transformer = _module_class(
    "sentence_transformers.base.modules.transformer.Transformer"
)
Pooling = _module_class(
    "sentence_transformers.sentence_transformer.modules.pooling.Pooling",
    get_config_dict=lambda self: dict(self.config),
)
Normalize = _module_class("sentence_transformers.base.modules.normalize.Normalize")


class FakeEncoder:
    def __init__(
        self, *, pooling_mode: str = "cls", do_lower_case: bool = True
    ) -> None:
        self.tokenizer = FakeBertTokenizer()
        self.max_seq_length = 256
        self.encoded: list[str] = []
        transformer = Transformer()
        transformer.do_lower_case = do_lower_case
        transformer.auto_model = types.SimpleNamespace(
            config=types.SimpleNamespace(max_position_embeddings=512)
        )
        pooling = Pooling()
        pooling.config = {
            "embedding_dimension": DIM,
            "include_prompt": True,
            "pooling_mode": pooling_mode,
        }
        self.modules = [transformer, pooling, Normalize()]

    def __iter__(self):
        return iter(self.modules)

    def __getitem__(self, index: int) -> Any:
        return self.modules[index]

    def encode_document(self, texts, *, prompt, **_: Any) -> np.ndarray:
        self.tokenizer.use(self.max_seq_length)
        self.encoded.extend(texts)
        return np.stack([_bag_of_words(prompt + t) for t in texts])

    def encode_query(self, query, *, prompt, **_: Any) -> np.ndarray:
        self.tokenizer.use(self.max_seq_length)
        return _bag_of_words(prompt + query)

    # Used by the AFT-011 service; unused by the AFT-010 runner.

    similarity_fn_name = "cosine"

    def get_embedding_dimension(self) -> int:
        return DIM

    def preprocess(self, texts, prompt=None, **_: Any) -> dict[str, np.ndarray]:
        """The encoder's own tokenization: prompt prepended, truncated."""
        self.tokenizer.use(self.max_seq_length)
        lengths = [
            min(len(self.tokenizer.words((prompt or "") + t)) + 2, self.max_seq_length)
            for t in texts
        ]
        return {"input_ids": np.zeros((len(texts), max(lengths)), dtype=np.int64)}


FAKE_CONFIG = {
    "bge-small": {"pooling_mode": "cls", "do_lower_case": True},
    "minilm": {"pooling_mode": "mean", "do_lower_case": False},
}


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
