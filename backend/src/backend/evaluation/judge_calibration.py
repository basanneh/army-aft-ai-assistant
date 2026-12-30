"""Checking the judge against reference annotations (AFT-040).

1. ``label_template`` writes every case with empty labels, without saying what
   an example was designed to test.
2. An annotator fills it in *before* any judge result exists.
3. ``freeze_labels`` validates the labels and stores them with their hash, who
   labelled them and when. Only frozen labels can be used, and their hash is
   part of the calibration run's identity.
4. ``agreement`` compares the judge with them, category by category.

The annotator and the judge can split a sentence into different claims, so claims
are compared per segment: a segment counts as contradicted if any claim in it
is, otherwise unverifiable if any claim is, otherwise correct.

Calibration examples are constructed. They never enter the baseline, and
agreement on twelve of them is an indication, not a validated error rate.

Annotations can come from a person or be AI-assisted. A calibration run must
state which (:data:`ANNOTATION_SOURCES`), because agreement with AI-assisted
annotations is not agreement with independent human judgment.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field, ValidationError

from backend.evaluation.golden import GoldenDataset
from backend.evaluation.judge import (
    JudgeCase,
    Judgment,
    _Reply,
    build_case,
)
from backend.evaluation.run_log import now

CALIBRATION_PATH = (
    Path(__file__).with_name("calibration") / "atp-7-22-02.judge-calibration.v1.json"
)


class CalibrationError(ValueError):
    """The calibration data or labels are unusable. Holds ids only."""


class ContextRef(_Reply):
    query_id: str
    requirement_id: str


class CalibrationExample(_Reply):
    example_id: str
    designed_to_test: str
    query_id: str
    context: list[ContextRef] = Field(min_length=1)
    answer: str = Field(min_length=1)


class CalibrationSet(_Reply):
    schema_version: Literal["aft-040-calibration/1"]
    calibration_id: str
    description: str
    development_sha256: str
    examples: list[CalibrationExample] = Field(min_length=1)


@dataclass(frozen=True, slots=True)
class Calibration:
    calibration_id: str
    sha256: str
    cases: Mapping[str, JudgeCase]


def load_calibration(
    dataset: GoldenDataset, dataset_sha256: str, path: Path = CALIBRATION_PATH
) -> Calibration:
    """Build the cases from excerpts of the development dataset."""
    raw = path.read_bytes()
    failed = False
    try:
        data = CalibrationSet.model_validate_json(raw)
    except ValidationError:
        failed = True
    if failed:
        raise CalibrationError("the calibration file is malformed")
    if data.development_sha256 != dataset_sha256:
        raise CalibrationError("the calibration was built on another dataset")
    queries = {q.query_id: q for q in dataset.queries}
    excerpts = {
        (q.query_id, r.requirement_id): "\n\n".join(
            s.text for s in r.alternatives[0].segments
        )
        for q in dataset.queries
        for r in q.evidence
    }
    cases: dict[str, JudgeCase] = {}
    for example in data.examples:
        keys = [(c.query_id, c.requirement_id) for c in example.context]
        if (
            example.example_id in cases
            or example.query_id not in queries
            or any(k not in excerpts for k in keys)
        ):
            raise CalibrationError(
                f"{example.example_id}: duplicate id or unknown reference"
            )
        cases[example.example_id] = build_case(
            queries[example.query_id],
            answer=example.answer,
            context="\n\n".join(
                f"[Source {n}]\nContent:\n{excerpts[k]}"
                for n, k in enumerate(keys, start=1)
            ),
            source_ids=range(1, len(keys) + 1),
        )
    return Calibration(data.calibration_id, hashlib.sha256(raw).hexdigest(), cases)


# --- reference annotations -----------------------------------------------------

ANNOTATION_SOURCES: Mapping[str, str] = {
    "human": "Labelled by a person without AI assistance. One annotator is not "
    "an established ground truth.",
    "ai-assisted": "AI-assisted annotations, NOT independent human ground truth. "
    "Agreement can be inflated by biases the annotating model and the judge share.",
}

Correctness = Literal["correct", "contradicted", "unverifiable", "no_fact"]


class _SegmentAnnotation(_Reply):
    segment_id: int
    text: str
    correctness: Correctness
    grounded: bool | None


class _CitationAnnotation(_Reply):
    citation_id: str
    source_id: int
    supports: bool


class _RequirementAnnotation(_Reply):
    requirement_id: str
    label: str
    status: Literal["met", "partial", "missing"]


class _ExampleAnnotation(_Reply):
    example_id: str
    question: str
    supplied_context: str
    reference: list[dict[str, Any]]
    answer: str
    answer_type: Literal["answer", "partial", "abstention"]
    context_answerability: Literal["sufficient", "partial", "insufficient"]
    segments: list[_SegmentAnnotation]
    citations: list[_CitationAnnotation]
    requirements: list[_RequirementAnnotation]


class _Labels(_Reply):
    calibration_id: str
    calibration_sha256: str
    instructions: list[str]
    examples: list[_ExampleAnnotation]


class FrozenLabels(_Reply):
    calibration_id: str
    calibration_sha256: str
    labelled_by: Annotated[str, Field(pattern=r"^[a-z0-9]+(?:[-_.][a-z0-9]+)*$")]
    frozen_at: str
    labels_sha256: str
    labels: dict[str, dict[str, Any]]


INSTRUCTIONS = [
    "Replace every null. Label from the texts shown here only, not from memory, "
    "and before seeing any judge result.",
    "answer_type: answer | partial | abstention.",
    "context_answerability: does supplied_context contain what the question "
    "needs? sufficient | partial | insufficient.",
    "segments.correctness, against reference: correct | contradicted | "
    "unverifiable (reference neither confirms nor contradicts it) | no_fact.",
    "segments.grounded, against supplied_context: true | false; leave null only "
    "for no_fact.",
    "citations.supports: does that one source support the statement it is "
    "attached to? A source that was not supplied never does.",
    "requirements.status, against the answer: met | partial | missing.",
    "Do not change any other field.",
]


def _blank(example_id: str, case: JudgeCase) -> dict[str, Any]:
    payload = case.payload()
    return {
        "example_id": example_id,
        "question": case.question,
        "supplied_context": case.context,
        "reference": payload["requirements"] + payload["additional_reference"],
        "answer": case.answer,
        "answer_type": None,
        "context_answerability": None,
        "segments": [
            {
                "segment_id": s.segment_id,
                "text": case.text(s),
                "correctness": None,
                "grounded": None,
            }
            for s in case.segments
        ],
        "citations": [
            {"citation_id": c.citation_id, "source_id": c.source_id, "supports": None}
            for c in case.citations
        ],
        "requirements": [
            {"requirement_id": r.requirement_id, "label": r.label, "status": None}
            for r in case.essential
        ],
    }


def label_template(calibration: Calibration) -> dict[str, Any]:
    return {
        "calibration_id": calibration.calibration_id,
        "calibration_sha256": calibration.sha256,
        "instructions": INSTRUCTIONS,
        "examples": [_blank(i, case) for i, case in calibration.cases.items()],
    }


def _labels_sha(labels: Mapping[str, Any]) -> str:
    text = json.dumps(labels, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


def freeze_labels(
    filled: str, calibration: Calibration, *, labelled_by: str
) -> dict[str, Any]:
    """Validate a completed template and make it a frozen record.

    Raises:
        CalibrationError: A label is missing or invalid, or anything but the
            labels was changed.
    """
    problem = None
    try:
        data = _Labels.model_validate_json(filled)
    except ValidationError as error:
        first = error.errors(include_input=False, include_url=False)[0]
        problem = ".".join(str(p) for p in first["loc"])
    if problem is not None:
        raise CalibrationError(f"missing or invalid label at {problem or 'top level'}")
    # Blanking the labels again must give back the original template.
    blanked = data.model_dump()
    for example in blanked["examples"]:
        example["answer_type"] = example["context_answerability"] = None
        for s in example["segments"]:
            s["correctness"] = s["grounded"] = None
        for c in example["citations"]:
            c["supports"] = None
        for r in example["requirements"]:
            r["status"] = None
    if blanked != label_template(calibration):
        raise CalibrationError("something other than the labels was changed")
    labels: dict[str, dict[str, Any]] = {}
    for e in data.examples:
        case = calibration.cases[e.example_id]
        for s in e.segments:
            if (s.grounded is None) != (s.correctness == "no_fact"):
                raise CalibrationError(
                    f"{e.example_id} segment {s.segment_id}: grounded must be null "
                    "exactly for no_fact"
                )
        for c, occurrence in zip(e.citations, case.citations, strict=True):
            if c.supports and not occurrence.resolved:
                raise CalibrationError(
                    f"{e.example_id} {c.citation_id}: a source that was not "
                    "supplied cannot support anything"
                )
        labels[e.example_id] = {
            "answer_type": {"answer": e.answer_type},
            "context_answerability": {"context": e.context_answerability},
            "claim_correctness": {str(s.segment_id): s.correctness for s in e.segments},
            "groundedness": {str(s.segment_id): s.grounded for s in e.segments},
            "citation_support": {c.citation_id: c.supports for c in e.citations},
            "requirement_status": {r.requirement_id: r.status for r in e.requirements},
        }
    record = {
        "calibration_id": calibration.calibration_id,
        "calibration_sha256": calibration.sha256,
        "labelled_by": labelled_by,
        "frozen_at": now(),
        "labels_sha256": _labels_sha(labels),
        "labels": labels,
    }
    return _frozen(record, calibration).model_dump()


def _frozen(record: Mapping[str, Any], calibration: Calibration) -> FrozenLabels:
    failed = False
    try:
        frozen = FrozenLabels.model_validate(record)
    except ValidationError:
        failed = True
    if failed:
        raise CalibrationError("malformed frozen labels or reviewer name")
    if (
        frozen.calibration_sha256 != calibration.sha256
        or frozen.labels_sha256 != _labels_sha(frozen.labels)
        or set(frozen.labels) != set(calibration.cases)
    ):
        raise CalibrationError(
            "the labels were changed after freezing or belong to other examples"
        )
    return frozen


def load_frozen_labels(path: Path, calibration: Calibration) -> FrozenLabels:
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        record = None
    if not isinstance(record, dict):
        raise CalibrationError("the frozen labels are not a JSON object")
    return _frozen(record, calibration)


# --- agreement -------------------------------------------------------------------

_FAVOUR: Mapping[str, tuple[Any, ...]] = {
    "claim_correctness": ("contradicted", "unverifiable", "correct"),
    "groundedness": (False, True),
    "citation_support": (False, True),
    "requirement_status": ("missing", "partial", "met"),
}
"""Labels from least to most favourable to the answer."""
CATEGORIES = ("answer_type", "context_answerability", *_FAVOUR)


def judge_labels(judgment: Judgment, case: JudgeCase) -> dict[str, dict[str, Any]]:
    """A judgment in the shape of the reference annotations."""
    correctness: dict[str, Any] = {}
    grounded: dict[str, Any] = {}
    supports: dict[str, list[bool]] = {c.citation_id: [] for c in case.citations}
    for s in judgment.segments:
        found = {c.correctness for c in s.claims}
        correctness[str(s.segment_id)] = next(
            (v for v in _FAVOUR["claim_correctness"] if v in found), "no_fact"
        )
        grounded[str(s.segment_id)] = (
            all(c.grounded for c in s.claims) if s.claims else None
        )
        for claim in s.claims:
            for c in claim.citations:
                supports[c.citation_id].append(c.supports)
    return {
        "answer_type": {"answer": judgment.answer_type},
        "context_answerability": {"context": judgment.context_answerability},
        "claim_correctness": correctness,
        "groundedness": grounded,
        "citation_support": {k: bool(v) and all(v) for k, v in supports.items()},
        "requirement_status": {
            r.requirement_id: r.status for r in judgment.requirements
        },
    }


def agreement(
    annotations: Mapping[str, Mapping[str, Mapping[str, Any]]],
    judged: Mapping[str, Mapping[str, Mapping[str, Any]] | None],
) -> dict[str, Any]:
    """Agreement per category over examples with a valid judgment.

    ``judge_more_favourable`` counts the disagreements that would inflate the
    baseline's scores. Examples without a judgment are listed, not scored.
    """
    out: dict[str, Any] = {}
    for category in CATEGORIES:
        compared = agreed = favourable = 0
        disagreements = []
        order = _FAVOUR.get(category, ())
        for example_id, labels in judged.items():
            if labels is None:
                continue
            for key, expected in annotations[example_id][category].items():
                actual = labels[category][key]
                compared += 1
                if actual == expected:
                    agreed += 1
                    continue
                if expected in order and actual in order:
                    favourable += order.index(actual) > order.index(expected)
                disagreements.append(
                    {
                        "example_id": example_id,
                        "label": key,
                        "annotation": expected,
                        "judge": actual,
                    }
                )
        out[category] = {
            "agreement": agreed / compared if compared else None,
            "agreed": agreed,
            "compared": compared,
            "judge_more_favourable": favourable,
            "disagreements": disagreements,
        }
    return {
        "categories": out,
        "examples": len(annotations),
        "examples_judged": sum(v is not None for v in judged.values()),
        "examples_without_judgment": sorted(
            set(annotations) - {k for k, v in judged.items() if v is not None}
        ),
    }
