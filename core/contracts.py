"""Adapter for case names and a small JSON-compatible role-4 contract."""
from copy import deepcopy

ALIASES = {
    "configuration_id": "config_id", "protocol_id": "evaluation_protocol",
    "dataset_split": "data_split", "k": "metric_k", "statistic": "aggregation",
    "measurement_kind": "aggregation",
}
CONTEXT_FIELDS = {
    "device_id", "measurement_id", "material_id", "batch_id", "scan_direction",
    "spectrum", "light_intensity", "intensity_unit", "temperature", "active_area", "area_unit",
    "area_definition", "certified", "measurement_type", "measurement_method",
    "architecture", "material_class", "device_type", "statistic", "task_id",
    "dataset_id", "dataset_version", "dataset_split", "protocol_id", "metric_variant",
    "task_type", "metric_direction", "configuration_id", "experiment_id", "query_set_id",
    "relevance_definition", "evaluation_method", "k", "no_retrieval_ablation",
    "tokenizer", "illumination", "sample_size", "result_origin", "stability_protocol",
    "measurement_kind", "scan_rate", "metric_canonical", "metric_definition_kind", "metric_definition_text",
}


def adapt_record(record: dict) -> dict:
    """No entity joins or inferred conditions: callers must resolve foreign keys."""
    out = deepcopy(record)
    out.setdefault("record_id", out.get("result_id"))
    out.setdefault("metric", out.get("metric_name"))
    if "raw" not in out:
        out["raw"] = {
            "value": out.get("raw_value", out.get("metric_value", out.get("value"))),
            "unit": out.get("raw_unit", out.get("metric_unit", out.get("unit"))),
        }
    ctx = out.setdefault("context", {})
    if ctx is None:
        ctx = out["context"] = {}
    for key in CONTEXT_FIELDS:
        alias = ALIASES.get(key, key)
        if key not in ctx:
            if key in out:
                ctx[key] = deepcopy(out[key])
            elif alias in out:
                ctx[key] = deepcopy(out[alias])
            elif alias in ctx:
                ctx[key] = deepcopy(ctx[alias])
    provenance = out.get("provenance") or {}
    if "source" not in out and "sources" not in out and isinstance(provenance, dict) and provenance.get("source_page"):
        source = {key: deepcopy(value) for key, value in provenance.items() if key != "context"}
        for key in ("source_fragment", "source_table", "source_figure", "source_section"):
            if not source.get(key) and out.get(key):
                source[key] = deepcopy(out[key])
        if source.get("grounding_status") == "verified":
            source["original_grounding_status"] = "verified"
            source["grounding_status"] = "confirmed"
        out["source"] = source
    if "source" not in out and "sources" not in out and "source_page" in out:
        out["source"] = {key: deepcopy(out[key]) for key in (
            "source_page", "source_fragment", "source_section", "source_table", "source_figure",
            "grounding_status", "block_id", "bbox") if key in out}
    return out


def missing(value):
    return value is None or value == ""

"""Types shared by the pipeline, domain adapters and the interface."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

Scalar = str | int | float | bool | None
Fields = Mapping[str, Scalar]
Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Article:
    domain: str
    path: Path

    @property
    def publication_id(self) -> str:
        return self.path.stem


@dataclass(frozen=True)
class Page:
    number: int
    width: float
    height: float


@dataclass(frozen=True)
class Block:
    block_id: str
    page: int
    text: str
    bbox: Box | None = None
    kind: Literal["text", "table", "figure", "caption"] = "text"
    method: Literal["native", "ocr"] = "native"
    cells: tuple[tuple[str, ...], ...] = ()


@dataclass(frozen=True)
class Document:
    article: Article
    pages: tuple[Page, ...]
    blocks: tuple[Block, ...]
    parsed: dict = field(default_factory=dict, repr=False, compare=False)


@dataclass(frozen=True)
class Decision:
    in_scope: bool | None
    reason: str | None = None
    bibliography: Fields = field(default_factory=dict)
    evidence_block_ids: tuple[str, ...] = ()
    review_reason: str | None = None


@dataclass(frozen=True)
class Source:
    page: int | None
    fragment: str | None = None
    block_id: str | None = None
    bboxes: tuple[Box, ...] = ()
    section: str | None = None
    table: str | None = None
    figure: str | None = None
    method: Literal["native", "ocr", "visual"] | None = None
    status: Literal["pending", "verified", "visual_only", "needs_review"] = "pending"
    field_name: str | None = None
    detail: str | None = None
    checker_ok: bool | None = None
    bbox_source: str | None = None
    bbox_precision: str | None = None
    reasons: tuple[str, ...] = ()
    engine: str | None = None
    bbox_exact: bool = False
    value_bboxes: tuple[Box, ...] = ()
    region: Box | None = None
    fragment_source: Literal["record", "suggested"] = "record"
    # Только для страниц-сканов, два независимых показателя (None — не скан / не проверялось):
    rapidocr_found: bool | None = None  # нашёл ли цитату наш OCR (RapidOCR через Docling)
    tesseract_found: bool | None = None  # нашёл ли её Tesseract — им проверяет официальный чекер --ocr


@dataclass(frozen=True)
class Record:
    table: str
    record_id: str
    fields: Fields = field(default_factory=dict)
    sources: tuple[Source, ...] = ()
    field_status: Mapping[str, Literal["not_reported", "ambiguous"]] = field(
        default_factory=dict
    )


@dataclass(frozen=True)
class Issue:
    issue_id: str
    check_name: str
    description: str
    severity: Literal["info", "warning", "error"] = "warning"
    record_ids: tuple[str, ...] = ()
    sources: tuple[Source, ...] = ()
    status: Literal["violation", "not_evaluable"] = "violation"
    details: Mapping[str, object] = field(default_factory=dict)
    rule_source: str | None = None


@dataclass(frozen=True)
class Review:
    records: tuple[Record, ...]
    issues: tuple[Issue, ...] = ()


@dataclass(frozen=True)
class ArticleResult:
    document: Document
    decision: Decision
    review: Review
