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


@dataclass(frozen=True)
class Decision:
    in_scope: bool
    reason: str | None = None
    bibliography: Fields = field(default_factory=dict)
    evidence_block_ids: tuple[str, ...] = ()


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
    status: Literal["pending", "verified", "needs_review"] = "pending"
    field_name: str | None = None
    detail: str | None = None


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


@dataclass(frozen=True)
class Review:
    records: tuple[Record, ...]
    issues: tuple[Issue, ...] = ()


@dataclass(frozen=True)
class ArticleResult:
    document: Document
    decision: Decision
    review: Review
