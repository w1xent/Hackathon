"""Orchestrate independent PDF, extraction, evidence and rule adapters."""

import math
import os
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

from core.contracts import Article, ArticleResult, Decision, Document, Issue, Record, Review, Source
from core.filehash import sha256_file
from core.store import Store
from core.submission import HEADERS, REFERENCES, key_column

SOURCE_COLUMNS = {
    "source_page", "source_fragment", "source_section", "source_table", "source_figure",
}


@dataclass(frozen=True)
class Extraction:
    review: Review
    processing: dict


class IncompleteExtraction(ValueError):
    def __init__(self, processing):
        self.processing = processing
        details = processing["processing_diagnostics"]
        super().__init__("Incomplete extraction: " + (
            "; ".join(f"{item['stage']}/{item['code']}: {item['detail']}" for item in details[:3])
            or str(processing["passes"])
        ))


@dataclass(frozen=True)
class Stages:
    version: str
    parse: Callable[[Article], Document]
    screen: Callable[[Document], Decision]
    extract: Callable[[Document, Decision], tuple[Record, ...] | Extraction]
    verify: Callable[[Document, tuple[Record, ...]], Review]
    normalize: Callable[[Document, tuple[Record, ...]], tuple[Record, ...]]
    validate: Callable[[Document, tuple[Record, ...]], tuple[Issue, ...]]


@dataclass(frozen=True)
class Outcome:
    publication_id: str
    status: str
    stage: str
    message: str | None = None
    in_scope: bool | None = None
    records: int = 0
    issues: int = 0
    incomplete: bool = False
    processing: dict = field(default_factory=dict)


def select_pdfs(pdf_dir: Path, requested=()) -> list[Path]:
    directory = pdf_dir.resolve()
    if not directory.is_dir():
        raise ValueError(f"PDF directory does not exist: {directory}")
    pdfs = {}
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() == ".pdf":
            if path.stem in pdfs:
                raise ValueError(f"Duplicate publication ID: {path.stem}")
            pdfs[path.stem] = path
    if not pdfs:
        raise ValueError(f"No PDFs in {directory}")
    selected = {Path(name).stem if name.lower().endswith(".pdf") else name
                for name in requested}
    if missing := selected - pdfs.keys():
        raise ValueError(f"PDFs not found: {', '.join(sorted(missing))}")
    return [path for pid, path in pdfs.items() if not selected or pid in selected]


def _check_source(source: Source, pages, blocks, owner):
    if source.status not in {"verified", "visual_only", "needs_review"}:
        raise ValueError(f"{owner}: invalid source status at handoff")
    if source.method not in {None, "native", "ocr", "visual"}:
        raise ValueError(f"{owner}: invalid source method")
    boxes = (*source.bboxes, *source.value_bboxes)
    if source.region is not None:
        boxes += (source.region,)
    if source.page is None and source.status == "needs_review" and not boxes:
        return
    if type(source.page) is not int or source.page not in pages:
        raise ValueError(f"{owner}: source page {source.page} is outside the PDF")
    if source.status == "verified":
        if not (source.method and (source.bboxes or source.value_bboxes or source.checker_ok is True)
                and (source.fragment or source.table or source.figure)):
            raise ValueError(f"{owner}: verified source requires a method, evidence and a locator")
        if source.checker_ok is False:
            raise ValueError(f"{owner}: checker rejected a verified source")
        if source.method in {"native", "ocr"} and not source.fragment:
            raise ValueError(f"{owner}: text verification requires a literal fragment")
        if source.block_id is not None and blocks.get(source.block_id) != source.page:
            raise ValueError(f"{owner}: verified block ID must resolve to that page")
    page = pages[source.page]
    if source.bbox_exact and (not source.bboxes or source.bbox_precision not in {"word", "line", "cell"}):
        raise ValueError(f"{owner}: exact source needs quote coordinates and a known precision")
    for x0, y0, x1, y1 in boxes:
        if not (0 <= x0 < x1 <= page.width and 0 <= y0 < y1 <= page.height):
            raise ValueError(f"{owner}: source box does not fit page {source.page}")


def _check_duplicates(results):
    completed = set()
    for result_id in results:
        seen = set()
        current = result_id
        while current and current not in completed:
            if current in seen:
                raise ValueError(f"{result_id}: duplicate_of contains a cycle")
            seen.add(current)
            current = str(results[current].fields.get("duplicate_of") or "").strip()
        completed.update(seen)


def _check_result(article: Article, result: ArticleResult):
    document, decision, review = result.document, result.decision, result.review
    if document.article != article:
        raise ValueError("Parser returned a different article")
    pages = {}
    for expected, page in enumerate(document.pages, 1):
        if (type(page.number) is not int or page.number != expected
                or not math.isfinite(page.width) or not math.isfinite(page.height)
                or min(page.width, page.height) <= 0):
            raise ValueError("Pages must be contiguous from 1 and have finite positive dimensions")
        pages[page.number] = page
    if not pages:
        raise ValueError("PDF has no pages")
    blocks = {}
    for block in document.blocks:
        if not block.block_id or block.block_id in blocks or block.page not in pages:
            raise ValueError(f"Invalid or repeated block ID: {block.block_id!r}")
        blocks[block.block_id] = block.page
    if any(key not in blocks for key in decision.evidence_block_ids):
        raise ValueError("Screening references an unknown block")
    if type(decision.in_scope) is not bool:
        raise ValueError("Screening requires a boolean in_scope")
    has_reason = bool((decision.reason or "").strip())
    if has_reason != (not decision.in_scope):
        raise ValueError("Screening requires a reason only for excluded articles")
    headers = HEADERS[article.domain]
    unknown_bibliography = decision.bibliography.keys() - {"title", "year", "DOI", "authors"}
    if unknown_bibliography:
        raise ValueError(f"Unknown bibliography fields: {sorted(unknown_bibliography)}")
    if not decision.in_scope and (review.records or review.issues):
        raise ValueError("Excluded publication has dependent rows")

    records: dict[str, dict[str, Record]] = {table: {} for table in headers}
    for record in review.records:
        table, record_id = record.table, record.record_id
        if table not in headers or table in {"publications", "issues"}:
            raise ValueError(f"Unexpected record table: {table}")
        _check_id(record_id, table)
        if record_id in records[table]:
            raise ValueError(f"Repeated {table} ID: {record_id}")
        records[table][record_id] = record
        reserved = {"publication_id", "record_id", key_column(article.domain, table)} | SOURCE_COLUMNS
        if misplaced := record.fields.keys() & reserved:
            raise ValueError(f"{record_id}: reserved fields {sorted(misplaced)}")
        allowed = (set(headers[table]) | record.fields.keys()) - reserved
        for name, status in record.field_status.items():
            if name not in allowed or status not in {"ambiguous", "not_reported"}:
                raise ValueError(f"{record_id}: invalid field status for {name}")
            if status == "not_reported" and record.fields.get(name) is not None:
                raise ValueError(f"{record_id}: not_reported field {name} must be null")
        for source in record.sources:
            if source.field_name is not None and source.field_name not in allowed:
                raise ValueError(f"{record_id}: invalid source field {source.field_name}")
            _check_source(source, pages, blocks, record_id)

    for table, links in REFERENCES[article.domain].items():
        for record in records[table].values():
            for column, target, multiple in links:
                value = str(record.fields.get(column) or "")
                values = value.split(";") if multiple else [value]
                for entry in filter(None, map(str.strip, values)):
                    if entry not in records[target]:
                        raise ValueError(f"{record.record_id}: {column}={entry} not in {target}")
    for record in records["results"].values():
        status = record.fields.get("extraction_status")
        if status not in {"extracted", "present_not_extractable", "absent"}:
            raise ValueError(f"{record.record_id}: invalid extraction_status")
    _check_duplicates(records["results"])
    issue_ids = set()
    for issue in review.issues:
        _check_id(issue.issue_id, "issues")
        if issue.issue_id in issue_ids:
            raise ValueError(f"Repeated issue ID: {issue.issue_id}")
        issue_ids.add(issue.issue_id)
        if not (issue.check_name.strip() and issue.description.strip()
                and issue.severity in {"info", "warning", "error"}
                and issue.status in {"violation", "not_evaluable"}):
            raise ValueError(f"{issue.issue_id}: incomplete issue")
        if unknown := set(issue.record_ids) - records["results"].keys():
            raise ValueError(f"{issue.issue_id}: unknown results {sorted(unknown)}")
        for source in issue.sources:
            _check_source(source, pages, blocks, issue.issue_id)


def _check_id(value: str, table: str):
    if not isinstance(value, str) or not value or value != value.strip() or ";" in value:
        raise ValueError(f"{table}: invalid ID {value!r}")


def process_article(article: Article, stages: Stages, store: Store, mode="pipeline") -> Outcome:
    stage = "parse"
    processing = {}
    try:
        pdf_sha256 = sha256_file(article.path)
        document = stages.parse(article)
        stage = "screen"
        decision = stages.screen(document)
        if decision.in_scope is None:
            if not decision.reason:
                raise ValueError("Screening review requires a reason")
            store.record_failure(article, stage, decision.reason, stages.version, mode, status="needs_review")
            return Outcome(article.publication_id, "needs_review", stage, decision.reason)
        review = Review(())
        if decision.in_scope:
            stage = "extract"
            extracted = stages.extract(document, decision)
            extraction_issues = ()
            if isinstance(extracted, Extraction):
                processing = extracted.processing
                if processing["incomplete"] and os.environ.get("VINITI_TOLERANT") != "1":
                    raise IncompleteExtraction(processing)
                records, extraction_issues = extracted.review.records, extracted.review.issues
            else:
                records = extracted
            stage = "verify"
            checked = stages.verify(document, records)
            stage = "normalize"
            records = tuple(
                replace(record, sources=(Source(None, status="needs_review", detail="source_missing"),))
                if record.table == "results" and record.fields.get("extraction_status") == "extracted"
                and not record.sources else record
                for record in stages.normalize(document, checked.records)
            )
            stage = "validate"
            review = Review(records, extraction_issues + checked.issues + stages.validate(document, records))
        stage = "contract"
        result = ArticleResult(document, decision, review)
        _check_result(article, result)
        stage = "store"
        store.replace_article(result, stages.version, mode, expected_pdf_sha256=pdf_sha256, processing=processing)
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
        if isinstance(exc, IncompleteExtraction):
            processing = exc.processing
        store.record_failure(article, stage, message, stages.version, mode, processing=processing)
        return Outcome(article.publication_id, "failed", stage, message,
                       incomplete=processing.get("incomplete", False), processing=processing)
    return Outcome(article.publication_id, "ok", "complete", in_scope=decision.in_scope,
                   records=len(review.records), issues=len(review.issues),
                   incomplete=processing.get("incomplete", False), processing=processing)
