"""Replay participant dev annotations to exercise integration before domain adapters arrive."""

import csv
import re
from bisect import bisect_left
from collections import defaultdict
from dataclasses import replace
from functools import partial
from pathlib import Path

from core.contracts import Block, Decision, Document, Issue, Page, Record, Review, Source
from core.pipeline import Stages
from core.submission import HEADERS, key_column

LIGATURES = str.maketrans({"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl", "−": "-"})


def _quote(text: str) -> str:
    return " ".join(text.translate(LIGATURES).split())


def _read_pdf(article, *, ocr_language=None):
    try:
        import pymupdf
    except ImportError as exc:
        raise RuntimeError("Install the project dependencies to read PDFs with PyMuPDF") from exc
    pages, blocks = [], []
    with pymupdf.open(article.path) as pdf:
        for number, page in enumerate(pdf, 1):
            dimensions = page.rect
            pages.append(Page(number, dimensions.width, dimensions.height))
            words = page.get_text("words")
            method = "native"
            if not words and ocr_language:
                try:
                    from core.tesseract import tessdata_dir  # PyMuPDF без TESSDATA_PREFIX не находит модели
                    textpage = page.get_textpage_ocr(language=ocr_language, dpi=300, full=True,
                                                     tessdata=tessdata_dir())
                except RuntimeError as exc:
                    raise RuntimeError(f"OCR failed on page {number}: {exc}") from exc
                words = page.get_text("words", textpage=textpage)
                method = "ocr"
            for index, (*coords, word, _, _, _) in enumerate(words, 1):
                rect = (pymupdf.Rect(*coords) * page.rotation_matrix) & dimensions
                if not rect.is_empty:
                    blocks.append(Block(
                        f"p{number:04}-w{index:05}", number, word, tuple(rect), method=method,
                    ))
    return Document(article, tuple(pages), tuple(blocks))


class _PageText:
    def __init__(self, blocks):
        self.blocks = [b for b in blocks if _quote(b.text)]
        self.ends = []
        offset = 0
        words = []
        for block in self.blocks:
            word = _quote(block.text)
            words.append(word)
            offset += len(word)
            self.ends.append(offset)
            offset += 1
        self.text = " ".join(words)

    def confirm(self, source, raw=None):
        fragment = _quote(source.fragment or "")
        if not self.text:
            return replace(source, status="needs_review", detail="page_has_no_recognized_text")
        if not fragment:
            return replace(source, status="needs_review", detail="visual_review_required")
        pattern = r"(?<!\w)" + re.escape(fragment) + r"(?!\w)"
        matcher = re.compile(pattern)
        a_match = matcher.search(self.text)
        if a_match is None:
            return replace(source, status="needs_review", detail="literal_fragment_not_found")
        if matcher.search(self.text, a_match.start() + 1):
            return replace(source, status="needs_review", detail="fragment_repeated_on_page")
        if raw is not None and str(raw).strip():
            raw_pattern = r"(?<![\w.+-])" + re.escape(_quote(str(raw))) + r"(?![\w.])"
            if not re.search(raw_pattern, fragment):
                return replace(source, status="needs_review", detail="raw_value_not_in_fragment")
        first = bisect_left(self.ends, a_match.start())
        last = bisect_left(self.ends, a_match.end())
        span = self.blocks[first:last + 1]
        boxes = tuple(block.bbox for block in span if block.bbox is not None)
        if len(boxes) != len(span):
            return replace(source, status="needs_review", detail="fragment_has_no_complete_geometry")
        return replace(source, bboxes=boxes, block_id=span[0].block_id,
                       method=span[0].method, status="verified")


def _check_sources(doc, items):
    grouped = defaultdict(list)
    for block in doc.blocks:
        grouped[block.page].append(block)
    page_text = {page.number: _PageText(grouped[page.number]) for page in doc.pages}
    for item in items:
        raw = item.fields.get("raw_value") if isinstance(item, Record) else None
        sources = tuple(
            page_text[source.page].confirm(source, raw) if source.page in page_text else
            replace(source, page=None, status="needs_review",
                    detail=f"source_page_outside_pdf:{source.page}")
            for source in item.sources
        )
        yield replace(item, sources=sources)


def _detach_source(row):
    page = row.pop("source_page", None)
    locations = {name: row.pop(f"source_{name}", None)
                 for name in ("fragment", "section", "table", "figure")}
    if page is None:
        if any(locations.values()):
            raise ValueError("Source locator without a page in dev_gold")
        return ()
    return (Source(int(page), **locations),)


def build(domain: str, dev_dir: Path, *, ocr_language=None, reader=None) -> Stages:
    """Read dev_gold annotations; a local reader can be injected for a smoke run."""
    root = dev_dir.parent / "dev_gold"
    publications, records, issues = {}, defaultdict(list), defaultdict(list)
    for table, fields in HEADERS[domain].items():
        key = key_column(domain, table)
        with (root / f"{table}.csv").open(encoding="utf-8-sig", newline="") as stream:
            csv_reader = csv.DictReader(stream, strict=True)
            if tuple(csv_reader.fieldnames or ()) != fields:
                raise ValueError(f"Unexpected {table}.csv headers in {root}")
            for data in csv_reader:
                row = {field: value if value != "" else None for field, value in data.items()}
                pid = row.pop("publication_id")
                if table == "publications":
                    included = row.pop("in_scope")
                    if included not in {"true", "false"} or pid in publications:
                        raise ValueError(f"Invalid or repeated publication in dev_gold: {pid}")
                    publications[pid] = Decision(included == "true", row.pop("exclusion_reason"), row)
                    continue
                row_id = row.pop(key)
                sources = _detach_source(row)
                if table == "issues":
                    ids = tuple(x.strip() for x in (row.pop("record_ids") or "").split(";") if x.strip())
                    issues[pid].append(Issue(row_id, **row, record_ids=ids, sources=sources))
                else:
                    missing = {name: "not_reported" for name, value in row.items() if value is None}
                    records[pid].append(Record(table, row_id, row, sources, missing))

    def screen(document):
        return publications[document.article.publication_id]

    def extract(document, _decision):
        return tuple(records[document.article.publication_id])

    def verify(document, candidates):
        return Review(tuple(_check_sources(document, candidates)))

    def validate(document, _records):
        return tuple(_check_sources(document, issues[document.article.publication_id]))

    return Stages(
        version=f"dev-gold-v1:{ocr_language or 'native'}",
        parse=reader or partial(_read_pdf, ocr_language=ocr_language),
        screen=screen, extract=extract, verify=verify,
        normalize=lambda _doc, checked: checked, validate=validate,
    )
