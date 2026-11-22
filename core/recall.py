"""Добор пропущенных значений после этапа results (включается VINITI_RECALL=1).

1. `table_fill_records` — результаты прямо из ячеек таблиц без модели: столбец с заголовком-метрикой из
   словаря домена (`core.rules.vocabulary`), числовая ячейка, которую не процитировал ни один результат.
   Связи (конфигурация, устройство…) не заполняются — их нет в ячейке; значение подтверждается привязкой
   к источнику как обычно.
2. `uncovered_candidates` — числа в отправленных модели блоках и ячейках, которых нет ни в одном результате;
   по ним Extractor делает короткий второй запрос к модели (`Extractor._recall_pass`).
"""
from __future__ import annotations

import os
import re
from decimal import Decimal, InvalidOperation

from core.rules import metric_key, vocabulary

MAX_RECALL_CANDIDATES = 40  # чисел в одном запросе второго прохода
MAX_RECALL_REQUESTS = 3  # запросов второго прохода на статью
_NUMBER = re.compile(r"[-+−]?\d+(?:[.,]\d+)?")
_RESULT_NUMBER = re.compile(r"(?<![\w.,])(?:\d+(?:[.,]\d+)?\s?%|\d*[.,]\d+(?![\w]|[.,]\d))")
_UNIT = re.compile(r"\(([^()]{1,20})\)\s*$")
_SPREAD_BEFORE = re.compile(r"(?:±|\+/-|\+-)\s*$")


def enabled() -> bool:
    return os.environ.get("VINITI_RECALL") == "1"


def _num(text) -> Decimal | None:
    m = _NUMBER.search(str(text or "").replace("−", "-"))
    if not m:
        return None
    try:
        return Decimal(m.group().replace(",", "."))
    except InvalidOperation:
        return None


def _same(a: Decimal | None, b: Decimal | None) -> bool:
    return a is not None and b is not None and (a == b or a * 100 == b or a == b * 100)


def _covered(rows) -> tuple[set[str], set[tuple]]:
    """Процитированные источники и пары (страница, число) у уже извлечённых результатов."""
    cited, values = set(), set()
    for row in rows:
        prov = row.provenance
        ids = set(prov.source_block_ids) if prov else set()
        cited |= ids
        page = prov.source_page if prov else None
        value = _num((prov.raw_value if prov and prov.raw_value else None) or row.raw_value)
        if value is not None:
            values.add((page, value))
        spread = _num(getattr(row, "spread_value", None))
        if spread is not None:
            values.add((page, spread))  # разброс «± 6.6» уже учтён в записи, это не отдельное значение
    return cited, values


def _is_covered(value, page, source_id, cited, values) -> bool:
    if source_id in cited:
        return True
    return any(p == page and _same(v, value) for p, v in values)


def _sent_ids(result) -> set[str]:
    """ID блоков и ячеек, которые ушли модели в завершённых частях / запросе этапа results."""
    sent = set()
    for part in result.parts:
        if part.get("stage") == "results" and part.get("status") in ("completed", "cached"):
            sent |= set(part.get("block_ids", [])) | set(part.get("cell_ids", []))
    for event in result.request_log:
        if event.get("stage") == "results" and event.get("status") == "completed":
            sent |= set(event.get("source_ids", []))
    return sent


def _header_metric(text: str, domain: str) -> tuple[str | None, str | None]:
    """«PCE (%)» -> ('PCE', '%'); «# Docs.» -> (None, None)."""
    text = (text or "").strip()
    unit = None
    m = _UNIT.search(text)
    if m:
        unit, text = m.group(1).strip(), text[:m.start()].strip()
    canonical = vocabulary(domain).get(metric_key(text)) if text else None
    return canonical, unit


def table_fill_records(document, result, domain: str) -> list[dict]:
    """Данные записей Result из непокрытых ячеек таблиц со столбцом-метрикой (без модели)."""
    rows = result.records.get("Result", [])
    cited, values = _covered(rows)
    sent = _sent_ids(result)
    out = []
    for block in document.blocks.values():
        if block.get("kind") != "table" or not block.get("cells") or block["block_id"] not in sent:
            continue
        header_rows = {c["row"] for c in block["cells"] if c.get("header")}
        if not header_rows:
            continue
        columns = {}
        for c in block["cells"]:
            if c["row"] in header_rows:
                canonical, unit = _header_metric(c.get("text_pdf") or c.get("text") or "", domain)
                if canonical:
                    columns[c["col"]] = (canonical, unit, c.get("text_pdf") or c.get("text"))
        if not columns:
            continue
        labels = {c["row"]: (c.get("text_pdf") or c.get("text") or "").strip() for c in block["cells"]
                  if c["col"] == 0 and c["row"] not in header_rows}
        for c in block["cells"]:
            if c["row"] in header_rows or c["col"] not in columns:
                continue
            text = (c.get("text_pdf") or c.get("text") or "").strip()
            value = _num(text)
            if value is None or _is_covered(value, block["page"], c["cell_id"], cited, values):
                continue
            canonical, unit, header = columns[c["col"]]
            raw = _NUMBER.search(text.replace("−", "-")).group()
            out.append({
                "publication_id": result.publication_id, "result_id": f"table_{c['cell_id']}",
                "metric_name": canonical, "raw_value": raw, "raw_unit": unit, "result_origin": "primary",
                "extraction_status": "extracted", "source_table": block.get("label"),
                "provenance": {"source_block_ids": [c["cell_id"]], "source_page": block["page"],
                               "source_table": block.get("label"), "raw_value": raw, "raw_unit": unit,
                               "context": [x for x in (labels.get(c["row"]), header) if x]},
            })
    return out


def uncovered_candidates(document, result) -> list[dict]:
    """Числа в отправленных модели блоках и ячейках, не попавшие ни в один результат."""
    rows = result.records.get("Result", [])
    cited, values = _covered(rows)
    sent = _sent_ids(result)
    out, seen = [], set()
    for source_id in sorted(sent):
        unit = document.sources.get(source_id)
        if not unit:
            continue
        page = unit.get("page")
        is_cell = "parent" in unit
        text = unit.get("text_pdf") or unit.get("text") or ""
        if is_cell and unit.get("header"):
            continue
        pattern = _NUMBER if is_cell else _RESULT_NUMBER
        # число сразу после «±» — разброс другого значения, а не отдельный результат
        found = [m.group() for m in pattern.finditer(text) if not _SPREAD_BEFORE.search(text[:m.start()])]
        for token in found:
            value = _num(token)
            key = (source_id, value)
            if value is None or key in seen or _is_covered(value, page, source_id, cited, values):
                continue
            seen.add(key)
            out.append({"source_id": source_id, "block_id": unit.get("parent") or source_id, "page": page,
                        "value": token.strip()})
    return out
