"""Recognize explicitly labeled record values already transcribed from Solar tables."""

import re
from unicodedata import normalize


def _plain(text):
    return " ".join(normalize("NFKC", text or "").casefold().split())


def table_record_value(row, document):
    """Return the numeric record, its physical cell and caption, when unambiguous."""
    if row.get("result_origin") != "primary" or row.get("aggregation") != "mean":
        return None
    raw = _plain(row.get("raw_value"))
    match = re.fullmatch(r"\d+(?:[.,]\d+)?\s*±\s*\d+(?:[.,]\d+)?\s*\((\d+(?:[.,]\d+)?)\)", raw)
    if not match:
        return None
    cells = []
    for identifier in (row.get("provenance") or {}).get("source_block_ids", ()):
        source = document.sources.get(identifier, {})
        if source.get("parent") and raw == _plain(source.get("text_pdf")):
            cells.append((identifier, source["parent"]))
    if len(cells) != 1:
        return None
    identifier, parent = cells[0]
    table = document.blocks[parent]
    captions = list(table.get("caption_ids", ()))
    if not captions:
        # Continuation pages can lack the caption link. Use the printed table number.
        continuation = re.search(r"\btable\s+(\d+)\.?\s+cont(?:\.|inued\b)",
                                 _plain(table.get("text_pdf")))
        if continuation:
            label = rf"table\s+{continuation[1]}"
            captions = [key for key, block in document.blocks.items()
                        if block.get("kind") == "caption" and (
                            re.fullmatch(label, _plain(block.get("label")))
                            or re.match(rf"{label}\b", _plain(block.get("text_pdf")))
                        )]
    explicit = [key for key in captions
                if re.search(r"\brecord(?: values?)?\s*\(between parentheses\)",
                             _plain(document.blocks.get(key, {}).get("text_pdf")))]
    return (match[1], identifier, explicit[0]) if len(explicit) == 1 else None


def make_table_record(row, value):
    """Retain observation identity and provenance while separating the reported record."""
    provenance = {**row["provenance"], "raw_value": value, "source_fragment": None}
    provenance["context"] = [*provenance.get("context", ()), "Record value printed in parentheses"]
    return {**row, "result_id": f"{row['result_id']}_record", "aggregation": "champion",
            "metric_value": float(value.replace(",", ".")), "raw_value": value, "spread_value": None,
            "duplicate_of": None, "source_fragment": None, "normalized_value": None,
            "normalized_unit": None, "provenance": provenance}
