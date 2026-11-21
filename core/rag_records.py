"""Keep the more precise record when two RAG outputs describe the same table cell."""

from collections import Counter
from unicodedata import normalize


def _label(value):
    return " ".join(normalize("NFKC", value or "").casefold().split())


def without_topic_table_copies(rows, document):
    """Remove a table-wide copy only when a single, identical cell-backed row is present."""
    topic_cells = {}
    headers = {}
    for block in document.blocks.values():
        raw = {(cell["row"], cell["col"]): cell for cell in block.get("cells", ())}
        labels = {key: _label(cell.get("text_pdf") or cell.get("text")) for key, cell in raw.items()}
        if [labels.get((0, column)) for column in range(4)] != ["#", "label", "# docs.", "percent"]:
            continue
        headers[block["block_id"]] = {cell["cell_id"] for (row, _), cell in raw.items() if row == 0}
        topics = {key[0]: label for key, label in labels.items()
                  if key[0] > 0 and key[1] == 1 and label}
        counts = Counter(topics.values())
        for row, topic in topics.items():
            index = labels.get((row, 0), "")
            if counts[topic] != 1 or not index.isdecimal():
                continue
            for column, metric in ((2, "document count"), (3, "document percentage")):
                if (cell := raw.get((row, column))) and cell.get("text_pdf"):
                    topic_cells[cell["cell_id"]] = (block["block_id"], index, topic, metric, cell["text_pdf"])

    precise = {}
    table_only = []
    referenced = {row.duplicate_of for row in rows if row.duplicate_of}
    for row in rows:
        if row.result_origin != "primary" or row.duplicate_of or not row.provenance or not row.raw_value:
            continue
        references = row.provenance.source_block_ids
        signature = row.model_dump_json(exclude={"result_id", "metric_variant", "provenance"})
        metric = _label(row.metric_name)
        variant = _label(row.metric_variant)
        cells = {topic_cells[cell] for cell in references if cell in topic_cells}
        if len(cells) == 1:
            table, index, topic, column_metric, printed = next(iter(cells))
            if (metric == column_metric and _label(printed) == _label(row.raw_value)
                    and variant in {topic, f"{topic} (cluster {index})"}):
                precise.setdefault((table, topic, signature), []).append(row)
        elif not cells and row.result_id not in referenced:
            tables = [source for source in references if source in headers]
            if len(tables) == 1 and set(references) <= {tables[0], *headers[tables[0]]}:
                table_only.append((row, (tables[0], variant, signature)))
    copies = {}
    for row, key in table_only:
        targets = precise.get(key, ())
        if len(targets) == 1:
            validation = row.provenance.validation
            if (validation is None or not validation.model_dump(exclude_none=True)
                    or validation == targets[0].provenance.validation):
                copies[row.result_id] = targets[0].result_id
    return [row for row in rows if row.result_id not in copies], copies
