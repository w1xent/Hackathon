"""Remove artifacts with explicit evidence that they are not distinct observations."""

from collections import defaultdict
from decimal import Decimal, InvalidOperation
import re
from unicodedata import normalize


_RAG_SETTINGS = re.compile(r"(?:retrieval|retriever|retrieved|retrievalconfig)?topk|learningrate|"
                           r"(?:traintest|trainvalidationtest|dataset|data|train|test|validation)?split(?:ratio|fraction|proportion|percentage)?|"
                           r"(?:training|validation|test)(?:data)?(?:fraction|proportion|percentage)")
_MATERIAL_PROPERTIES = re.compile(r"λ(?:abs)?(?:max|onset)|lambdamax|absorptionmaxim(?:um|a)|"
                                   r"(?:e)?(?:homo|lumo)(?:level|energy|cv|ups|opt)?|"
                                   r"(?:optical)?(?:eg|bandgap)(?:opt|optical)?")
_QUALITATIVE_WITH_VALUE = re.compile(
    r"\b(?:highest|best|maximum)\s+recall(?:\s*@\s*\d+\b)?(?:\s+(?:of|was|is|reached))?\s*[:=]?\s*"
    r"([-−+]?\d+(?:[.,]\d+)?)(?![\w.])", re.I,
)


def _token(value):
    return re.sub(r"[^\w]|_", "", normalize("NFKC", value or "").casefold())


def _number(value):
    try:
        return Decimal(str(value).strip().rstrip("%").replace("−", "-").replace(",", "."))
    except InvalidOperation:
        return None


def _sources(row):
    return row.provenance.source_block_ids if row.provenance else ()


def _non_result(row, domain, document):
    name = _token(row.metric_name)
    if domain == "solar" and _MATERIAL_PROPERTIES.fullmatch(name):
        return "material_property"
    if domain == "rag" and _RAG_SETTINGS.fullmatch(name):
        return "configuration_or_split_setting"
    if domain == "rag" and name in {"highestrecall", "bestrecall", "maximumrecall"}:
        value = _number(row.raw_value)
        for source in _sources(row):
            block = document.sources.get(source, {})
            words = block.get("text_pdf") or block.get("text") or ""
            if value is not None and any(_number(number) == value for number in _QUALITATIVE_WITH_VALUE.findall(words)):
                return None
        return "qualitative_metric_without_printed_value"
    return None


def _scope(row, domain):
    excluded = {"publication_id", "result_id", "duplicate_of", "provenance", "note", "source_page", "source_table",
                "source_section", "source_figure", "source_fragment", "raw_value", "raw_unit", "metric_value",
                "metric_unit", "normalized_value", "normalized_unit", "metric_name"}
    # Any differing split, cutoff, link, statistic, spread or timing keeps the observations separate.
    metadata = row.model_dump_json(exclude=excluded, exclude_none=True)
    unit = _token(row.raw_unit or row.metric_unit)
    if (row.raw_unit or row.metric_unit) == "%" or unit == "percent":
        unit = "%"
    value = _number(row.raw_value)
    if value is None:
        value = (row.raw_value or "").strip()
    validation = row.provenance.validation if row.provenance else None
    context = validation.model_dump_json(exclude_none=True) if validation else "{}"
    # Without primary links a merged cell can carry different conditions. Keep different context hints apart.
    has_links = (row.device_id and row.measurement_id if domain == "solar" else
                 row.config_id and row.dataset_id and row.experiment_id)
    hints = () if has_links or not row.provenance else tuple(row.provenance.context)
    return (row.publication_id, _token(row.metric_name), value, unit, metadata, context, hints)


def refine_results(rows, domain, document):
    removals, replacements = {}, {}
    valid, cells, signatures = {}, {}, {}
    for row in rows:
        key = row.result_id
        if reason := _non_result(row, domain, document):
            removals[key] = reason
            continue
        valid[key] = row
        anchors = {source for source in _sources(row) if document.sources.get(source, {}).get("parent")
                   and not document.sources[source].get("header")}
        if len(anchors) == 1:
            cells[key] = next(iter(anchors))
        if row.raw_value and row.metric_name and row.result_origin:
            signatures[key] = _scope(row, domain)

    by_cell, by_scope = defaultdict(list), defaultdict(list)
    for key, signature in signatures.items():
        if key in cells:
            by_cell[cells[key], signature].append(key)
            by_scope[signature].append(key)
    for matching in by_cell.values():
        for key in matching[1:]:
            replacements[key] = matching[0]
            removals[key] = "same_cell_and_context"
    if domain == "solar":
        for key, row in valid.items():
            if key in cells or key not in signatures or not (row.device_id and row.measurement_id):
                continue
            peers = {replacements.get(other, other) for other in by_scope[signatures[key]]}
            explicit = replacements.get(row.duplicate_of, row.duplicate_of)
            abstract = any("abstract" in document.sections.get(source, "").casefold() for source in _sources(row))
            if len(peers) == 1 and (explicit in peers or abstract):
                replacements[key] = next(iter(peers))
                removals[key] = "abstract_or_duplicate_with_table_source"

    retained = []
    for key, row in valid.items():
        if key in removals:
            continue
        target = replacements.get(row.duplicate_of, row.duplicate_of)
        if target in removals or target == key:
            target = None
        retained.append(row if target == row.duplicate_of else row.model_copy(update={"duplicate_of": target}))
    return retained, removals
