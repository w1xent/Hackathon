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
# Параметры прибора, которые эталон Solar записывает как результаты (по написанию метрики без пробелов и знаков).
_SOLAR_DEVICE_METRIC = re.compile(r"pce|efficien|voc|opencircuit|jsc|shortcircuit|currentdensity|fillfactor|^ff|"
                                  r"^rs$|^rsh$|seriesresist|shuntresist|resistance|retained|stabil|steadystate|"
                                  r"eqe|vmpp|jmpp|mpp|maximumpower|deficit|avt|transmitt|cri|colorrender|lue|"
                                  r"lightutiliz|hysteresis|^hi$|bifacial|t80|t90|t95|power")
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
    if domain == "solar" and name and not _SOLAR_DEVICE_METRIC.search(name):
        return "not_device_metric"  # характеристика материала или плёнки, а не параметр прибора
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
    metadata = row.model_dump(exclude=excluded, exclude_none=True)
    unit = _token(row.raw_unit or row.metric_unit)
    if (row.raw_unit or row.metric_unit) == "%" or unit == "percent":
        unit = "%"
    value = _number(row.raw_value)
    if value is None:
        value = (row.raw_value or "").strip()
    validation = row.provenance.validation if row.provenance else None
    if validation:
        metadata.update({f"validation.{key}": value
                         for key, value in validation.model_dump(exclude_none=True).items()})
    fields = frozenset((key, value) for key, value in metadata.items() if value != "")
    # Without primary links a merged cell can carry different conditions. Keep different context hints apart.
    has_links = (row.device_id and row.measurement_id if domain == "solar" else
                 row.config_id and row.dataset_id and row.experiment_id)
    hints = () if has_links or not row.provenance else tuple(row.provenance.context)
    core = (row.publication_id, _token(row.metric_name), value, unit)
    return core, fields, hints


def _context_hints(row):
    return tuple(row.provenance.context) if row.provenance else ()


def refine_results(rows, domain, document):
    removals, replacements = {}, {}
    valid, signatures = {}, {}
    table_anchors = set()
    by_source, by_table_scope = defaultdict(list), defaultdict(list)
    for row in rows:
        key = row.result_id
        if reason := _non_result(row, domain, document):
            removals[key] = reason
            continue
        valid[key] = row
        if not row.raw_value or not row.metric_name:
            continue
        signature = signatures[key] = _scope(row, domain)
        sources = set(_sources(row))
        cells = {source for source in sources if document.sources.get(source, {}).get("parent")
                 and not document.sources[source].get("header")}
        if len(cells) == 1:
            anchor = next(iter(cells))
            table_anchors.add(key)
            if row.result_origin:
                by_table_scope[signature].append(key)
        elif not cells and len(sources) == 1:
            anchor = next(iter(sources))
            if document.blocks.get(anchor, {}).get("kind") not in {"text", "paragraph", "list_item"}:
                continue
        else:
            continue
        by_source[anchor, signature[0]].append(key)

    for matching in by_source.values():
        exact, retained = {}, []
        # Consider the rows with more documented context first. A unique richer match is required.
        for key in sorted(matching, key=lambda item: -len(signatures[item][1])):
            signature = signatures[key]
            if signature in exact:
                replacements[key] = exact[signature]
                removals[key] = "same_cell_and_context" if key in table_anchors else "same_text_block_and_context"
                continue
            fields = signature[1]
            hints = _context_hints(valid[key])
            richer = [other for other in retained if fields < signatures[other][1]
                      and (not hints or hints == _context_hints(valid[other]))]
            if len(richer) == 1:
                replacements[key] = richer[0]
                removals[key] = "incomplete_copy_same_source"
            else:
                retained.append(key)
            if valid[key].result_origin:
                exact[signature] = key

    def replacement(key):
        while key in replacements:
            key = replacements[key]
        return key

    if domain == "solar":
        for key, row in valid.items():
            if (key in table_anchors or key in removals or key not in signatures
                    or not (row.device_id and row.measurement_id and row.result_origin)):
                continue
            peers = {replacement(other) for other in by_table_scope[signatures[key]]}
            explicit = replacement(row.duplicate_of)
            abstract = any("abstract" in document.sections.get(source, "").casefold() for source in _sources(row))
            if len(peers) == 1 and (explicit in peers or abstract):
                replacements[key] = next(iter(peers))
                removals[key] = "abstract_or_duplicate_with_table_source"

    retained = []
    for key, row in valid.items():
        if key in removals:
            continue
        target = replacement(row.duplicate_of)
        if target in removals or target == key:
            target = None
        retained.append(row if target == row.duplicate_of else row.model_copy(update={"duplicate_of": target}))
    return retained, removals
