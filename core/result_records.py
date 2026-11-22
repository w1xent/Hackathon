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


_CONCLUSION = re.compile(r"^\W*(?:\d+(?:\.\d+)*\.?\s*)?(?:conclusions?|concluding remarks|summary and outlook)\b", re.I)
_APPROX = re.compile(r"^\s*(?:~|≈|approx|around|about|ca\.)", re.I)
_DIGITS = re.compile(r"\d+(?:[.,]\d+)?")


def _visible_cell_numbers(document, page):
    """Числа видимых ячеек (текст с обрезкой по странице) таблиц страницы `page`."""
    cache = document.__dict__.setdefault("_visible_cell_numbers", {})
    if page not in cache:
        cache[page] = {token.replace(",", ".")
                       for block in document.blocks.values() if block.get("kind") == "table" and block.get("page") == page
                       for cell in block.get("cells") or () if cell.get("text_source") == "pdf"
                       for token in _DIGITS.findall(cell.get("text_pdf") or "")}
    return cache[page]


def _cell_text_off_page(row, document):
    """Значение из ячейки, текст которой взят из невидимой части страницы (`text_source: pdf_unclipped`), когда то же
    число видно в таблице соседней страницы: строки таблицы с. 12 «вылезают» за край с. 13 в потоке PDF (D021 Solar)."""
    value = _DIGITS.search(str((row.provenance.raw_value if row.provenance else None) or row.raw_value or ""))
    if not value:
        return False
    number = value.group().replace(",", ".")
    cells = [document.sources.get(source, {}) for source in _sources(row)]
    cells = [cell for cell in cells if cell.get("parent")]
    if not cells or any(cell.get("text_source") != "pdf_unclipped" for cell in cells):
        return False
    page = document.sources.get(cells[0]["parent"], {}).get("page") or (row.provenance.source_page if row.provenance else None)
    if page is None:
        return False
    return any(number in _visible_cell_numbers(document, other) for other in (page - 1, page + 1))


_FRAMING = re.compile(r"^\W*(?:\d+(?:\.\d+)*\.?\s*)?(?:introduction|discussion|conclusions?|concluding remarks)\b", re.I)


def _framing_repeats(rows, document):
    """Повторы своих результатов во введении и обсуждении: та же метрика и то же число уже есть в другом разделе.
    Эталон Solar записывает повторы из аннотации и текста результатов (duplicate_of), но не из введения/обсуждения;
    чужие (цитируемые) значения во введении не совпадают с собственными и остаются."""
    def framing(row):
        sources = _sources(row)
        return bool(sources) and all(_FRAMING.search(document.sections.get(source) or "") for source in sources)

    elsewhere = {(_token(row.metric_name), _number(row.raw_value)) for row in rows
                 if not framing(row) and _number(row.raw_value) is not None}
    return {row.result_id for row in rows
            if framing(row) and (_token(row.metric_name), _number(row.raw_value)) in elsewhere}


def _figure_source(row, document):
    return any(document.blocks.get(source, {}).get("kind") in {"picture", "chart"}
               or document.blocks.get(source, {}).get("chart_values") for source in _sources(row))


_EXAMPLE = re.compile(r"case stud|qualitative (?:comparison|example|analysis|result|case)|showcase|"
                      r"\ban example\b|\bexample of\b|\ba sample (?:is|of)\b|screenshot|walkthrough", re.I)


def _example_figure(row, document):
    """Значение из рисунка-примера (кейс, качественное сравнение, образец документа): цифры на иллюстрации — часть
    примера, а не результат (RAG D017: «Additional Case Studies», «A sample is…»). Решает подпись или раздел."""
    sources = _sources(row)
    if not sources:
        return False
    for source in sources:
        block = document.blocks.get(source) or {}
        if block.get("kind") not in {"picture", "chart"}:
            return False
        captions = [document.blocks.get(cid, {}) for cid in block.get("caption_ids") or ()]
        captions += list(block.get("captions") or ())
        text = " ".join([document.sections.get(source) or ""] + [c.get("text_pdf") or c.get("text") or "" for c in captions])
        if not _EXAMPLE.search(text):
            return False
    return True


def _same_cell_repeats(rows, document):
    """Несколько записей из одной ячейки, совпадающих во всём, кроме названия метрики (то же число, связи,
    агрегация, k, условия) — одно наблюдение под разными названиями («Number of QA examples» / «Number of examples»);
    остаётся первая. Разные связи или условия в объединённой ячейке — разные наблюдения, они остаются."""
    seen, out = {}, set()
    for row in rows:
        cells = {source for source in _sources(row) if document.sources.get(source, {}).get("parent")}
        value = _number(row.raw_value)
        if len(cells) != 1 or value is None:
            continue
        _core, fields, _hints = _scope(row, "rag" if hasattr(row, "config_id") else "solar")
        key = (next(iter(cells)), value, fields, _context_hints(row))
        if key in seen:
            out.add(row.result_id)
        else:
            seen[key] = row.result_id
    return out


def _non_result(row, domain, document):
    name = _token(row.metric_name)
    if not (row.metric_name or "").strip():
        # без названия метрики запись не проходит проверку роли 4 и роняет всю статью (RAG D008, D011, D013)
        return "no_metric_name"
    if _example_figure(row, document):
        return "example_figure_content"
    if domain == "solar" and _MATERIAL_PROPERTIES.fullmatch(name):
        return "material_property"
    if domain == "solar" and name and not _SOLAR_DEVICE_METRIC.search(name):
        return "not_device_metric"  # характеристика материала или плёнки, а не параметр прибора
    if (row.raw_value and row.metric_value is None and not re.search(r"\d", str(row.raw_value))):
        # словесное «значение» («highest efficiency») без числа; пустое значение с missing_reason — по контракту
        return "no_numeric_value"
    if domain == "solar" and _APPROX.match(str(row.raw_value or "")) and _figure_source(row, document):
        # оценка по осям графика («~0.304»): в эталоне Solar все 367 значений с рисунков — напечатанные числа,
        # а оценки меняются от прочтения к прочтению (D022: 6 и 20 отсчётов в двух запусках)
        return "estimated_chart_value"
    if domain == "solar" and _cell_text_off_page(row, document):
        return "cell_text_not_in_pdf"
    if domain == "solar" and _sources(row) and all(
            _CONCLUSION.search(document.sections.get(source) or "") for source in _sources(row)):
        return "conclusion_repeat"  # итоги в заключении повторяют результаты; в эталоне Solar их нет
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

    for key in _same_cell_repeats([row for key, row in valid.items() if key not in removals], document):
        removals[key] = "same_cell_same_value"
    if domain == "solar":
        for key in _framing_repeats([row for key, row in valid.items() if key not in removals], document):
            removals[key] = "repeat_in_introduction_or_discussion"

    retained = []
    for key, row in valid.items():
        if key in removals:
            continue
        target = replacement(row.duplicate_of)
        if target in removals or target == key:
            target = None
        retained.append(row if target == row.duplicate_of else row.model_copy(update={"duplicate_of": target}))
    return retained, removals
