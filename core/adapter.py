"""Connect the shipped parser, extractor and domain rules to the CLI."""

from dataclasses import asdict, replace
from hashlib import sha256
import json
import os
from pathlib import Path

from core.contracts import Block, Decision, Document, Issue, Page, Record, Review, Source, adapt_record
from core.pipeline import Extraction, SOURCE_COLUMNS, Stages
from core.submission import key_column


def _document(article, parsed):
    pages = tuple(Page(p["page"], p["width"], p["height"]) for p in parsed["pages"])
    blocks = []
    for block in parsed["blocks"]:
        kind = {"table": "table", "caption": "caption", "picture": "figure"}.get(block["kind"], "text")
        method = "ocr" if block.get("source") == "ocr" else "native"
        blocks.append(Block(block["block_id"], block["page"], block["text"], block.get("bbox"), kind, method))
        for cell in block.get("cells", ()):
            blocks.append(Block(cell["cell_id"], block["page"], cell["text"], cell.get("bbox"), "table", method))
    return Document(article, pages, tuple(blocks), parsed)


def _source(row, ground, document):
    from core.batch import source_payload

    evidence = row.get("provenance") or {}
    payload = source_payload(ground, {
        **row, **{key: row.get(key) or evidence.get(key) for key in
                  ("source_page", "source_table", "source_figure")},
    })
    page = payload["page"]
    reasons = tuple(payload["reasons"])
    if page not in {p.number for p in document.pages}:
        return Source(None, status="needs_review", reasons=(*reasons, "source_page_unavailable"),
                      checker_ok=payload["checker_ok"], rapidocr_found=payload["rapidocr_found"],
                      tesseract_found=payload["tesseract_found"])
    page_shape = document.pages[page - 1]

    def clip(coords):
        x0, y0, x1, y1 = coords
        box = (max(x0, 0), max(y0, 0), min(x1, page_shape.width), min(y1, page_shape.height))
        return box if box[0] < box[2] and box[1] < box[3] else None

    boxes = tuple(box for coords in payload["bboxes"] if (box := clip(coords)) is not None)
    value_boxes = tuple(box for coords in payload["value_bboxes"] if (box := clip(coords)) is not None)
    region = clip(payload["region"]) if payload["region"] else None
    status = payload["status"]
    if status == "verified" and not (boxes or value_boxes) and payload["checker_ok"] is not True:
        status = "needs_review"
        reasons = (*reasons, "no_bbox")
    block_id = payload["block_id"]
    if block_id and not any(block.block_id == block_id and block.page == page for block in document.blocks):
        block_id = None
    return Source(
        # Выгружается только текст, который проверил ground (_ground.fragment), и только если чекер его
        # засчитает. Для visual_only это подпись рисунка («Figure 7»): место подтверждено, значение с
        # графика — нет (это отражает status). source_fragment записи (LLM) НЕ подставляется никогда.
        page, fragment=ground.get("fragment")
        if status in ("verified", "visual_only") and payload["checker_ok"] is True else None,
        block_id=block_id, bboxes=boxes, section=payload["section"],
        table=payload["table"], figure=payload["figure"], method=payload["method"], status=status,
        field_name=payload["field_name"], detail="; ".join(reasons) or None,
        checker_ok=payload["checker_ok"], engine=payload["engine"],
        bbox_source=payload["bbox_source"] if boxes else None,
        bbox_precision=payload["bbox_precision"] if boxes else None, reasons=reasons,
        bbox_exact=bool(boxes) and payload["bbox_exact"], value_bboxes=value_boxes, region=region,
        fragment_source=payload["fragment_source"],
        rapidocr_found=payload["rapidocr_found"], tesseract_found=payload["tesseract_found"],
    )


def _records(document, schema, extraction):
    out = []
    for name, models in extraction.records.items():
        entity = schema.entities[name]
        table = Path(entity.csv_file).stem
        if table == "publications":
            continue
        for model in models:
            row = model.model_dump()
            record_id = row[entity.id_field]
            fields = {}
            for field, spec in entity.fields.items():
                column = spec.csv_name or field
                if column in {"publication_id", key_column(document.article.domain, table)} | SOURCE_COLUMNS:
                    continue
                value = row[field]
                if isinstance(value, list) and spec.reference and spec.reference.many:
                    value = (spec.reference.separator or ";").join(value)
                fields[column] = value
            if table == "results" and fields.get("extraction_status") is None and fields.get("raw_value"):
                fields["extraction_status"] = "extracted"
            validation = (row.get("provenance") or {}).get("validation") or {}
            fields.update({name: value for name, value in validation.items() if value is not None})
            ground = extraction.grounding.get((name, record_id), {}).get("_ground", {})
            sources = (_source(row, ground, document),) if table == "results" else ()
            field_status = {key: "not_reported" for key, value in fields.items() if value is None}
            out.append(Record(table, record_id, fields, sources, field_status))
    return tuple(out)


def extraction_handoff(document, schema, result, processing):
    # терпимый режим (VINITI_TOLERANT=1): неполное извлечение тоже передаётся дальше, с пометкой в processing
    if processing["incomplete"] and os.environ.get("VINITI_TOLERANT") != "1":
        return Extraction(Review(()), processing)
    records = _records(document, schema, result)
    return Extraction(Review(records, tuple(_refinement_issues(result.refinements, records))), processing)


def _validation_input(document, records):
    entities = {(r.table, r.record_id): r.fields for r in records}
    for record in records:
        if record.table != "results":
            continue
        fields = {**record.fields, **record.fields.get("normalization_input", {})}
        if document.article.domain == "solar":
            device = entities.get(("devices", fields.get("device_id")), {})
            material_id = fields.get("material_id") or device.get("absorber_material_id")
            material = entities.get(("materials", material_id), {})
            measurement = entities.get(("measurements", fields.get("measurement_id")), {})
            context = adapt_record({**material, **device, **measurement, **fields})["context"]
            for key in ("device_id", "measurement_id", "material_id"):
                context[key] = fields.get(key)
        else:
            dataset = entities.get(("datasets", fields.get("dataset_id")), {})
            experiment = entities.get(("experiments", fields.get("experiment_id")), {})
            configuration = entities.get(("configurations", fields.get("config_id")), {})
            task = entities.get(("tasks", fields.get("task_id")), {})
            # A null Result field cannot override a value from a linked entity.
            linked = {**configuration, **dataset, **experiment, **task}
            linked.update({key: value for key, value in fields.items()
                           if key not in linked or (value is not None and value != "")})
            context = adapt_record(linked)["context"]
        sources = [{**asdict(s), "source_page": s.page, "source_fragment": s.fragment,
                    "grounding_status": s.status} for s in record.sources]
        payload = {**fields, "record_id": record.record_id, "publication_id": document.article.publication_id,
                   "context": context, "sources": sources}
        if fields.get("scale") and fields.get("scale_evidence_text") and fields.get("scale_evidence_kind"):
            payload["scale_evidence"] = {"kind": fields["scale_evidence_kind"], "text": fields["scale_evidence_text"]}
        yield payload


def _normalize(document, records):
    from core.normalize import normalize_records, normalize_illumination, reported_numeric_pair

    normalized = {row["record_id"]: row for row in normalize_records(
        list(_validation_input(document, records)), document.article.domain
    )}
    out = []
    for record in records:
        row = normalized.get(record.record_id) if record.table == "results" else None
        if row is None:
            out.append(record)
            continue
        names = ("normalized_value", "normalized_unit", "normalization_status", "normalization_note")
        fields = {**record.fields, **{name: row[name] for name in names},
                  "validation_context": row["context"], "canonical_metric": row.get("canonical_metric"),
                  "normalization_input": record.fields.get("normalization_input",
                      {key: record.fields.get(key) for key in ("metric_value", "metric_unit")})}
        # Successful normalization exports the canonical pair. Otherwise preserve
        # an unambiguous finite source number without inventing its scale.
        if row["normalization_status"] == "normalized":
            fields.pop("numeric_preservation_reason", None)
            fields.update(metric_value=row["normalized_value"], metric_unit=row["normalized_unit"])
        else:
            reported = reported_numeric_pair(row)
            fields.update(metric_value=reported["value"], metric_unit=reported["unit"],
                          numeric_preservation_reason=reported["reason"])
        exported_fields = (*names[:2], "metric_value", "metric_unit")
        if document.article.domain == "solar":
            fields["illumination_normalization"] = normalize_illumination(row)
            fields["normalized_spread"] = row["normalized_spread"]
        statuses = dict(record.field_status)
        for name in exported_fields:
            if fields[name] is not None:
                statuses.pop(name, None)
            elif row["normalization_status"] == "ambiguous":
                statuses[name] = "ambiguous"
        out.append(replace(record, fields=fields, field_status=statuses))
    return tuple(out)


def _validate(document, records):
    from core.validate import validate_records

    rows = list(_validation_input(document, records))
    domain = document.article.domain
    issues = validate_records(rows, domain)["issues"]
    sources_by_result = {r.record_id: r.sources for r in records if r.table == "results"}
    result_issues = tuple(
        Issue(
            item["issue_id"], item["check_name"], item["description"], item["severity"],
            tuple(item["record_ids"]),
            tuple(dict.fromkeys(
                source for row in item["sources"] for source in sources_by_result[row["record_id"]]
                if source.status == "verified"
            )),
            item["status"], item["details"], item["rule_source"],
        )
        for item in issues
    )
    if domain == "rag":
        return result_issues + tuple(_configuration_issues(document, records))
    return result_issues


def _configuration_issues(document, records):
    from core.validate import validate_records

    for config in records:
        if config.table != "configurations":
            continue
        config_id = config.record_id
        metrics = [
            {"publication_id": document.article.publication_id, "record_id": f"{config_id}/{name}",
             "metric": name, "raw": {"value": config.fields[name], "unit": config.fields.get("chunk_unit")},
             "context": {"configuration_id": config_id, "tokenizer": config.fields.get("tokenizer")}}
            for name in ("chunk_size", "chunk_overlap") if config.fields.get(name) is not None
        ]
        for issue in validate_records(metrics, "rag")["issues"]:
            if issue["rule_id"] == "rag.chunk_overlap":
                # Configuration IDs do not belong in the CSV column for result IDs.
                yield Issue(issue["issue_id"], issue["check_name"], f"Конфигурация {config_id}. {issue['description']}",
                            issue["severity"], status=issue["status"],
                            details={**issue["details"], "configuration_id": config_id},
                            rule_source=issue["rule_source"])


def build(domain, pdf_dir, *, provider="kie", cache_dir=Path("data/cache/viniti"), max_part_requests=None,
          max_requests=None, client=None, reviews=None):
    """Build the production stages for a configured extraction domain."""
    from core.extract import Extractor
    from core.filter import load_filter, resolve_review
    from core.llm import create_client
    from core.models import DOMAINS_DIR, load_schema

    if not all((DOMAINS_DIR / domain / name).is_file() for name in ("schema.yaml", "extract.yaml", "filter.yaml")):
        raise ValueError(f"No complete production extraction configuration for {domain}")
    from core.bibliography import extract as bibliography
    from core.parse import parse_cached, parser_version

    schema = load_schema(domain)
    classifier = load_filter(domain)
    reviews = reviews or {}
    extractor = Extractor(domain, cache_dir=cache_dir / "extract" / domain, cache_namespace=f"cli-{provider}")
    if client is None:
        client = create_client(provider, offline=True) if max_requests == 0 else create_client(provider)
    config = DOMAINS_DIR / domain
    versions = sha256()
    files = [*config.glob("*.yaml"), *config.glob("prompts/*.md")]
    for path in sorted(files):
        versions.update(str(path.relative_to(config)).encode())
        versions.update(path.read_bytes())
    versions.update(json.dumps([parser_version(), provider, client.model,
                                client.generation_options().model_dump(mode="json"), max_part_requests],
                               sort_keys=True).encode())

    from core.charts import enrich as read_charts, mode_from_env

    charts = mode_from_env()  # VINITI_CHARTS: off | cache | on
    if max_requests == 0 and charts == "on":
        charts = "cache"
    if charts != "off":
        versions.update(json.dumps(["charts", charts]).encode())
    if os.environ.get("VINITI_TOLERANT") == "1":
        versions.update(b"tolerant")
    corpus = sha256(str(pdf_dir.resolve()).encode()).hexdigest()[:16]

    def parse(article):
        parsed = parse_cached(article.path, domain=domain, set_name=pdf_dir.name,
                              out_root=cache_dir / "parsed" / corpus)
        if parsed.get("status") != "success":
            raise ValueError(f"PDF parser status: {parsed.get('status')}")
        read_charts(parsed, article.path, domain=domain, mode=charts)
        return _document(article, parsed)

    def classify(document):
        automatic = classifier.classify(document.parsed)
        review = reviews.get(document.article.publication_id)
        if review is not None:
            return resolve_review(document.parsed, automatic, **review)
        # VINITI_PRESUME_SCOPE=1: needs_review только из-за признаков «по умолчанию» (presumed в filter.yaml)
        # оформляется как ручное решение с явной причиной; иначе такие статьи не попадают в выгрузку.
        presumed = os.environ.get("VINITI_PRESUME_SCOPE") == "1" and classifier.presumption(automatic)
        if presumed:
            return resolve_review(document.parsed, automatic, in_scope=True, reason=presumed,
                                  source_block_ids=list(automatic.source_block_ids))
        return automatic

    def screen(document):
        return screen_document(document, classify(document), bibliography)

    def extract(document, _decision):
        result = extractor.extract(
            document.parsed, classify(document), client,
            verify_pdf=True, stop_on_llm_error=os.environ.get("VINITI_TOLERANT") != "1",
            max_part_requests=max_part_requests,
            max_requests=max_requests,
        )
        processing = result.processing(spec.id for spec, _, _ in extractor.stages)
        return extraction_handoff(document, schema, result, processing)

    # The extractor delegates verification to the PDF grounder before flattening candidates.
    return assembled_stages(f"cli-v1/{versions.hexdigest()[:16]}", parse, screen, extract)


def screen_document(document, decision, bibliography):
    data = bibliography(document.article.path, document.parsed)
    fields = {"title": data["title"], "year": data["year"], "DOI": data["doi"], "authors": data["authors"]}
    return Decision(decision.in_scope, decision.reason if decision.in_scope is not True else None,
                    fields, tuple(decision.source_block_ids),
                    review_reason=decision.reason if "manual_review" in decision.matched_criteria else None)


def assembled_stages(version, parse, screen, extract):
    return Stages(version, parse, screen, extract, lambda _document, records: Review(records), _normalize, _validate)


def _refinement_issues(found, records):
    results = {record.record_id for record in records if record.table == "results"}
    tables = {record.record_id: record.table for record in records}
    for item in found:
        payload = [item.stage, item.code, item.detail, item.record_id]
        issue_id = "postprocess-" + sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest()[:16]
        yield Issue(issue_id, f"postprocess.{item.code}", item.detail or item.code, "info",
                    (item.record_id,) if item.record_id in results else (), (), "not_evaluable",
                    {"stage": item.stage, "code": item.code, "record_id": item.record_id,
                     "table": tables.get(item.record_id)},
                    "core/refine.py: детерминированная постобработка роли 3")
