"""Connect the shipped parser, extractor and domain rules to the CLI."""

from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path

from core.contracts import Block, Decision, Document, Issue, Page, Record, Review, Source, adapt_record
from core.pipeline import SOURCE_COLUMNS, Stages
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
    evidence = row.get("provenance") or {}
    page = ground.get("page") or row.get("source_page") or evidence.get("source_page")
    figure = row.get("source_figure") or evidence.get("source_figure")
    table = row.get("source_table") or evidence.get("source_table")
    status = ground.get("status", "needs_review")
    reasons = tuple(ground.get("reasons", ()))
    if page not in {p.number for p in document.pages}:
        return Source(None, status="needs_review", reasons=(*reasons, "source_page_unavailable"))
    rects = ground.get("rects") or ground.get("value_rects") or []
    if not rects and ground.get("region"):
        rects = [ground["region"]]
    page_shape = document.pages[page - 1]
    boxes = []
    for rect in rects:
        if rect.get("page", page) != page:
            continue
        box = (max(rect["x0"], 0), max(rect["y0"], 0),
               min(rect["x1"], page_shape.width), min(rect["y1"], page_shape.height))
        if box[0] < box[2] and box[1] < box[3]:
            boxes.append(box)
    if status == "verified" and not boxes and ground.get("checker_ok") is not True:
        status = "needs_review"
        reasons = (*reasons, "no_bbox")
    mode = ground.get("mode")
    method = {"ocr": "ocr", "visual": "visual", "text": "native", "table": "native"}.get(mode)
    block_id = ground.get("block_id") or ground.get("region_block_id")
    if block_id and not any(block.block_id == block_id and block.page == page for block in document.blocks):
        block_id = None
    return Source(
        page, fragment=ground.get("fragment") if status == "verified" else None,
        block_id=block_id, bboxes=tuple(boxes), section=row.get("source_section"),
        table=table, figure=figure, method=method, status=status, checker_ok=ground.get("checker_ok"),
        bbox_source=ground.get("bbox_source"), bbox_precision=ground.get("bbox_precision"), reasons=reasons,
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


def _validation_input(document, records):
    entities = {(r.table, r.record_id): r.fields for r in records}
    for record in records:
        if record.table != "results":
            continue
        fields = record.fields
        if document.article.domain == "rag":
            dataset = entities.get(("datasets", fields.get("dataset_id")), {})
            experiment = entities.get(("experiments", fields.get("experiment_id")), {})
            configuration = entities.get(("configurations", fields.get("config_id")), {})
            context = adapt_record({**dataset, **configuration, **experiment, **fields})["context"]
        else:
            device = entities.get(("devices", fields.get("device_id")), {})
            material_id = fields.get("material_id") or device.get("absorber_material_id")
            material = entities.get(("materials", material_id), {})
            measurement = entities.get(("measurements", fields.get("measurement_id")), {})
            context = adapt_record({**material, **device, **measurement, **fields})["context"]
            context.update(device_id=fields.get("device_id"), measurement_id=fields.get("measurement_id"),
                           material_id=fields.get("material_id"), intensity_unit=measurement.get("intensity_unit"))
        sources = [{**asdict(s), "source_page": s.page, "source_fragment": s.fragment,
                    "grounding_status": s.status} for s in record.sources]
        payload = {**fields, "record_id": record.record_id, "publication_id": document.article.publication_id,
                   "context": context, "sources": sources}
        if fields.get("scale") and fields.get("scale_evidence_text") and fields.get("scale_evidence_kind"):
            payload["scale_evidence"] = {"kind": fields["scale_evidence_kind"], "text": fields["scale_evidence_text"]}
        yield payload


def _normalize(document, records):
    from core.normalize import normalize_records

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
        fields = {**record.fields, **{name: row[name] for name in names}}
        exported_fields = names[:2]
        if document.article.domain == "solar":
            fields.update(metric_value=row["normalized_value"], metric_unit=row["normalized_unit"])
            exported_fields += ("metric_value", "metric_unit")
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
    output = validate_records(rows, document.article.domain)
    sources_by_result = {r.record_id: r.sources for r in records if r.table == "results"}
    return tuple(
        Issue(
            item["issue_id"], item["check_name"], item["description"], item["severity"],
            tuple(item["record_ids"]),
            tuple(dict.fromkeys(
                source for row in item["sources"] for source in sources_by_result[row["record_id"]]
                if source.status == "verified"
            )),
            item["status"], item["details"], item["rule_source"],
        )
        for item in output["issues"]
    )


def build(domain, pdf_dir, *, provider="kie", cache_dir=Path("data/cache/viniti"), max_part_requests=None,
          max_requests=None,
          client=None):
    """Build the production stages for a configured extraction domain."""
    from core.extract import Extractor, IncompleteExtraction
    from core.filter import load_filter
    from core.llm import create_client
    from core.models import DOMAINS_DIR, load_schema

    if not all((DOMAINS_DIR / domain / name).is_file() for name in ("schema.yaml", "extract.yaml", "filter.yaml")):
        raise ValueError(f"No complete production extraction configuration for {domain}")
    from core.bibliography import extract as bibliography
    from core.parse import parse_cached, parser_version

    schema = load_schema(domain)
    classifier = load_filter(domain)
    extractor = Extractor(domain, cache_dir=cache_dir / "extract" / domain, cache_namespace=f"cli-{provider}")
    if client is None:
        client = create_client(provider)
    config = DOMAINS_DIR / domain
    versions = sha256()
    files = [*config.glob("*.yaml"), *config.glob("prompts/*.md")]
    for path in sorted(files):
        versions.update(str(path.relative_to(config)).encode())
        versions.update(path.read_bytes())
    versions.update(json.dumps([parser_version(), provider, client.model,
                                client.generation_options().model_dump(mode="json"), max_part_requests],
                               sort_keys=True).encode())

    corpus = sha256(str(pdf_dir.resolve()).encode()).hexdigest()[:16]

    def parse(article):
        parsed = parse_cached(article.path, domain=domain, set_name=pdf_dir.name,
                              out_root=cache_dir / "parsed" / corpus)
        if parsed.get("status") != "success":
            raise ValueError(f"PDF parser status: {parsed.get('status')}")
        return _document(article, parsed)

    def screen(document):
        decision = classifier.classify(document.parsed)
        data = bibliography(document.article.path, document.parsed)
        fields = {"title": data["title"], "year": data["year"], "DOI": data["doi"], "authors": data["authors"]}
        return Decision(decision.in_scope, decision.reason if decision.in_scope is not True else None,
                        fields, tuple(decision.source_block_ids))

    def extract(document, _decision):
        result = extractor.extract(
            document.parsed, classifier.classify(document.parsed), client,
            verify_pdf=True, stop_on_llm_error=True, max_part_requests=max_part_requests,
            max_requests=max_requests,
        )
        if result.incomplete:
            raise IncompleteExtraction(result)
        if (not result.links_valid or len(result.passes) != len(extractor.stages)
                or any(status not in {"completed", "cached"} for status in result.passes.values())
                or any(d.code in {"wrong_publication", "invalid_record_id", "invalid_record"}
                       for d in result.diagnostics)):
            detail = "; ".join(f"{d.stage}/{d.code}: {d.detail}" for d in result.diagnostics[:5])
            raise ValueError(f"Incomplete extraction for {document.article.publication_id}: {detail or result.passes}")
        return _records(document, schema, result)

    # The extractor delegates verification to the PDF grounder before flattening candidates.
    return Stages(f"cli-v1/{versions.hexdigest()[:16]}", parse, screen, extract,
                  lambda _document, records: Review(records), _normalize, _validate)
