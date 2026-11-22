"""Trace saved extraction through the production adapter, rules and SQLite.

This is an offline replay after extraction, not a fresh CLI/LLM extraction. Raw
provenance claims are NOT promoted to verified Grounder results. Gold is unused.
"""
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import csv
import json
from pathlib import Path

from core import adapter
from core.contracts import Article, ArticleResult, Decision, Document, Page, Review
from core.extract import ExtractionResult
from core.models import create_models, load_schema
from core.store import Store
from core.rules import context
from eval.context_lineage import skipped_diagnostic


def trace(domain, pdf, bundle, db, csv_output=None):
    import pymupdf
    metadata = {key: bundle.get(key) for key in ("origin", "status", "diagnostics")}
    grounding = {(r["entity"], r["record_id"]): r for r in bundle.get("grounding", [])}
    bundle = bundle.get("records", bundle)
    schema = load_schema(domain)
    models = create_models(schema)
    extraction = ExtractionResult(domain, pdf.stem, 'completed',
        records={name: [models[name].model_validate(row) for row in rows]
                 for name, rows in bundle.items() if name in models}, grounding=grounding)
    if any(row.publication_id != pdf.stem for rows in extraction.records.values() for row in rows):
        raise ValueError('Publication IDs must match the PDF filename')
    with pymupdf.open(pdf) as file:
        document = Document(Article(domain, pdf), tuple(Page(i + 1, p.rect.width, p.rect.height)
                                                       for i, p in enumerate(file)), ())
    records = adapter._records(document, schema, extraction)
    linked = {r['record_id']: r for r in adapter._validation_input(document, records)}
    normalized = adapter._normalize(document, records)
    issues = adapter._validate(document, normalized)
    normalized_fields = {r.record_id: r.fields for r in normalized if r.table == 'results'}
    result = ArticleResult(document, Decision(True, review_reason='Offline review of supplied extraction'), Review(normalized, issues))
    rows, export_review = [], []
    originals = {r["result_id"]: r for r in bundle.get("Result", [])}
    with Store(db) as store:
        store.replace_article(result, 'role4-saved-extraction-trace-v1', 'pipeline')
        for record in normalized:
            if record.table != 'results':
                continue
            card = store.get_card(domain, pdf.stem, record.record_id, pdf_dir=pdf.parent)
            missing_links = []
            entity_names = {'device_id': 'Device', 'material_id': 'Material', 'measurement_id': 'Measurement',
                            'dataset_id': 'Dataset', 'experiment_id': 'Experiment', 'config_id': 'Configuration', 'task_id': 'Task'}
            for field, entity in entity_names.items():
                value = record.fields.get(field)
                if value and entity in schema.entities:
                    id_field = schema.entities[entity].id_field
                    if not any(getattr(r, id_field) == value for r in extraction.records.get(entity, [])):
                        missing_links.append({'field': field, 'value': value, 'stage': 'linking', 'reason': 'referenced_entity_absent'})
            diagnoses = []
            for issue in card['issues']:
                if issue['status'] != 'not_evaluable':
                    continue
                diagnoses.append(skipped_diagnostic(issue, record.record_id, bundle, linked, normalized_fields))
            rows.append({'record_id': record.record_id, 'metric': record.fields.get('metric_name'),
                         'adapter_context': context(linked[record.record_id]),
                         'sqlite_context': card['fields']['validation_context'],
                         'context_preserved': context(linked[record.record_id]) == card['fields']['validation_context'],
                         'normalization_status': card['fields']['normalization_status'],
                         'normalization_note': card['fields']['normalization_note'],
                         'input_numeric': {k: originals[record.record_id].get(k) for k in
                                           ('raw_value','raw_unit','metric_value','metric_unit')},
                         'illumination': card['fields'].get('illumination_normalization'),
                         'numeric': {k: card['fields'].get(k) for k in ('raw_value','raw_unit','metric_value','metric_unit','normalized_value','normalized_unit','numeric_preservation_reason')},
                         'missing_links': missing_links, 'skipped_rules': diagnoses})
        if csv_output is not None:
            from core.export import export_csv
            export_csv(store, domain, pdf.parent, [pdf], csv_output, review=export_review)
    if csv_output is not None:
        with (csv_output / "results.csv").open(encoding="utf-8-sig", newline="") as stream:
            exported = {r["result_id"]: r for r in csv.DictReader(stream)}
        rejected = {r["result_id"]: r for r in export_review if r["table"] == "results"}
        for row in rows:
            rid = row["record_id"]
            row["export"] = {"included": rid in exported,
                             "numeric": {k: exported[rid].get(k) for k in
                                         ("metric_value","metric_unit","normalized_value","normalized_unit")} if rid in exported else None,
                             "omission": rejected.get(rid)}
    return {'input_metadata': metadata, 'scope': 'saved_extraction_to_production_adapter_to_sqlite; not fresh CLI extraction',
            'domain': domain, 'publication_id': pdf.stem, 'pdf_sha256': hashlib.sha256(pdf.read_bytes()).hexdigest(),
            'source_policy': ('Archived Grounder outputs supplied; only verified sources retained on issues. Grounder is not rerun.' if grounding else 'No Grounder cache supplied; claimed provenance is unverified. No confirmed issue sources.'),
            'counts': {name: len(rows) for name, rows in extraction.records.items()},
            'outcomes': dict(Counter(i.check_name + ':' + i.status for i in issues)),
            'all_context_preserved': all(r['context_preserved'] for r in rows),
            'records': rows, 'issues': [asdict(i) for i in issues]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('domain', choices=['solar', 'rag'])
    parser.add_argument('--pdf', type=Path, required=True)
    parser.add_argument('--records', type=Path, required=True)
    parser.add_argument('--db', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--csv-output', type=Path)
    args = parser.parse_args()
    bundle = json.loads(args.records.read_text(encoding='utf-8-sig'))
    report = trace(args.domain, args.pdf, bundle, args.db, args.csv_output)
    report['records_sha256'] = hashlib.sha256(args.records.read_bytes()).hexdigest()
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k not in {'records', 'issues'}}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
