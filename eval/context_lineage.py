"""Locate missing validation context in a saved response, adapter, or SQLite.

No field is populated here; a missing source field is not proof of absence in PDF.
"""
from core.contracts import ALIASES, missing

OWNERS = {
    'device_id': ('Result', None), 'measurement_id': ('Result', None),
    'material_id': ('Result', None), 'statistic': ('Result', None),
    'configuration_id': ('Result', None), 'experiment_id': ('Result', None),
    'task_id': ('Result', None), 'dataset_id': ('Result', None),
    'metric_variant': ('Result', None), 'query_set_id': ('Result', None),
    'relevance_definition': ('Result', None), 'k': ('Result', None),
    'dataset_version': ('Dataset', 'dataset_id'), 'dataset_split': ('Dataset', 'dataset_id'),
    'task_type': ('Task', 'task_id'), 'protocol_id': ('Experiment', 'experiment_id'),
    'tokenizer': ('Configuration', 'config_id'),
    **{name: ('Measurement', 'measurement_id') for name in (
        'light_intensity', 'intensity_unit', 'scan_direction', 'spectrum', 'temperature',
        'measurement_type', 'scan_rate', 'certified')},
}


def field_lineage(field, response, bundle, linked, stored):
    column = ALIASES.get(field, field)
    entity, reference = OWNERS.get(field, ('Result', None))
    evidence = (response.get('provenance') or {}).get('validation') or {}
    value = response.get(column)
    owner = 'Result.' + column
    link_status = None
    if missing(value) and not missing(evidence.get(column)):
        value, owner = evidence[column], 'Result.provenance.validation.' + column
    if missing(value) and reference:
        target = response.get(reference)
        candidates = [r for r in bundle.get(entity, []) if target and r.get(reference) == target]
        if not target:
            link_status = 'missing_reference_in_response'
        elif not candidates:
            link_status = 'referenced_entity_absent'
        elif len(candidates) == 1:
            value, owner = candidates[0].get(column), entity + '.' + column
            if missing(value):
                value = ((candidates[0].get('provenance') or {}).get('validation') or {}).get(column)
    after = linked.get(field)
    final = stored.get(field)
    if not missing(final):
        stage, reason = 'preserved', 'available_in_sqlite'
    elif not missing(after):
        stage, reason = 'normalization_or_storage', 'lost_after_adapter'
    elif not missing(value):
        stage, reason = 'adapter', 'source_field_not_forwarded'
    elif link_status:
        stage, reason = 'linking', link_status
    else:
        stage, reason = 'model_response', 'field_absent_in_supplied_response'
    return dict(field=field, source=owner, source_value=value, adapter_value=after,
                sqlite_value=final, stage=stage, reason=reason)


def skipped_diagnostic(issue, record_id, bundle, linked, stored):
    detail = issue['details']
    originals = {r['result_id']: r for r in bundle.get('Result', [])}
    fields = detail.get('missing_context', [])
    lineage = [dict(record_id=record_id, **field_lineage(field, originals[record_id], bundle,
                      linked[record_id]['context'], stored[record_id]['validation_context'])) for field in fields]
    for rid in detail.get('normalization', {}):
        row = originals[rid]
        evidence = (row.get('provenance') or {}).get('validation') or {}
        lineage.append(dict(record_id=rid, field='raw_value/raw_unit/scale_evidence', stage='normalization',
                            reason=stored[rid]['normalization_note'],
                            source_value={k: row.get(k) for k in ('metric_name','raw_value','raw_unit')},
                            source_evidence=evidence))
    if issue['check_name'].startswith('normalization.'):
        lineage.append(dict(record_id=record_id, field='raw_value/raw_unit/metric_definition/scale',
                            stage='normalization', reason=stored[record_id]['normalization_note'],
                            source_value={k: originals[record_id].get(k) for k in ('metric_name','raw_value','raw_unit')},
                            numeric_preservation_reason=stored[record_id].get('numeric_preservation_reason')))
    for name in detail.get('missing_inputs', []):
        from core.rules import canonical_metric_name
        candidates = [r['result_id'] for r in originals.values()
                      if canonical_metric_name(r.get('metric_name'), 'solar') == name]
        lineage.append(dict(field=name, stage='linking' if candidates else 'model_response',
                            reason='not_in_compatible_measurement_group' if candidates else 'metric_absent_in_response',
                            candidate_record_ids=candidates))
        if name == 'Pin':
            lineage.extend(dict(record_id=record_id, **field_lineage(field, originals[record_id], bundle,
                              linked[record_id]['context'], stored[record_id]['validation_context']))
                           for field in ('light_intensity','intensity_unit'))
    if not lineage:
        lineage.append(dict(field=None, stage='rule_applicability',
                            reason=detail.get('reason') or issue['description']))
    return dict(rule_id=issue['check_name'], reason=detail.get('reason') or issue['description'],
                missing_context=fields, missing_inputs=detail.get('missing_inputs', []),
                field_lineage=lineage, message=issue['description'])
