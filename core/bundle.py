"""Lossless role-3 bundle adapter. No gold data or guessed entity links are used."""
from copy import deepcopy
from collections import defaultdict
from decimal import Decimal
import hashlib
import json
import re
import pint
from core.normalize import normalize_record, unit_name, UNITS
from core.contracts import missing


def stable_id(prefix, value):
    return prefix + hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def measurement_conditions(row):
    conditions = {key: deepcopy(row[key]) for key in (
        'measurement_type', 'scan_direction', 'spectrum', 'light_intensity', 'intensity_unit',
        'scan_rate', 'mask_used', 'certified', 'temperature', 'stability_protocol', 'stress_conditions'
    ) if not missing(row.get(key))}
    kind = str(conditions.get('measurement_type', '')).casefold().replace('–', '-')
    conditions['measurement_type'] = {'j-v': 'J-V', 'mpp tracking': 'MPP tracking', 'eqe': 'EQE'}.get(kind, row.get('measurement_type'))
    spectrum = re.sub(r'\s+', '', str(conditions.get('spectrum', '')).casefold())
    if spectrum in {'am1.5g', 'simulatedam1.5g'}:
        conditions['spectrum'] = 'AM1.5G'
    for value_key, unit_key, target in [('light_intensity', 'intensity_unit', 'mW/cm^2')]:
        if value_key in conditions and unit_key in conditions:
            result = normalize_record({'metric': 'Pin', 'raw': {'value': conditions[value_key], 'unit': conditions[unit_key]}}, 'solar')
            if result['normalization_status'] == 'normalized':
                conditions[value_key] = result['normalized']['value']
                conditions[unit_key] = target
    rate = conditions.get('scan_rate')
    if isinstance(rate, str):
        match = re.fullmatch(r'\s*([0-9.]+)\s+(.+?)\s*', rate)
        if match:
            try:
                quantity = UNITS.Quantity(Decimal(match[1]), unit_name(match[2])).to('V/s')
                conditions['scan_rate'] = {'value': float(quantity.magnitude), 'unit': 'V/s'}
            except (ValueError, ArithmeticError, pint.PintError):
                # Preserve unparsed source strings; never use them as a numeric match.
                conditions['scan_rate'] = rate
    return conditions


def group_measurements(rows):
    """Return logical protocol groups; all original measurement instances survive.

    MPP members keep their device-specific notes/operating points. Protocol IDs
    must never replace measurement IDs in physical-check grouping keys.
    """
    buckets = defaultdict(list)
    issues = []
    for row in rows:
        c = measurement_conditions(row)
        kind = c.get('measurement_type')
        required = ['spectrum', 'light_intensity', 'intensity_unit', 'scan_rate', 'scan_direction'] if kind == 'J-V' else []
        uncertain = kind not in {'J-V', 'MPP tracking', 'EQE'} or any(missing(c.get(k)) for k in required)
        key = (row['publication_id'], kind, c.get('scan_direction'))
        if uncertain:
            key += (row['measurement_id'],)
            issues.append({'kind': 'measurement_needs_review', 'measurement_id': row['measurement_id'],
                           'reason': 'Недостаточно явных условий для безопасной группировки протокола.'})
        buckets[key].append((row, c))
    protocols, mapping = [], {}
    for members in buckets.values():
        fields = set().union(*(c.keys() for _, c in members))
        conflicts = [f for f in fields if len({json.dumps(c[f], sort_keys=True) for _, c in members if f in c}) > 1]
        groups = [[member] for member in members] if conflicts else [members]
        if conflicts:
            issues.append({'kind': 'measurement_conflict', 'measurement_ids': sorted(r['measurement_id'] for r, _ in members),
                           'fields': sorted(conflicts), 'reason': 'Условия конфликтуют; записи не объединены.'})
        for group in groups:
            ids = sorted(r['measurement_id'] for r, _ in group)
            conditions = {k: deepcopy(v) for _, c in group for k, v in c.items()}
            pub = group[0][0]['publication_id']
            pid = stable_id('protocol_', [pub, ids])
            mapping.update({(pub, mid): pid for mid in ids})
            protocols.append({'publication_id': pub, 'protocol_id': pid,
                              'measurement_ids': ids, 'conditions': conditions,
                              'condition_origins': {f: sorted(r['measurement_id'] for r, c in group if f in c) for f in conditions},
                              'members': [deepcopy(r) for r, _ in sorted(group, key=lambda x: x[0]['measurement_id'])]})
    return sorted(protocols, key=lambda p: (p['publication_id'], p['protocol_id'])), mapping, issues


def _identity(row):
    context = row.get('context') or {}
    return {key: context.get(key, row.get(key)) for key in (
        'device_id', 'material_id', 'measurement_id', 'statistic', 'result_origin', 'time_point',
        'time_unit', 'n_devices', 'spread_value', 'cited_publication_id')}


def deduplicate_results(rows):
    """Only identical table-cell extractions with equal scientific context collapse.

    Different source mentions remain separate; candidate is not a merge decision.
    """
    buckets = defaultdict(list)
    by_id = {(r['publication_id'], r['record_id']): r for r in rows}
    parent = {key: key for key in by_id}
    reasons = {}
    def root(key):
        while parent[key] != key:
            key = parent[key]
        return key
    cells = {}
    for row in rows:
        rid = (row['publication_id'], row['record_id'])
        prov = row.get('provenance') or {}
        blocks = sorted(set(prov.get('source_block_ids') or []))
        reliable_cell = len(blocks) == 1 and re.search(r'_r\d+c\d+$', blocks[0])
        if row['normalization_status'] == 'normalized' and reliable_cell:
            key = json.dumps([row['publication_id'], row['canonical_metric'], row['normalized'],
                              row.get('value_approximate'), blocks, _identity(row)], sort_keys=True)
            if key in cells:
                parent[root(rid)] = root(cells[key])
                reasons[rid] = 'same_table_cell_value_and_context'
            else:
                cells[key] = rid
    for row in rows:
        rid = (row['publication_id'], row['record_id'])
        target = (row['publication_id'], row.get('duplicate_of'))
        other = by_id.get(target)
        # Reject self/cyclic declarations and incomplete or conflicting identities.
        visited = {rid}
        cursor = target
        while cursor in by_id and cursor not in visited:
            visited.add(cursor)
            cursor = (cursor[0], by_id[cursor].get('duplicate_of'))
        cyclic = cursor in visited
        if (other and not cyclic and row['normalization_status'] == other['normalization_status'] == 'normalized'
            and row['canonical_metric'] == other['canonical_metric'] and row['normalized'] == other['normalized']
            and row.get('value_approximate') == other.get('value_approximate')
            and _identity(row) == _identity(other)
            and all(not missing(_identity(row)[k]) for k in ('device_id', 'measurement_id'))):
            parent[root(rid)] = root(target)
            reasons[rid] = 'validated_explicit_duplicate_of'
    for row in rows:
        buckets[root((row['publication_id'], row['record_id']))].append(row)
    canonical, aliases = [], []
    for representative, group in buckets.items():
        group = sorted(group, key=lambda r: ((r['publication_id'], r['record_id']) != representative, r['record_id']))
        primary = deepcopy(group[0])
        primary['mention_ids'] = [r['record_id'] for r in group]
        primary['mentions'] = deepcopy(group)
        primary['sources'] = []
        for mention in group:
            sources = mention.get('sources', []) or ([mention['source']] if mention.get('source') else [])
            for source in sources:
                entry = {**deepcopy(source), 'origin_record_id': mention['record_id']}
                if entry not in primary['sources']:
                    primary['sources'].append(entry)
        canonical.append(primary)
        for duplicate in group[1:]:
            aliases.append({'publication_id': duplicate['publication_id'], 'record_id': duplicate['record_id'],
                            'duplicate_of': primary['record_id'], 'reason': reasons.get((duplicate['publication_id'], duplicate['record_id']), 'same_table_cell_value_and_context')})
    candidates = []
    for i, a in enumerate(canonical):
        for b in canonical[i+1:]:
            if (a['publication_id'] != b['publication_id'] or a['normalization_status'] != 'normalized' or
                b['normalization_status'] != 'normalized' or a['canonical_metric'] != b['canonical_metric'] or
                a['normalized'] != b['normalized']):
                continue
            ia, ib = _identity(a), _identity(b)
            if any(not missing(ia[k]) and not missing(ib[k]) and ia[k] != ib[k] for k in ia):
                continue
            candidates.append({'publication_id': a['publication_id'], 'record_ids': sorted([a['record_id'], b['record_id']]),
                               'status': 'needs_review', 'reason': 'equal_value_is_not_proof_of_duplicate'})
    return sorted(canonical, key=lambda r: (r['publication_id'], r['record_id'])), aliases, candidates


def normalize_bundle(bundle):
    """Normalize a Solar entity bundle, preserving originals and unresolved links."""
    out = deepcopy(bundle)
    results = bundle.get('ResultMentions', bundle.get('Result', []))
    for table, id_key, records in [('Measurement', 'measurement_id', bundle.get('Measurement', [])),
                                   ('Result', 'result_id', results)]:
        seen = set()
        for row in records:
            key = (row.get('publication_id'), row.get(id_key, row.get('record_id')))
            if not all(isinstance(v, str) and v.strip() for v in key) or key in seen:
                raise ValueError(f'{table}: missing or duplicate identity {key}')
            seen.add(key)
    measurements = bundle.get('Measurement', [])
    protocols, mapping, issues = group_measurements(measurements)
    by_measurement = {(r['publication_id'], r['measurement_id']): r for r in measurements}
    by_device = {(r['publication_id'], r['device_id']): r for r in bundle.get('Device', [])}
    materials = {(r['publication_id'], r['material_id']) for r in bundle.get('Material', [])}
    rows = []
    for original in results:
        row = normalize_record(original, 'solar')
        pub = row['publication_id']
        ctx = row['context']
        # Resolve existing IDs only. Never select an entity from a numeric match.
        mid = row.get('measurement_id')
        if mid and (pub, mid) in by_measurement:
            measurement = by_measurement[(pub, mid)]
            conditions = measurement_conditions(measurement)
            row['protocol_id'] = mapping[(pub, mid)]
            ctx['protocol_id'] = row['protocol_id']
            row['measurement_evidence'] = deepcopy(measurement)
            for key, value in conditions.items():
                if key not in ctx or missing(ctx[key]):
                    ctx[key] = deepcopy(value)
                elif ctx[key] != value:
                    issues.append({'kind': 'context_conflict', 'record_id': row['record_id'], 'field': key})
            devices = measurement.get('device_id') or []
            devices = [devices] if isinstance(devices, str) else devices
            if row.get('device_id') and devices and row['device_id'] not in devices:
                issues.append({'kind': 'device_measurement_conflict', 'record_id': row['record_id']})
        for field, entities in [('measurement_id', by_measurement), ('device_id', by_device), ('material_id', materials)]:
            value = row.get(field)
            if not value:
                issues.append({'kind': 'missing_link', 'record_id': row['record_id'], 'field': field})
            elif (pub, value) not in entities:
                issues.append({'kind': 'dangling_link', 'record_id': row['record_id'], 'field': field, 'value': value})
        rows.append(row)
    canonical, aliases, candidates = deduplicate_results(rows)
    out['Result'] = canonical
    out['ResultMentions'] = rows
    out['MeasurementProtocol'] = protocols
    out['result_aliases'] = aliases
    out['duplicate_candidates'] = candidates
    out['integration_issues'] = issues
    out['normalization_summary'] = {
        'input_results': len(rows), 'canonical_results': len(canonical), 'collapsed_mentions': len(aliases),
        'technical_duplicates': sum(a['reason'] == 'same_table_cell_value_and_context' for a in aliases),
        'explicit_repeats': sum(a['reason'] == 'validated_explicit_duplicate_of' for a in aliases),
        'original_measurements': len(measurements), 'logical_protocols': len(protocols),
        'normalization_statuses': {s: sum(r['normalization_status'] == s for r in rows) for s in sorted({r['normalization_status'] for r in rows})}}
    return out


def main():
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    bundle = json.loads(args.input.read_text(encoding='utf-8-sig'))
    result = normalize_bundle(bundle)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result['normalization_summary'], ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
