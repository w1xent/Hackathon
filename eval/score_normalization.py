"""Audit normalization coverage and preservation; optional gold is evaluation-only."""
import argparse
from collections import Counter
from decimal import Decimal
import hashlib
import json
from pathlib import Path
from core.bundle import normalize_bundle
from core.normalize import UNITS, unit_name
from core.validate import validate_records


def audit(bundle, matched_pairs=None):
    output = normalize_bundle(bundle)  # No reference data is passed to normalization.
    validation = validate_records(output['ResultMentions'], 'solar')
    original_ids = {(r['publication_id'], r['result_id']) for r in bundle['Result']}
    result_ids = {(r['publication_id'], r['record_id']) for r in output['ResultMentions']}
    members = [m for group in output['MeasurementProtocol'] for m in group['members']]
    checks = {
        'all_result_mentions_preserved': original_ids == result_ids,
        'all_measurement_instances_preserved': sorted(members, key=lambda m: (m['publication_id'], m['measurement_id'])) ==
                                               sorted(bundle['Measurement'], key=lambda m: (m['publication_id'], m['measurement_id'])),
        'devices_unchanged': output.get('Device') == bundle.get('Device'),
        'materials_unchanged': output.get('Material') == bundle.get('Material'),
        'idempotent': normalize_bundle(output) == output,
    }
    details = []
    normalized = {(r['publication_id'], r['record_id']): r for r in output['ResultMentions']}
    for match in matched_pairs or []:
        prediction, gold = match['prediction'], match['gold']
        row = normalized[(prediction['publication_id'], prediction['result_id'])]
        entry = {'record_id': row['record_id'], 'gold_id': gold['result_id'], 'status': row['normalization_status']}
        if row['normalization_status'] == 'normalized':
            expected = UNITS.Quantity(Decimal(str(gold['metric_value'])), unit_name(gold['metric_unit'])).to(row['normalized_unit']).magnitude
            entry.update(expected=float(expected), actual=row['normalized_value'],
                         equal=Decimal(str(row['normalized_value'])) == expected)
        details.append(entry)
    eligible = [d for d in details if 'equal' in d]
    return {
        'dataset': 'provided_D001_records',
        'scope': 'Normalization coverage and value agreement on supplied alignments; not extraction precision/recall or grounding accuracy.',
        **output['normalization_summary'], 'preservation_checks': checks,
        'duplicate_candidate_pairs_needing_review': len(output['duplicate_candidates']),
        'integration_issues': dict(Counter(i['kind'] for i in output['integration_issues'])),
        'validation_outcomes': dict(Counter(i['rule_id'] + ':' + i['status'] for i in validation['issues'])),
        'evaluation_only': {'provided_pairs': len(details), 'comparable_normalized_pairs': len(eligible),
                            'equal_values': sum(d['equal'] for d in eligible),
                            'not_compared': len(details)-len(eligible), 'details': details},
    }


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--records',type=Path,required=True)
    parser.add_argument('--matched',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    report=audit(json.loads(args.records.read_text(encoding='utf-8-sig')),
                 json.loads(args.matched.read_text(encoding='utf-8-sig')) if args.matched else None)
    report['input_sha256']=hashlib.sha256(args.records.read_bytes()).hexdigest()
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='evaluation_only'},ensure_ascii=False,indent=2))
    print('Value agreement:',report['evaluation_only']['equal_values'],'/',report['evaluation_only']['comparable_normalized_pairs'])


if __name__=='__main__':
    main()
