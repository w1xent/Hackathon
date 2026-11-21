"""Offline acceptance replay; no LLM requests, no gold used for normalization."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from core.rules import resolved_metric_base
from eval.review_metric_evidence import apply_review
from eval.score_extraction import score_solar, result_quantity
from eval.trace_validation import trace


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def csv_rows(path, publication=None):
    with path.open(encoding='utf-8-sig') as stream:
        return [r for r in csv.DictReader(stream) if publication is None or r['publication_id'] == publication]


def run(downloads, diagnostics, rag_d021, output):
    output.mkdir(parents=True, exist_ok=True)
    summary = {'scope': 'Offline saved-response replay, not fresh PDF extraction. Gold used only AFTER CSV export.',
               'runs': {}}
    inputs = [('solar-D001', 'solar', downloads/'D001.pdf', read(downloads/'records.json')),
              ('solar-D021', 'solar', downloads/'D021.pdf', read(diagnostics/'solar-D021/records.json')),
              ('rag-D020', 'rag', diagnostics/'rag-D020/D020.pdf', read(diagnostics/'rag-D020/records.json')),
              ('rag-D021', 'rag', rag_d021/'D021.pdf', read(rag_d021/'records.json'))]
    review = read(Path(__file__).parent/'cases/rag_d021_metric_review.json')
    inputs.append(('rag-D021-reviewed', 'rag', rag_d021/'D021.pdf', apply_review(inputs[-1][3], rag_d021/'D021.pdf', review)))
    for label, domain, pdf, bundle in inputs:
        report = trace(domain, pdf, bundle, output/(label+'.sqlite'), output/(label+'-csv'))
        (output/(label+'-trace.json')).write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
        exported = csv_rows(output/(label+'-csv/results.csv'))
        stages = Counter(f['stage'] for r in report['records'] for d in r['skipped_rules'] for f in d['field_lineage'])
        summary['runs'][label] = dict(counts=report['counts'], outcomes=report['outcomes'],
            all_context_preserved=report['all_context_preserved'], missing_field_stages=dict(stages),
            csv_rows=len(exported), csv_missing_metric_value=sum(r['metric_value']=='' for r in exported),
            csv_normalized=sum(r['normalized_value']!='' for r in exported),
            normalization_status=dict(Counter(r['normalization_status'] for r in report['records'])))
    before = csv_rows(rag_d021/'csv/results.csv')
    summary['rag_D021_before'] = dict(csv_rows=len(before), csv_missing_metric_value=sum(r['metric_value']=='' for r in before))
    # Raw archives contain only Recall and undefined Evaluation score/Precision/
    # Grounded in Context/Retrieval Relevance. No newly added unconditional alias
    # appears. Keep source review separate from dictionary-only effects.
    summary['dictionary_only'] = {}
    new_aliases = {'f1score', 'meanreciprocalrank', 'normalizeddiscountedcumulativegain'}
    from core.rules import metric_key, metric_parts
    for label, domain, _, bundle in inputs:
        if domain != 'rag' or label.endswith('reviewed'):
            continue
        rows = bundle.get('records', bundle)['Result']
        names = sorted({r['metric_name'] for r in rows})
        affected = [r['result_id'] for r in rows if metric_key(metric_parts({'metric':r['metric_name']})[0]) in new_aliases]
        summary['dictionary_only'][label] = dict(names=names, unconditional_alias_affected_ids=affected,
            resolved_without_extra_evidence={name:resolved_metric_base(name.split('@')[0], 'rag') for name in names},
            note='No unreviewed generic score is renamed Accuracy. Alias behavior covered by independent tests.')
    # Three supplied gold tables cover multiple publications. Restrict to D001;
    # unavailable gold tables cannot support complete entity/link accuracy.
    tables = {'Result':'results', 'Device':'devices', 'Measurement':'measurements'}
    gold = {name:csv_rows(downloads/(table+'.csv'), 'D001') for name,table in tables.items()}
    raw = inputs[0][3]
    prediction = {name:raw[name] for name in tables}
    exported = {name:csv_rows(output/('solar-D001-csv/'+table+'.csv'), 'D001') for name,table in tables.items()}
    summary['solar_D001_gold'] = {'scope':'Partial gold: Result, Device, Measurement only; material/layer/provenance accuracy not claimed.'}
    for label, records in [('before', prediction), ('csv_after', exported)]:
        scored = score_solar(records, gold)
        (output/('solar-D001-gold-'+label+'.json')).write_text(json.dumps(scored,ensure_ascii=False,indent=2)+'\n')
        summary['solar_D001_gold'][label] = {k:scored['metrics'][k] for k in ('result_detection','numeric_accuracy','confirmed_duplicates','probable_duplicates')}
    # Also hold the colleague's original alignment fixed: this isolates number
    # preservation from changes in automatic alignment caused by CSV metadata.
    fixed = []
    by_id = {r['result_id']:r for r in exported['Result']}
    gold_ids = {r['result_id']:r for r in gold['Result']}
    for pair in read(downloads/'matched_records.json'):
        pid, gid = pair['prediction']['result_id'], pair['gold']['result_id']
        actual, expected = by_id.get(pid), gold_ids.get(gid)
        a, b = result_quantity(actual) if actual else None, result_quantity(expected) if expected else None
        matches = a is not None and b is not None and a[0]==b[0] and abs(a[1]-b[1]) <= 1e-9
        fixed.append(dict(prediction_id=pid,gold_id=gid,actual=a,expected=b,matches=matches))
    (output/'solar-D001-fixed-alignment.json').write_text(json.dumps(fixed,ensure_ascii=False,indent=2,default=str)+'\n')
    summary['solar_D001_gold']['fixed_supplied_alignment'] = dict(pairs=len(fixed),matching_numbers=sum(r['matches'] for r in fixed),
        note='Supplied alignment, not new identity validation; 1e-9 arithmetic equality, not a domain tolerance.')
    (output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('downloads','diagnostics','rag-d021','output'):
        parser.add_argument('--'+name, required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.downloads,args.diagnostics,args.rag_d021,args.output),ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
