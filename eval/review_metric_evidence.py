"""Apply a separately reviewed PDF definition without changing source status.

This is an explicit annotation replay, not automatic extraction or a gold fix.
"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path


def apply_review(bundle, pdf, review):
    if hashlib.sha256(pdf.read_bytes()).hexdigest() != review['pdf_sha256']:
        raise ValueError('Review belongs to another PDF')
    output = deepcopy(bundle)
    rows = output.get('records', output)['Result']
    index = {r['result_id']: r for r in rows}
    for expected in review['records']:
        row = index[expected['result_id']]
        if any(row.get(key) != value for key, value in expected.items()):
            raise ValueError('Reviewed record changed: ' + expected['result_id'])
        provenance = row.setdefault('provenance', {})
        provenance['validation'] = {**provenance.get('validation', {}), **review['evidence']}
    output['manual_metric_review'] = {k: review[k] for k in ('pdf_sha256', 'definition_page', 'table_page', 'note')}
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('records', 'pdf', 'review', 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    args = parser.parse_args()
    if args.output.resolve() in {args.records.resolve(), args.pdf.resolve(), args.review.resolve()}:
        parser.error('Output must be a new file')
    result = apply_review(json.loads(args.records.read_text()), args.pdf, json.loads(args.review.read_text()))
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    main()
