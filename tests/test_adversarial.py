"""Additional independent boundary and metamorphic checks (no organizer data)."""
from copy import deepcopy
from decimal import Decimal
import random
import pytest
from core.compare import compare_records
from core.validate import validate_records
from eval.score_validation import solar_fixture, rag_fixture


def failures(rows, domain, rule):
    return [i for i in validate_records(rows, domain)['issues']
            if i['rule_id'] == rule and i['status'] == 'violation']


@pytest.mark.parametrize('ff', [29, 57, 58, 75, 89])
@pytest.mark.parametrize('factor', ['0.97', '1.03'])
def test_pce_boundary_independent_of_ff_unit(ff, factor):
    rows = solar_fixture()[:5]
    for row in rows:
        if row['metric'] == 'FF':
            row['raw'] = dict(value=ff / 100, unit='fraction')
        if row['metric'] == 'PCE':
            row['raw']['value'] = float(Decimal(ff) / 5 * Decimal(factor))
    assert not failures(rows, 'solar', 'solar.pce_consistency')


@pytest.mark.parametrize('seed', range(20))
def test_pce_equivalent_units_and_row_permutations(seed):
    rng = random.Random(seed)
    rows = solar_fixture()[:5]
    voc, jsc, ff = rng.randint(500, 1500), rng.randint(10, 30), rng.randint(30, 90)
    values = {'Voc': (voc, 'mV'), 'Jsc': (jsc * 10, 'A/m^2'),
              'FF': (ff / 100, 'fraction'), 'Pin': (1000, 'W/m^2'),
              'PCE': (voc / 1000 * jsc * ff / 100, '%')}
    for row in rows:
        value, unit = values[row['metric']]
        row['raw'] = dict(value=value, unit=unit)
    rng.shuffle(rows)
    assert not failures(rows, 'solar', 'solar.pce_consistency')
    for row in rows:
        if row['metric'] == 'Jsc':
            row['raw']['value'] *= 2
    assert len(failures(rows, 'solar', 'solar.pce_consistency')) == 1


@pytest.mark.parametrize('seed', range(10))
def test_recall_percent_fraction_order_invariance(seed):
    rng = random.Random(seed)
    rows = []
    for k in range(1, 11):
        row = deepcopy(rag_fixture()[0])
        row.update(record_id=f'r{k}', metric=f'Recall@{k}')
        row['raw'] = dict(value=k * 10 if k % 2 else k / 10, unit='%' if k % 2 else 'fraction')
        rows.append(row)
    rng.shuffle(rows)
    assert not failures(rows, 'rag', 'rag.recall_monotonicity')


def test_rag_equal_scores_different_scales_are_not_contradictions():
    a = rag_fixture()[0]
    a['raw'] = dict(value=0.29, unit='fraction')
    b = deepcopy(a)
    b['record_id'] = 'same-value-percent'
    b['raw'] = dict(value=29, unit='%')
    assert not failures([a, b], 'rag', 'contradiction')


@pytest.mark.parametrize('missing_key', ['device_id', 'measurement_id'])
def test_solar_missing_conditions_never_invents_violation(missing_key):
    rows = solar_fixture()[:5]
    rows[1]['raw']['value'] = 200
    for row in rows:
        row['context'].pop(missing_key)
    assert not failures(rows, 'solar', 'solar.pce_consistency')


@pytest.mark.parametrize('missing_key', ['scan_direction', 'statistic'])
def test_solar_unstated_kind_or_direction_still_checked_when_unambiguous(missing_key):
    # Один прибор и одно измерение связывают входы однозначно: отсутствие типа значения
    # или направления (одинаковое у всех входов) не отключает проверку.
    rows = solar_fixture()[:5]
    rows[1]['raw']['value'] = 200
    for row in rows:
        row['context'].pop(missing_key)
    assert failures(rows, 'solar', 'solar.pce_consistency')


@pytest.mark.parametrize('ff_unit', ['%', 'fraction'])
def test_zero_ff_is_not_divided_by(ff_unit):
    rows = solar_fixture()[:5]
    rows[2]['raw'] = dict(value=0, unit=ff_unit)
    report = validate_records(rows, 'solar')
    assert any(i['rule_id'] == 'solar.pce_consistency' and i['status'] == 'not_evaluable' for i in report['issues'])


def test_sources_stay_with_duplicate_champion_records():
    rows = solar_fixture()
    # Mean above champion, but consistent with its own FF.
    next(r for r in rows if r['record_id'] == 'mean')['raw']['value'] = 16
    next(r for r in rows if r['record_id'] == 'mean-FF')['raw']['value'] = 80
    duplicate = deepcopy(next(r for r in rows if r['record_id'] == 'PCE'))
    duplicate['record_id'] = 'champion-second-source'
    duplicate['source'] = dict(source_page=3, source_fragment='PCE 15%', grounding_status='confirmed')
    rows.append(duplicate)
    issue = failures(rows, 'solar', 'solar.champion_mean')[0]
    assert duplicate['record_id'] in issue['record_ids']
    assert any(s['record_id'] == duplicate['record_id'] for s in issue['sources'])


@pytest.mark.parametrize('field', ['protocol_id', 'dataset_id', 'metric_variant', 'dataset_version'])
def test_comparability_symmetric(field):
    a = rag_fixture()[0]
    b = deepcopy(a)
    b['context'][field] = 'other'
    assert not compare_records(a, b, 'rag')['comparable']
    assert not compare_records(b, a, 'rag')['comparable']
