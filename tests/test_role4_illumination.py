from copy import deepcopy
import pytest
from core.compare import compare_records
from core.normalize import normalize_illumination
from core.validate import validate_records
from eval.score_validation import solar_fixture, score_cases, synthetic_cases


def comparable():
    row = solar_fixture()[0]
    row['context'].update(material_class='perovskite', device_type='single_junction', active_area=1,
                          area_unit='cm^2', area_definition='masked')
    return row


@pytest.mark.parametrize('value,unit,ok,reason', [
    (1000, 'W/m²', True, None), (100, 'mW/cm²', True, None),
    (100, 'W/m²', False, 'different_context'),
    (100, None, False, 'missing_context'), (None, 'W/m²', False, 'missing_context'),
    (100, 'lux', False, 'unsupported_intensity_unit'), (100, 'banana', False, 'unsupported_intensity_unit'),
    ('?', 'W/m²', False, 'invalid_intensity_value'), (0, 'mW/cm²', False, 'nonpositive_intensity'),
])
def test_compare_illumination(value, unit, ok, reason):
    left, right = comparable(), comparable()
    right['context'].update(light_intensity=value, intensity_unit=unit)
    before = deepcopy(right)
    result = compare_records(left, right, 'solar')
    assert result['comparable'] is ok
    assert right == before
    assert result['illumination']['right']['raw'] == {'value': value, 'unit': unit}
    if reason:
        assert any(r['reason'] == reason for r in result['reasons'])


def test_both_unknown_units_name_missing_field():
    row = comparable()
    row['context'].pop('intensity_unit')
    result = compare_records(row, row, 'solar')
    assert not result['comparable']
    assert {(r['side'], r['field']) for r in result['reasons']} == {('left', 'intensity_unit'), ('right', 'intensity_unit')}


def issues(rows, rule):
    return [i for i in validate_records(rows, 'solar')['issues'] if i['rule_id'] == rule]


@pytest.mark.parametrize('value,unit,violation', [(1000, 'W/m2', True), (100, 'W/m2', False)])
@pytest.mark.parametrize('rule', ['solar.champion_mean', 'contradiction'])
def test_domain_context_uses_physical_intensity(value, unit, violation, rule):
    first = solar_fixture()[4]
    second = deepcopy(first)
    second['record_id'] = 'second'
    second['raw']['value'] = 16
    second['context'].update(light_intensity=value, intensity_unit=unit)
    if rule == 'solar.champion_mean':
        second['context']['statistic'] = 'mean'
    result = issues([first, second], rule)
    assert any(i['status'] == 'violation' for i in result) is violation
    assert set(result[0]['record_ids']) == {first['record_id'], 'second'}


def test_pce_equivalent_units_and_explicit_unknown_power():
    rows = solar_fixture()[:5]
    rows = [r for r in rows if r['metric'] != 'Pin']
    rows[0]['context'].update(light_intensity=1000, intensity_unit='W/m2')
    assert not issues(rows, 'solar.pce_consistency')
    for row in rows:
        row['context'].pop('intensity_unit')
        row['context']['light_intensity'] = 100
    skipped, = issues(rows, 'solar.pce_consistency')
    assert skipped['status'] == 'not_evaluable'
    assert skipped['details']['missing_inputs'] == ['Pin']
    assert all(x['missing_fields'] == ['intensity_unit'] for x in skipped['details']['illumination'])


def test_eval_skipped_expected_violation_is_explained_false_negative():
    case = deepcopy(synthetic_cases()[1])
    case['records'][2]['raw']['unit'] = None
    result = score_cases([case])
    assert result['fn'] == 1 and result['tp'] == 0
    miss, = result['cases'][0]['false_negatives']
    assert miss['publication_id'] == 'SYNTH-SOLAR' and miss['reason'] == 'not_evaluable'
    assert miss['diagnostics'][0]['details']['reason'] == 'incompatible_units'
    rule = next(r for r in result['per_rule'] if r['rule_id'] == 'solar.pce_consistency')
    assert rule['fn'] == 1 and rule['not_evaluable'] == 1
    assert result['by_case_kind']['synthetic_injection']['fn'] == 1


def test_eval_false_positive_has_article_records_and_reason():
    case = deepcopy(synthetic_cases()[1])
    case['expected'] = []
    result = score_cases([case])
    issue, = result['cases'][0]['false_positives']
    assert issue['publication_id'] == 'SYNTH-SOLAR'
    assert issue['record_ids'] and issue['message'] and issue['details']['expected_pce']
    assert result['clean_case_false_positive_rate'] == 1


def test_adapter_keeps_numeric_witness_through_sqlite(tmp_path):
    from core import adapter
    from core.contracts import Article, ArticleResult, Decision, Document, Page, Record, Review
    from core.store import Store
    pdf = tmp_path / 'D001.pdf'
    pdf.write_bytes(b'fixture')
    document = Document(Article('solar', pdf), (Page(1, 100, 100),), ())
    rows = (Record('results', 'Voc', dict(metric_name='Voc', raw_value='1,322', raw_unit='mV',
                                        metric_value=1322, metric_unit='mV')),)
    normalized = adapter._normalize(document, rows)
    assert normalized[0].fields['metric_value'] == 1.322
    assert adapter._normalize(document, normalized) == normalized
    assert not any(i.check_name == 'normalization.ambiguous' for i in adapter._validate(document, normalized))
    with Store(tmp_path / 'trace.sqlite') as store:
        store.replace_article(ArticleResult(document, Decision(True), Review(normalized)), 'fixture', 'pipeline')
        card = store.get_card('solar', 'D001', 'Voc')
        assert card['fields']['raw_value'] == '1,322'
        assert card['fields']['normalization_input'] == {'metric_value': 1322, 'metric_unit': 'mV'}
        assert card['fields']['normalized_value'] == 1.322


def test_trace_saved_extraction_does_not_trust_verified_claim(tmp_path):
    import pymupdf
    from eval.trace_validation import trace
    pdf = tmp_path / 'D001.pdf'
    with pymupdf.open() as document:
        document.new_page().insert_text((30, 30), 'PCE 101%')
        document.save(pdf)
    bundle = {'Result': [dict(publication_id='D001', result_id='r1', metric_name='PCE', raw_value='101', raw_unit='%',
                              provenance={'grounding_status': 'verified', 'source_page': 1, 'source_fragment': 'PCE 101%'})]}
    report = trace('solar', pdf, bundle, tmp_path / 'trace.sqlite')
    assert report['all_context_preserved']
    assert any(i['check_name'] == 'solar.scale' and i['record_ids'] == ('r1',) for i in report['issues'])
    assert all(not i['sources'] for i in report['issues'])


def test_partial_domain_context_does_not_inherit_strict_ui_contract():
    rows = [r for r in solar_fixture()[:5] if r['metric'] != 'Pin']
    rows[0]['context'].pop('intensity_unit')
    assert not issues(rows, 'solar.pce_consistency')
    first, second = deepcopy(rows[-1]), deepcopy(rows[-1])
    second['record_id'] = 'mean'
    second['context']['statistic'] = 'mean'
    second['context'].pop('intensity_unit')
    second['raw']['value'] = 16
    found, = issues([first, second], 'solar.champion_mean')
    assert found['status'] == 'violation'
    assert 'intensity_unit' in found['details']['unverified_context']
