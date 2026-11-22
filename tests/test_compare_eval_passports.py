from copy import deepcopy
from pathlib import Path
import pytest
from core.compare import compare_records
from core.passports import generate_passport
from eval.score_validation import rag_fixture, solar_fixture, synthetic_cases, score_cases


def test_rag_k_protocol_scale():
    a = rag_fixture()[0]
    b = deepcopy(a)
    b['record_id'] = 'another'
    assert compare_records(a, b, 'rag')['comparable']
    b['raw'] = dict(value=50, unit='%')
    assert compare_records(a, b, 'rag')['comparable']
    b['context']['protocol_id'] = 'other'
    assert any(r['field'] == 'protocol_id' for r in compare_records(a, b, 'rag')['reasons'])
    b = rag_fixture()[1]
    assert any(r['field'] == 'k' for r in compare_records(a, b, 'rag')['reasons'])
    b = deepcopy(a)
    b['raw']['unit'] = None
    assert not compare_records(a, b, 'rag')['comparable']


def test_missing_on_both_sides_not_equal():
    a = rag_fixture()[0]
    a['context'].pop('protocol_id')
    assert not compare_records(a, a, 'rag')['comparable']


def test_solar_area_and_scan():
    a = solar_fixture()[0]
    a['context'].update(material_class='perovskite', device_type='single_junction', active_area=1,
                        area_unit='cm^2', area_definition='masked')
    b = deepcopy(a)
    b['context'].update(active_area=100, area_unit='mm^2')
    assert compare_records(a, b, 'solar')['comparable']
    b['context']['scan_direction'] = 'forward'
    assert not compare_records(a, b, 'solar')['comparable']
    b = deepcopy(a)
    b['context']['active_area'] = 1.1
    assert not compare_records(a, b, 'solar')['comparable']
    b = deepcopy(a)
    b['context']['light_intensity'] = 90
    assert not compare_records(b, b, 'solar')['comparable']


def test_evaluation_exact_record_matching():
    cases = synthetic_cases()[1:2]
    cases[0]['expected'][0]['record_ids'] = ['wrong']
    result = score_cases(cases)
    assert (result['tp'], result['fp'], result['fn']) == (0, 1, 1)
    assert result['precision'] == result['recall'] == 0
    assert result['clean_case_false_positive_rate'] is None
    assert score_cases([])['precision'] is None


@pytest.mark.parametrize('domain', ['solar', 'rag'])
def test_generated_passport_is_current(domain):
    expected = Path(__file__).parents[1] / 'docs' / f'fields_{domain}.md'
    assert expected.read_text(encoding='utf-8') == generate_passport(domain)


def test_cross_publication_ids_are_not_global():
    a = rag_fixture()[0]
    b = deepcopy(a)
    b['publication_id'] = 'other-paper'
    assert not compare_records(a, b, 'rag')['comparable']


def test_invalid_bounds_and_area_not_comparable():
    a = rag_fixture()[0]
    a['raw']['value'] = 2
    assert not compare_records(a, a, 'rag')['comparable']
    a = solar_fixture()[0]
    a['context'].update(material_class='perovskite', device_type='single_junction', active_area=float('inf'),
                        area_unit='cm^2', area_definition='masked')
    assert not compare_records(a, a, 'solar')['comparable']


def test_passport_merges_fields_from_yaml_contract():
    text = generate_passport('rag', {'fields': {'custom_latency': {'type': 'number', 'purpose': 'Custom time', 'unit': 's'}}})
    assert '| custom_latency | number | Custom time | s |' in text
    assert '| Recall |' in text
    with pytest.raises(ValueError, match='fields mapping'):
        generate_passport('rag', {'unexpected': []})


def test_rag_comparison_preserves_aggregation():
    a = dict(publication_id='D1', metric='Recall@5', value=.8, unit='fraction',
             task_id='T', dataset_id='D', dataset_version='v1', dataset_split='test',
             protocol_id='P', metric_variant='document', metric_direction='higher', aggregation='mean')
    assert compare_records(a, dict(a), 'rag')['comparable']
    for aggregation in ('median', None):
        result = compare_records(a, dict(a, aggregation=aggregation), 'rag')
        assert not result['comparable']
        assert any(r['field'] == 'statistic' for r in result['reasons'])
