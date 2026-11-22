from copy import deepcopy
import math
import pytest
from core.normalize import normalize_record


def record(metric, value, unit=None, **kwargs):
    return dict(metric=metric, raw=dict(value=value, unit=unit), **kwargs)


@pytest.mark.parametrize('metric,value,unit,expected,target', [
    ('Voc', 1000, 'mV', 1, 'V'), ('Jsc', 200, 'A/m^2', 20, 'mA/cm^2'),
    ('Pin', 1000, 'W/m²', 100, 'mW/cm^2'), ('FF', .78, 'fraction', 78, 'percent'),
    ('PCE', .2, 'fraction', 20, 'percent'), ('thickness', .5, 'um', 500, 'nm'),
    ('area', 100, 'mm^2', 1, 'cm^2'), ('time', 3600, 's', 1, 'hour'),
])
def test_pint(metric, value, unit, expected, target):
    original = record(metric, value, unit)
    before = deepcopy(original)
    result = normalize_record(original, 'solar')
    assert result['normalization_status'] == 'normalized'
    assert result['normalized'] == dict(value=pytest.approx(expected), unit=target)
    assert result['raw'] == original['raw']
    assert original == before
    assert result['normalized_value'] == pytest.approx(expected)


@pytest.mark.parametrize('metric,value,domain', [('FF', .78, 'solar'), ('PCE', 20, 'solar'), ('Recall@5', .8, 'rag')])
def test_scale_never_guessed(metric, value, domain):
    result = normalize_record(record(metric, value), domain)
    assert result['normalization_status'] == 'ambiguous'
    assert result['normalized']['value'] is None


def test_header_evidence_and_conflict():
    row = record('FF', .78, scale='fraction', scale_evidence=dict(kind='header', text='FF (fraction)'))
    assert normalize_record(row, 'solar')['normalized']['value'] == 78
    row['raw']['unit'] = '%'
    assert normalize_record(row, 'solar')['normalization_status'] == 'ambiguous'
    row['scale_evidence'] = {}
    row['raw']['unit'] = None
    assert normalize_record(row, 'solar')['normalization_status'] == 'ambiguous'


# «0.7 ± 0.1» больше не ошибка: значение и разброс разделяются (tests/test_spread_normalization.py).
@pytest.mark.parametrize('value', [True, math.inf, math.nan, '1–2', '1-2', {}, []])
def test_bad_numbers(value):
    assert normalize_record(record('FF', value, '%'), 'solar')['normalization_status'] == 'invalid'


@pytest.mark.parametrize('value', [None, ''])
def test_missing(value):
    assert normalize_record(record('FF', value, '%'), 'solar')['normalization_status'] == 'not_reported'


def test_zero_unknown_and_wrong_unit():
    assert normalize_record(record('FF', 0, '%'), 'solar')['normalized']['value'] == 0
    assert normalize_record(record('FF', 1, 'm'), 'solar')['normalization_status'] == 'invalid'
    assert normalize_record(record('Voc', 1, 'nonsense'), 'solar')['normalization_status'] == 'invalid'
    assert normalize_record(record('CustomScore', .5, '%'), 'rag')['normalization_status'] == 'unsupported'


def test_official_names_and_idempotence():
    row = dict(result_id='a', publication_id='p', metric_name='FF', metric_value=.78, metric_unit='fraction', aggregation='mean')
    out = normalize_record(row, 'solar')
    assert out['record_id'] == 'a'
    assert out['context']['statistic'] == 'mean'
    assert normalize_record(out, 'solar') == out


def test_rag_percent_and_time():
    assert normalize_record(record('Recall@5', 80, '%'), 'rag')['normalized']['value'] == .8
    assert normalize_record(record('latency', 2, 's'), 'rag')['normalized']['value'] == 2000


@pytest.mark.parametrize('unit', ["Cohen's κ", '3x', '1st'])
def test_unit_text_that_breaks_pint_tokenizer_is_not_fatal(unit):
    # pint разбирает единицу токенизатором Python; tokenize.TokenError/SyntaxError не должны ронять статью (RAG D012)
    from core.normalize import same_unit
    assert same_unit(unit, 'percent') is False
    result = normalize_record(record('PCE', 0.5, unit), 'solar')
    assert result['normalization_status'] != 'normalized'
    assert result['raw'] == {'value': 0.5, 'unit': unit}
