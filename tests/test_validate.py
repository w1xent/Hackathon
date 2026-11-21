from copy import deepcopy
import pytest
from core.validate import validate_records
from eval.score_validation import solar_fixture, rag_fixture, synthetic_cases, score_cases


def violations(rows, domain, rule=None):
    issues = validate_records(rows, domain)['issues']
    return [i for i in issues if i['status'] == 'violation' and (rule is None or i['rule_id'] == rule)]


def find(rows, name):
    return next(r for r in rows if r['record_id'] == name)


def test_clean_and_injections():
    report = score_cases(synthetic_cases())
    assert (report['tp'], report['fp'], report['fn']) == (3, 0, 0)
    assert report['precision'] == report['recall'] == 1
    assert report['clean_case_false_positive_rate'] == 0
    assert all(c['not_evaluable'] == 0 for c in report['cases'])


@pytest.mark.parametrize('pce,bad', [(15.45, False), (14.55, False), (15.45001, True), (14.54999, True)])
def test_pce_relative_boundary(pce, bad):
    rows = solar_fixture()
    find(rows, 'PCE')['raw']['value'] = pce
    assert bool(violations(rows, 'solar', 'solar.pce_consistency')) == bad


def test_pce_missing_and_different_measurement():
    rows = solar_fixture()
    find(rows, 'Jsc')['context']['measurement_id'] = 'other'
    report = validate_records(rows, 'solar')
    assert not violations(rows, 'solar', 'solar.pce_consistency')
    assert any(i['status'] == 'not_evaluable' and i['details'].get('missing_inputs') for i in report['issues'])


def test_ambiguous_ff_no_formula_violation():
    rows = solar_fixture()
    find(rows, 'FF')['raw'] = dict(value=.75, unit=None)
    report = validate_records(rows, 'solar')
    assert any(i['rule_id'] == 'normalization.ambiguous' for i in report['issues'])
    assert not violations(rows, 'solar', 'solar.pce_consistency')


def test_champion_mean_same_batch_only():
    rows = solar_fixture()
    find(rows, 'mean')['raw']['value'] = 16
    assert violations(rows, 'solar', 'solar.champion_mean')
    find(rows, 'mean')['context']['batch_id'] = 'different'
    assert not violations(rows, 'solar', 'solar.champion_mean')


def test_confirmed_sources_only_and_no_mutation():
    rows = solar_fixture()
    find(rows, 'Jsc')['raw']['value'] = 30
    find(rows, 'Jsc')['sources'] = [
        dict(source_page=1, source_fragment='Jsc 30', grounding_status='confirmed'),
        dict(source_page=2, source_fragment='not checked', grounding_status='needs_review'),
        dict(source_page=0, source_fragment='bad page', grounding_status='confirmed'),
    ]
    before = deepcopy(rows)
    report = validate_records(rows, 'solar')
    issue = next(i for i in report['issues'] if i['rule_id'] == 'solar.pce_consistency')
    assert len(issue['sources']) == 1
    assert issue['sources'][0]['record_id'] == 'Jsc'
    assert issue['check_name'] == issue['rule_id']
    assert issue['description'] == issue['message']
    assert rows == before
    assert report == validate_records(rows, 'solar')


def test_contradiction_preserves_both():
    rows = solar_fixture()
    second = deepcopy(find(rows, 'PCE'))
    second['record_id'] = 'PCE-second'
    second['raw']['value'] = 3.85
    rows.append(second)
    report = validate_records(rows, 'solar')
    assert len(report['records']) == len(rows)
    issue = next(i for i in report['issues'] if i['rule_id'] == 'contradiction')
    assert issue['record_ids'] == ['PCE', 'PCE-second']
    # Противоречие не подавляет проверку: каждое значение PCE сверяется с однозначными
    # Voc, Jsc, FF, Pin; согласованное 15 % замечания не получает.
    pce = violations(rows, 'solar', 'solar.pce_consistency')
    assert [i['record_ids'] for i in pce] == [['FF', 'Jsc', 'PCE-second', 'Pin', 'Voc']]
    assert pce[0]['details']['conflicting_input'] == 'PCE'


def test_repeat_equal_value_does_not_block_formula():
    rows = solar_fixture()
    second = deepcopy(find(rows, 'PCE'))
    second.update(record_id='repeat', duplicate_of='PCE')
    rows.append(second)
    assert validate_records(rows, 'solar')['issues'] == []


@pytest.mark.parametrize('k,ablation,bad', [(None, False, True), (0, False, True), (0, True, False), (-1, False, True), (2.5, False, True), (True, False, True), (5, False, False)])
def test_k(k, ablation, bad):
    row = rag_fixture()[0]
    row['metric'] = 'Recall@k'
    row['context'].update(k=k, no_retrieval_ablation=ablation)
    assert bool(violations([row], 'rag', 'rag.k')) == bad


def test_suffix_k_conflict():
    row = rag_fixture()[0]
    row['context']['k'] = 10
    assert violations([row], 'rag', 'rag.k')


@pytest.mark.parametrize('field', ['protocol_id', 'configuration_id', 'experiment_id', 'query_set_id', 'relevance_definition', 'dataset_id'])
def test_recall_never_mixes_context(field):
    rows = rag_fixture()[:2]
    rows[0]['raw']['value'] = .9
    rows[0]['context'][field] = 'different'
    assert not violations(rows, 'rag', 'rag.recall_monotonicity')
    rows[0]['context'].pop(field)
    assert not violations(rows, 'rag', 'rag.recall_monotonicity')


@pytest.mark.parametrize('unit,tokenizer', [('word', 'tokenizer-v1'), ('token', 'other'), ('token', None)])
def test_incomparable_chunks(unit, tokenizer):
    rows = rag_fixture()[2:]
    rows[1]['raw'].update(value=400, unit=unit)
    rows[1]['context']['tokenizer'] = tokenizer
    assert not violations(rows, 'rag', 'rag.chunk_overlap')
    assert any(i['status'] == 'not_evaluable' for i in validate_records(rows, 'rag')['issues'])


@pytest.mark.parametrize('overlap,bad', [(0, False), (255, False), (256, True), (300, True), (-1, True)])
def test_overlap_boundary(overlap, bad):
    rows = rag_fixture()[2:]
    rows[1]['raw']['value'] = overlap
    assert bool(violations(rows, 'rag', 'rag.chunk_overlap')) == bad


def test_invalid_scale_no_monotonicity_cascade():
    rows = rag_fixture()[:2]
    rows[0]['raw']['value'] = 1.1
    assert violations(rows, 'rag', 'rag.scale')
    assert not violations(rows, 'rag', 'rag.recall_monotonicity')


def test_identity_and_publication_isolation():
    rows = rag_fixture()[:2]
    rows[0]['raw']['value'] = .9
    rows[0]['publication_id'] = 'other'
    assert not violations(rows, 'rag', 'rag.recall_monotonicity')
    with pytest.raises(ValueError, match='Duplicate identity'):
        validate_records([rows[0], deepcopy(rows[0])], 'rag')
    rows[0].pop('record_id')
    with pytest.raises(ValueError, match='record_id'):
        validate_records(rows, 'rag')


def test_conflicting_conditions_inside_one_measurement_are_skipped():
    rows = solar_fixture()
    find(rows, 'FF')['context']['light_intensity'] = 50
    report = validate_records(rows, 'solar')
    assert not violations(rows, 'solar', 'solar.pce_consistency')
    assert any(i['details'].get('reason') == 'conflicting_source_data'
               and 'light_intensity' in i['details'].get('conflicting_context', []) for i in report['issues'])


def test_flat_confirmed_source_adapter():
    row = dict(publication_id='p', result_id='r', metric_name='FF', metric_value=110, metric_unit='%',
               source_page=2, source_fragment='FF 110%', grounding_status='confirmed')
    issue = violations([row], 'solar', 'solar.scale')[0]
    assert issue['sources'][0]['source_page'] == 2
