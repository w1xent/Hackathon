"""Role 4 acceptance: response -> schema -> adapter -> SQLite -> CSV."""
from dataclasses import replace
import csv
import pytest
from core import adapter
from core.contracts import Article, ArticleResult, Decision, Document, Page, Review, Source
from core.extract import ExtractionResult, Extractor
from core.models import create_models, load_schema
from core.normalize import normalize_record
from core.store import Store
from core.export import export_csv
from eval.score_extraction import rag_metric, rag_fields


def persist(tmp_path, domain, bundle):
    pdf = tmp_path / 'D021.pdf'
    pdf.write_bytes(b'control fixture; parsing is outside this test')
    doc = Document(Article(domain, pdf), (Page(1, 100, 100),), ())
    schema = load_schema(domain)
    models = create_models(schema)
    extraction = ExtractionResult(domain, 'D021', 'completed', records={
        name: [models[name].model_validate(dict(publication_id='D021', **r)) for r in rows]
        for name, rows in bundle.items()})
    records = adapter._normalize(doc, adapter._records(doc, schema, extraction))
    # Export requires verified sources; supply an explicit source fixture, not a
    # claim that these synthetic bytes were processed by the real Grounder.
    records = tuple(replace(r, sources=(Source(1, fragment="fixture", status="verified", checker_ok=True),))
                    if r.table == "results" else r for r in records)
    issues = adapter._validate(doc, records)
    with Store(tmp_path / 'db.sqlite') as store:
        store.replace_article(ArticleResult(doc, Decision(True), Review(records, issues)), 'acceptance', 'pipeline')
        cards = [store.get_card(domain, 'D021', r.record_id) for r in records if r.table == 'results']
        export_csv(store, domain, tmp_path, [pdf], tmp_path / 'csv')
    with (tmp_path / 'csv/results.csv').open() as stream:
        csv_rows = list(csv.DictReader(stream))
    return cards, csv_rows, issues


@pytest.mark.parametrize('raw,unit,value,status', [
    ('0.96', 'score', 0.96, 'ambiguous'), ('0', 'score', 0.0, 'ambiguous'),
    ('0.96 %', 'score', None, 'ambiguous'), ('not reported', 'score', None, 'invalid'),
    ('NaN', 'score', None, 'invalid'), ('Infinity', 'score', None, 'invalid'),
])
def test_numeric_fallback_survives_sqlite_and_csv(tmp_path, raw, unit, value, status):
    cards, rows, _ = persist(tmp_path, 'rag', {'Result': [dict(result_id='R1', metric_name='F1-Score',
        raw_value=raw, raw_unit=unit, metric_value=value, metric_unit=unit)]})
    fields = cards[0]['fields']
    assert fields['normalization_status'] == status
    assert fields['normalized_value'] is None and fields['normalized_unit'] is None
    assert fields['metric_value'] == value and fields['metric_unit'] == unit
    assert fields['raw_value'] == raw and fields['normalization_note']
    assert rows[0]['normalized_value'] == rows[0]['normalized_unit'] == ''
    assert rows[0]['metric_value'] == ('' if value is None else str(value))
    assert rows[0]['metric_unit'] == unit


def test_score_scale_is_defined_by_evidence_not_number(tmp_path):
    cards, rows, _ = persist(tmp_path, 'rag', {'Result': [dict(result_id='R1', metric_name='F1-Score',
        raw_value='0.96', raw_unit='score', provenance={'validation': {
            'scale': 'fraction', 'scale_evidence_kind': 'header', 'scale_evidence_text': 'F1 score, range 0 to 1'}})]})
    fields = cards[0]['fields']
    assert fields['normalization_status'] == 'normalized'
    assert fields['metric_value'] == fields['normalized_value'] == .96
    assert fields['metric_unit'] == fields['normalized_unit'] == 'dimensionless'
    assert rows[0]['raw_unit'] == 'score'


@pytest.mark.parametrize('name,canonical', [('F1-Score', 'F1'), ('Mean Reciprocal Rank', 'MRR'),
                                          ('Normalized Discounted Cumulative Gain', 'nDCG')])
def test_shared_metric_vocabulary(name, canonical):
    row = normalize_record(dict(metric=name, raw_value='.5', raw_unit='fraction'), 'rag')
    assert row['canonical_metric'] == canonical
    assert rag_metric(name) == canonical.lower()
    assert name in Extractor('rag').stages[-1][2]
    assert rag_fields(dict(metric_name=name+'@5', aggregation='mean'))['metric_k'] == 5


def test_accuracy_requires_task_and_variant_and_keeps_other_scores_separate():
    ctx = {'task_type': 'classification', 'metric_variant': 'classification accuracy'}
    row = dict(metric='Classification accuracy', raw_value='96', raw_unit='%', context=ctx)
    assert normalize_record(row, 'rag')['canonical_metric'] == 'Accuracy'
    assert rag_metric('Classification accuracy', ctx) == 'accuracy'
    for change in [{'task_type': 'retrieval'}, {'metric_variant': 'answer correctness'}]:
        c = {**ctx, **change}
        assert normalize_record({**row, 'context': c}, 'rag')['normalization_status'] == 'unsupported'
        assert rag_metric('Classification accuracy', c) != 'accuracy'
    for name in ['Evaluation score', 'Evaluator accuracy']:
        assert rag_metric(name, ctx) != 'accuracy'
        assert normalize_record({**row, 'metric': name}, 'rag')['normalization_status'] == 'unsupported'


def solar_group():
    # D021 Table 4 A1 record values, PDF page 12. Illumination: page 4.
    return {'Device': [dict(device_id='A1')],
            'Measurement': [dict(measurement_id='JV', device_id=['A1'], light_intensity=1000,
                                 intensity_unit='W/m2', measurement_type='J-V')],
            'Result': [dict(result_id=metric, metric_name=metric, raw_value=str(value), raw_unit=unit,
                            device_id='A1', measurement_id='JV', aggregation='champion')
                       for metric, value, unit in [('Voc',324,'mV'),('Jsc',31.2,'mA/cm2'),('FF',32,'%'),('PCE',3.24,'%')]]}


def test_d021_pce_group_and_single_error(tmp_path):
    bundle = solar_group()
    cards, _, issues = persist(tmp_path, 'solar', bundle)
    assert not any(i.check_name == 'solar.pce_consistency' for i in issues)
    assert cards[0]['fields']['illumination_normalization']['normalized']['value'] == 100
    bundle['Result'][-1]['raw_value'] = '4'
    _, _, issues = persist(tmp_path, 'solar', bundle)
    issue, = [i for i in issues if i.check_name == 'solar.pce_consistency']
    assert issue.status == 'violation'
    assert issue.details['expected_pce'] == pytest.approx(3.234816)
    assert set(issue.record_ids) == {'Voc','Jsc','FF','PCE'}


def rag_group():
    # Table 10 D020 values; the otherwise missing context is explicitly a TEST fixture.
    return {'Dataset': [dict(dataset_id='DS', dataset_version='fixture-v1', data_split='test')],
            'Task': [dict(task_id='T', task_type='retrieval')],
            'Experiment': [dict(experiment_id='E', evaluation_protocol='fixture-protocol')],
            'Configuration': [dict(config_id='baseline'), dict(config_id='W-RAC')],
            'Result': [dict(result_id=f'{config}-{k}', metric_name='Recall', metric_k=k,
                            raw_value=str(value), raw_unit='fraction', config_id=config, dataset_id='DS',
                            task_id='T', experiment_id='E', metric_variant='document recall',
                            query_set_id='fixture-query-set', relevance_definition='fixture-binary-relevance')
                       for config,k,value in [('baseline',3,.88),('baseline',6,.93),('W-RAC',3,.84),('W-RAC',6,.91)]]}


def test_d020_injected_decrease_and_separate_configurations(tmp_path):
    bundle = rag_group()
    # Opposite ordering across configurations must not produce a violation.
    bundle['Result'][2]['raw_value'] = '.1'
    bundle['Result'][3]['raw_value'] = '.2'
    _, _, issues = persist(tmp_path, 'rag', bundle)
    assert not any(i.check_name == 'rag.recall_monotonicity' for i in issues)
    bundle['Result'][1]['raw_value'] = '.80'
    cards, _, issues = persist(tmp_path, 'rag', bundle)
    issue, = [i for i in issues if i.check_name == 'rag.recall_monotonicity']
    assert issue.status == 'violation' and set(issue.record_ids) == {'baseline-3','baseline-6'}
    assert all(c['fields']['validation_context']['query_set_id'] == 'fixture-query-set' for c in cards)


def test_definition_gates_generic_score_identity(tmp_path):
    evidence = {'metric_canonical': 'Accuracy', 'metric_definition_kind': 'text',
                'metric_definition_text': 'accuracy metric (number of correct predictions / total number of samples)',
                'scale': 'fraction', 'scale_evidence_kind': 'text',
                'scale_evidence_text': 'number of correct predictions / total number of samples'}
    raw = dict(result_id='R1', metric_name='Evaluation score', raw_value='0.96', raw_unit='score',
               provenance={'validation': evidence})
    cards, rows, _ = persist(tmp_path, 'rag', {'Result':[raw]})
    assert cards[0]['fields']['normalized_value'] == .96
    assert rows[0]['metric_name'] == 'Evaluation score'  # original label survives
    assert rows[0]['metric_unit'] == 'dimensionless'
    assert rag_metric('Evaluation score', evidence) == 'accuracy'
    assert rag_metric('Evaluation score', {**evidence, 'metric_definition_text': ''}) != 'accuracy'
    assert rag_fields({'metric_name':'F1-Score@5','aggregation':'mean'}) != rag_fields({'metric_name':'F1@10','aggregation':'mean'})
    assert rag_fields({'metric_name':'F1','aggregation':'mean'}) != rag_fields({'metric_name':'F1','aggregation':'median'})


def test_lineage_distinguishes_missing_input_link_and_adapter_loss():
    from eval.context_lineage import field_lineage
    row = {'result_id':'R','dataset_id':'D'}
    bundles = {'Dataset':[{'dataset_id':'D','data_split':'test'}]}
    assert field_lineage('dataset_split',row,bundles,{}, {})['stage'] == 'adapter'
    assert field_lineage('dataset_split',row,bundles,{'dataset_split':'test'}, {})['stage'] == 'normalization_or_storage'
    assert field_lineage('dataset_split',row,bundles,{}, {'dataset_split':'test'})['stage'] == 'preserved'
    assert field_lineage('dataset_version',row,bundles,{}, {})['stage'] == 'model_response'
    assert field_lineage('dataset_split',row,{}, {}, {})['stage'] == 'linking'


def test_recall_does_not_mix_aggregations(tmp_path):
    bundle = rag_group()
    bundle['Result'][0]['aggregation'] = 'mean'
    bundle['Result'][1].update(aggregation='median', raw_value='.80')
    _, _, issues = persist(tmp_path, 'rag', bundle)
    assert not any(i.check_name in {'rag.recall_monotonicity', 'contradiction'} and i.status == 'violation'
                   for i in issues)


def test_definition_claim_must_occur_in_supplied_source():
    from types import SimpleNamespace
    phrase = 'accuracy metric (number of correct predictions / total number of samples)'
    doc = SimpleNamespace(sources={'p12_x1': {'page':12, 'text':phrase}}, blocks={})
    def evidence(text, allowed):
        row = {'provenance': {'source_block_ids':['p12_x1'], 'validation': {
            'metric_canonical':'Accuracy', 'metric_definition_kind':'text', 'metric_definition_text':text}}}
        Extractor('rag')._evidence(row, doc, allowed, 'results', 'R', SimpleNamespace(diagnostics=[]))
        return row['provenance']['validation']
    assert evidence(phrase, {'p12_x1'})['metric_canonical'] == 'Accuracy'
    assert 'metric_canonical' not in evidence('invented definition', {'p12_x1'})
    assert 'metric_canonical' not in evidence(phrase, set())


def test_manual_review_guards_input_and_preserves_grounding(tmp_path):
    import hashlib
    from eval.review_metric_evidence import apply_review
    pdf = tmp_path/'D021.pdf'
    pdf.write_bytes(b'review fixture')
    row = {'result_id':'R','metric_name':'Evaluation score','raw_value':'0.96','raw_unit':'score',
           'provenance':{'grounding_status':'needs_review'}}
    bundle = {'records':{'Result':[row]},'grounding':[{'record_id':'R','status':'needs_review'}]}
    review = dict(pdf_sha256=hashlib.sha256(pdf.read_bytes()).hexdigest(),definition_page=12,table_page=13,
        note='fixture',records=[{'result_id':'R','raw_value':'0.96'}],evidence={'metric_canonical':'Accuracy'})
    reviewed = apply_review(bundle,pdf,review)
    assert reviewed['grounding'] == bundle['grounding']
    assert reviewed['records']['Result'][0]['provenance']['grounding_status'] == 'needs_review'
    assert 'validation' not in row['provenance']
    with pytest.raises(ValueError, match='another PDF'):
        apply_review(bundle,pdf,{**review,'pdf_sha256':'wrong'})
    with pytest.raises(ValueError, match='record changed'):
        apply_review(bundle,pdf,{**review,'records':[{'result_id':'R','raw_value':'0.95'}]})


def test_solar_b4_table_and_improved_contacts_remain_separate(tmp_path):
    # Manually reviewed PDF D021 pp. 11-13; never patch the original model answer.
    bundle = {'Device':[{'device_id':'B4'}], 'Measurement':[], 'Result':[]}
    for mid, values in [('table4', [('Voc',344,'mV'),('Jsc',26.6,'mA/cm2'),('FF',42.2,'%'),('PCE',3.85,'%')]),
                        ('improved-contacts', [('Voc',343,'mV'),('Jsc',31.4,'mA/cm2'),('FF',.49,'fraction'),('PCE',5.25,'%')])]:
        bundle['Measurement'].append(dict(measurement_id=mid,device_id=['B4'],measurement_type='J-V',
                                          light_intensity=1000,intensity_unit='W/m2'))
        bundle['Result'].extend(dict(result_id=mid+'-'+metric,device_id='B4',measurement_id=mid,
            metric_name=metric,raw_value=str(value),raw_unit=unit,aggregation='champion') for metric,value,unit in values)
    cards, rows, issues = persist(tmp_path,'solar',bundle)
    assert not any(i.check_name in {'solar.pce_consistency','contradiction'} for i in issues)
    assert next(r for r in rows if r['result_id']=='table4-FF')['metric_name']=='FF'
    assert {r['measurement_id'] for r in rows if r['metric_name']=='PCE'} == {'table4','improved-contacts'}
    bundle['Result'][-1]['raw_value']='8'
    _, _, issues = persist(tmp_path,'solar',bundle)
    problem, = [i for i in issues if i.check_name=='solar.pce_consistency']
    assert problem.status=='violation'
    assert all(rid.startswith('improved-contacts-') for rid in problem.record_ids)
    bundle['Result'] = [r for r in bundle['Result'] if r['result_id']!='improved-contacts-FF']
    _, _, issues = persist(tmp_path,'solar',bundle)
    problem, = [i for i in issues if i.check_name=='solar.pce_consistency']
    assert problem.status=='not_evaluable' and problem.details['missing_inputs']==['FF']
