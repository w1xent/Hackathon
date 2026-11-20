"""Regression scenarios from role-3 input shapes; no gold fixtures required."""
from copy import deepcopy
import pytest
from core.bundle import normalize_bundle, group_measurements
from core.normalize import normalize_record
from core.validate import validate_records


def result(value='1,278', unit='mV', metric='VOC', **kwargs):
    return dict(publication_id='p', result_id='r', metric_name=metric, raw_value=value, raw_unit=unit, **kwargs)


@pytest.mark.parametrize('value,unit,parsed,expected', [('1,278','mV',1278,1.278),('1,278','V',1.278,1.278),('1,100','mV',1100,1.1)])
def test_separator_needs_agreeing_numeric_and_unit(value,unit,parsed,expected):
    row=result(value,unit,metric_value=parsed,metric_unit=unit)
    out=normalize_record(row,'solar')
    assert out['normalized_value']==expected
    assert out['raw']['value']==value
    assert normalize_record(result(value,unit),'solar')['normalization_status']=='ambiguous'
    row['metric_unit']='A'
    assert normalize_record(row,'solar')['normalization_status']=='ambiguous'


@pytest.mark.parametrize('separator,expected',[(',',1.278),('.',1278)])
def test_explicit_separator(separator,expected):
    out=normalize_record(result(unit='V',decimal_separator=separator),'solar')
    assert out['normalized_value']==expected


@pytest.mark.parametrize('unit',['mA cm−2','mA cm-2','mA/cm2','mA/cm²','mA cm^-2'])
def test_article_unit_spellings(unit):
    assert normalize_record(result('15.75',unit,'JSC'),'solar')['normalized_value']==15.75


@pytest.mark.parametrize('raw',['∼1.9','≈1.9','~1.9','about 1.9','approximately 1.9'])
def test_approximate_numbers_remain_marked(raw):
    out=normalize_record(result(raw,'eV','Bandgap'),'solar')
    assert out['normalized_value']==1.9 and out['value_approximate'] is True
    assert out['raw']['value']==raw


def test_percent_suffix_conflict_and_canonical_name():
    out=normalize_record(result('16.07%',None,'PCE'),'solar')
    assert out['normalized_value']==16.07
    assert normalize_record(result('16.07%','fraction','PCE'),'solar')['normalization_status']=='ambiguous'
    assert normalize_record(result('1000','mV','open-circuit voltage'),'solar')['canonical_metric']=='Voc'


@pytest.mark.parametrize('metric,canonical',[('Stabilized PCE','stabilized_PCE'),('MPP bias voltage','V_MPP'),('MPP current density','J_MPP'),('EQE-integrated photocurrent density','Jsc_EQE')])
def test_distinct_scientific_metrics(metric,canonical):
    unit={'stabilized_PCE':'%','V_MPP':'mV','J_MPP':'mA cm-2','Jsc_EQE':'mA cm-2'}[canonical]
    assert normalize_record(result('12',unit,metric),'solar')['canonical_metric']==canonical


@pytest.mark.parametrize('status,expected',[('verified',1),('needs_review',0)])
def test_nested_provenance_adapter(status,expected):
    row=result('110','%','FF',provenance={'source_page':2,'source_block_ids':['b'],'grounding_status':status})
    issue=next(i for i in validate_records([row],'solar')['issues'] if i['rule_id']=='solar.scale')
    assert len(issue['sources'])==expected
    assert row['provenance']['grounding_status']==status


def measurement(mid,kind='J-V',direction='reverse',**extra):
    return dict(publication_id='p',measurement_id=mid,device_id=['d'],measurement_type=kind,
                scan_direction=direction,spectrum='simulated AM 1.5G',light_intensity=100,
                intensity_unit='mW cm-2',scan_rate='0.15 V s−1',**extra)


def test_protocol_groups_keep_every_member_and_working_point():
    rows=[measurement(str(i)) for i in range(4)]
    rows += [measurement('f',direction='forward'),
             dict(publication_id='p',measurement_id='mp1',measurement_type='MPP tracking',device_id=['a'],note='1100 mV; 14.39 mA cm-2'),
             dict(publication_id='p',measurement_id='mp2',measurement_type='MPP tracking',device_id=['b'],note='960 mV; 13.47 mA cm-2'),
             dict(publication_id='p',measurement_id='eq',measurement_type='EQE')]
    before=deepcopy(rows)
    groups,mapping,issues=group_measurements(rows)
    assert len(groups)==4 and len(mapping)==8 and rows==before and not issues
    assert sum(len(g['members']) for g in groups)==8
    mpp=next(g for g in groups if g['conditions']['measurement_type']=='MPP tracking')
    assert {r['note'] for r in mpp['members']}=={'1100 mV; 14.39 mA cm-2','960 mV; 13.47 mA cm-2'}
    assert 'light_intensity' not in mpp['conditions']
    assert 'certified' not in mpp['conditions']


def test_mask_union_traces_origin_without_altering_raw():
    a,b=measurement('a',mask_used=True),measurement('b')
    groups,_,_=group_measurements([a,b])
    assert len(groups)==1 and groups[0]['conditions']['mask_used'] is True
    assert groups[0]['condition_origins']['mask_used']==['a']
    assert 'mask_used' not in b


@pytest.mark.parametrize('key,value',[('mask_used',False),('light_intensity',50),('scan_rate','0.2 V/s')])
def test_conflicting_conditions_do_not_merge(key,value):
    a,b=measurement('a',mask_used=True),measurement('b',mask_used=True)
    b[key]=value
    groups,_,issues=group_measurements([a,b])
    assert len(groups)==2 and issues[0]['kind']=='measurement_conflict'


def test_incomplete_jv_is_not_attached_by_guess():
    a,b=measurement('a'),measurement('b')
    del b['light_intensity']
    groups,_,issues=group_measurements([a,b])
    assert len(groups)==2 and issues


def sample_bundle():
    row=result('1000','mV',device_id='d',measurement_id='m',material_id='mat',
               provenance={'source_page':1,'source_block_ids':['p1_t1_r1c1'],'grounding_status':'verified'})
    return dict(Measurement=[measurement('m')],Device=[{'publication_id':'p','device_id':'d'}],
                Material=[{'publication_id':'p','material_id':'mat'}],Result=[row])


def test_technical_duplicates_collapsed_but_mentions_preserved():
    bundle=sample_bundle(); row=deepcopy(bundle['Result'][0]);row['result_id']='repeat';bundle['Result'].append(row)
    before=deepcopy(bundle)
    out=normalize_bundle(bundle)
    assert len(out['Result'])==1 and len(out['ResultMentions'])==2
    assert len(out['Result'][0]['mentions'])==2 and bundle==before
    assert out['normalization_summary']['technical_duplicates']==1
    assert normalize_bundle(out)==out


def test_different_measurements_and_source_mentions_not_removed():
    bundle=sample_bundle(); row=deepcopy(bundle['Result'][0]);row['result_id']='repeat'
    row['provenance']['source_block_ids']=['p2_x1'];bundle['Result'].append(row)
    out=normalize_bundle(bundle)
    assert len(out['Result'])==2 and out['duplicate_candidates']
    row['measurement_id']='other'
    out=normalize_bundle(bundle)
    assert len(out['Result'])==2 and not out['duplicate_candidates']
    assert any(i['kind']=='dangling_link' for i in out['integration_issues'])


def test_valid_explicit_duplicate_preserves_both_sources():
    bundle=sample_bundle(); row=deepcopy(bundle['Result'][0]);row.update(result_id='repeat',duplicate_of='r')
    row['provenance']['source_block_ids']=['p2_x1'];bundle['Result'].append(row)
    out=normalize_bundle(bundle)
    assert len(out['Result'])==1 and out['Result'][0]['record_id']=='r'
    assert len(out['Result'][0]['sources'])==2
    assert out['normalization_summary']['explicit_repeats']==1
    assert normalize_bundle(out)==out


def test_cyclic_duplicate_claims_not_collapsed():
    bundle=sample_bundle(); row=deepcopy(bundle['Result'][0]);row.update(result_id='repeat',duplicate_of='r')
    row['provenance']['source_block_ids']=['p2_x1'];bundle['Result'][0]['duplicate_of']='repeat';bundle['Result'].append(row)
    assert len(normalize_bundle(bundle)['Result'])==2


def test_missing_entity_links_are_not_filled_and_duplicates_fail():
    bundle=sample_bundle(); bundle['Result'][0]['device_id']=None
    out=normalize_bundle(bundle)
    assert out['Result'][0]['device_id'] is None
    assert any(i['kind']=='missing_link' for i in out['integration_issues'])
    bundle['Result'].append(deepcopy(bundle['Result'][0]))
    with pytest.raises(ValueError,match='duplicate identity'):
        normalize_bundle(bundle)


def test_gold_is_evaluation_only_and_wrong_reference_is_visible():
    from eval.score_normalization import audit
    bundle=sample_bundle()
    prediction=deepcopy(bundle['Result'][0])
    report=audit(bundle,[{'prediction':prediction,'gold':{'result_id':'g','metric_value':'2','metric_unit':'V'}}])
    assert report['evaluation_only']['equal_values']==0
    assert report['evaluation_only']['details'][0]['actual']==1
    assert all(report['preservation_checks'].values())
    assert bundle['Result'][0]['raw_value']=='1000'


@pytest.mark.parametrize('value',['1,278','1,23,4'])
def test_separator_conflicting_numeric_value_remains_unresolved(value):
    out=normalize_record(result(value,metric_value=999,metric_unit='mV'),'solar')
    assert out['normalization_status']=='ambiguous'


def test_identical_cells_in_different_publications_not_collapsed():
    bundle=sample_bundle();row=deepcopy(bundle['Result'][0]);row['publication_id']='other'
    bundle['Result'].append(row)
    assert len(normalize_bundle(bundle)['Result'])==2
