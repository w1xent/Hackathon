"""eval.quality_report: числовая диагностика отдельно от качества полных записей."""
import csv
import json
import sqlite3

import pytest

from eval import quality_report as qr

from .conftest import ROOT


def _g(page, raw, table="", figure=""):
    return {"publication_id": "D1", "source_page": str(page), "raw_value": raw, "metric_value": "",
            "source_table": table, "source_figure": figure}


def _p(page, raw):
    return {"page": page, "raw_value": raw}


def test_match_exact_percent_and_once():
    golds = [_g(3, "22.4", table="Table 1"), _g(3, "78%"), _g(3, "22.4", table="Table 1")]
    hit = qr.match([_p(3, "22.4"), _p(3, "0.78")], golds)
    assert hit == [0, None, None]  # Без единиц нельзя приравнивать 78 и 0.78.


def test_match_requires_same_page():
    assert qr.match([_p(4, "22.4")], [_g(3, "22.4")]) == [None]


def test_no_tolerance_derived_from_unrelated_page_values():
    golds = [_g(5, "~23.8", figure="Figure 1"), _g(5, "0"), _g(5, "100")]
    assert qr.match([_p(5, "24.6")], golds)[0] is None  # Чужое число 100 не задаёт допуск.
    assert qr.match([_p(5, "28.0")], golds)[0] is None       # 4.2 — уже нет
    assert qr.match([_p(5, "0.5")], [_g(5, "0"), _g(5, "100")]) == [None, None]  # напечатанное — только точно


def test_miss_causes():
    parsed = {"blocks": [
        {"block_id": "p2_x1", "page": 2, "text_pdf": "We report 88.1% accuracy."},
        {"block_id": "p2_t1", "page": 2, "cells": [{"cell_id": "p2_t1_r1c1", "text_pdf": "0.71"}]},
        {"block_id": "p2_x2", "page": 2, "text_pdf": "Recall was 64.5."},
    ]}
    status = qr._part_status([
        {"stage": "results", "status": "completed", "block_ids": ["p2_x1"]},
        {"stage": "results", "status": "failed", "block_ids": ["p2_t1"], "cell_ids": ["p2_t1_r1c1"]},
    ])
    assert qr.miss_cause(_g(2, "88.1"), parsed, status) == "sent_not_extracted"
    assert qr.miss_cause(_g(2, "0.71", table="Table 1"), parsed, status) == "in_failed_or_unsent_part"
    assert qr.miss_cause(_g(2, "64.5"), parsed, status) == "never_sent"
    assert qr.miss_cause(_g(2, "~40", figure="Figure 2"), parsed, status) == "figure_value_not_in_text"
    assert qr.miss_cause(_g(2, "12"), parsed, status) == "number_not_in_pdf_text"
    assert qr.miss_cause(_g("", "12"), parsed, status) == "no_page_in_gold"


def _gold_dir(tmp_path, rows):
    d = tmp_path / "gold"
    d.mkdir()
    fields = ["publication_id", "source_page", "raw_value", "metric_value", "source_table", "source_figure"]
    with open(d / "results.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    with open(d / "publications.csv", "w", encoding="utf-8", newline="") as f:
        f.write("publication_id,in_scope\nD1,true\n")
    return d


def test_archives_and_db_give_same_report(tmp_path):
    gold = _gold_dir(tmp_path, [_g(3, "22.4", table="Table 1"), _g(3, "21.1"), _g(4, "~50", figure="Fig. 2")])
    archive = {"publication_id": "D1", "status": "completed", "decision": {"in_scope": True}, "parts": [],
               "records": {"Result": [
                   {"provenance": {"source_page": 3, "raw_value": "22.4", "grounding_status": "verified"}},
                   {"provenance": {"source_page": 4, "raw_value": "49", "grounding_status": "visual_only"}},
                   {"provenance": {"source_page": 9, "raw_value": "7", "grounding_status": "needs_review"}}]}}
    (tmp_path / "D1.json").write_text(json.dumps(archive), encoding="utf-8")
    db = tmp_path / "run.sqlite"
    con = sqlite3.connect(db)
    con.executescript("""
        create table attempts (domain, pdf_dir, publication_id, status, stage, message, mode, pipeline_version,
                               finished_at, processing);
        create table records (domain, pdf_dir, publication_id, table_name, record_id, fields, field_status);
        create table sources (domain, pdf_dir, publication_id, table_name, record_id, issue_id, position, page, payload);
    """)
    con.execute("insert into attempts values ('rag','x','D1','ok','complete',null,'pipeline','v',null,'{}')")
    for rid, page, raw, st in (("R1", 3, "22.4", "verified"), ("R2", 4, "49", "visual_only"), ("R3", 9, "7", "needs_review")):
        con.execute("insert into records values ('rag','x','D1','results',?,?, '{}')", (rid, json.dumps({"raw_value": raw})))
        con.execute("insert into sources values ('rag','x','D1','results',?,null,0,?,?)", (rid, page, json.dumps({"status": st})))
    con.commit()
    con.close()
    g, scope = qr.load_gold(gold), qr.load_scope(gold)
    from_archive = qr.evaluate(qr.from_archives([tmp_path / "D1.json"]), g, scope)
    from_db = qr.evaluate(qr.from_db(db), g, scope)
    for report in (from_archive, from_db):
        r = report["publications"]["D1"]
        assert (r["found"], r["gold"], r["predicted"]) == (1, 3, 3)
        assert r["by_kind"] == {"table": (1, 1), "text": (0, 1), "figure": (0, 1)}
        assert r["grounding"] == {"verified": 1, "visual_only": 1, "needs_review": 1}
    assert "1/3" in qr.render(from_db)
    assert "Качество полных записей не оценено" in qr.render(from_db)


@pytest.mark.data
def test_prototype_run_report_matches_known_totals():
    arch = ROOT / "data" / "runs" / "proto5" / "archives" / "rag"
    if not arch.exists():
        pytest.skip("нет архивов прототипа")
    gold = ROOT / "data" / "packs" / "rag" / "dev_gold"
    run = qr.from_archives([arch])
    report = qr.evaluate(run, qr.load_gold(gold, set(run)), qr.load_scope(gold))
    assert report["total"]["gold"] == 335
    assert report["evaluation_contract"].startswith("numeric_coverage_v2")
    assert "precision" not in report["total"]


def _write_full_gold(directory, records, domain='rag'):
    from core.models import load_schema
    directory.mkdir(exist_ok=True)
    for name, entity in load_schema(domain).entities.items():
        mapping = entity.csv_fields()
        with (directory/entity.csv_file).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(mapping.values()))
            writer.writeheader()
            for row in records.get(name, []):
                writer.writerow({column: row.get(field) for field,column in mapping.items()})


def _complete_rag():
    return {'Task':[dict(publication_id='D1',task_id='T',task_type='retrieval')],
            'Dataset':[dict(publication_id='D1',dataset_id='D',dataset_name='benchmark',data_split='test')],
            'Experiment':[dict(publication_id='D1',experiment_id='E',evaluation_protocol='protocol')],
            'Configuration':[dict(publication_id='D1',config_id='C',retriever_model='retriever')],
            'Result':[dict(publication_id='D1',result_id='R',metric_name='Recall',metric_value=.8,
                metric_unit='fraction',raw_value='0.8',raw_unit='fraction',metric_k=5,metric_variant='document',
                aggregation='mean',result_origin='primary',source_page=2,source_table='Table 1',
                dataset_id='D',task_id='T',experiment_id='E',config_id='C')]}


@pytest.mark.parametrize('change', ['none','metric','units','cutoff','aggregation','configuration','missing_context','unverified'])
def test_record_report_checks_identity_units_context_and_source(tmp_path, change):
    from copy import deepcopy
    gold = _complete_rag()
    directory = tmp_path/'full_gold'
    _write_full_gold(directory, gold)
    records = deepcopy(gold)
    row = records['Result'][0]
    grounding = [{'entity':'Result','publication_id':'D1','record_id':'R','_ground':{'status':'verified'}}]
    if change == 'metric': row['metric_name']='Precision'
    if change == 'units': row['metric_unit']=row['raw_unit']='%'
    if change == 'cutoff': row['metric_k']=10
    if change == 'aggregation': row['aggregation']='median'
    if change == 'configuration': records['Configuration'][0]['retriever_model']='different'
    if change == 'missing_context': row['config_id']=None
    if change == 'unverified': grounding[0]['_ground']['status']='needs_review'
    report = qr.record_evaluation({'D1':{'records':records,'grounding':grounding}}, 'rag', directory)
    assert report['status']=='evaluated'
    assert report['metrics']['strict_matches'] == int(change=='none')
    if change=='units':
        assert report['metrics']['numeric_accuracy']['correct']==0


def test_record_report_converts_units_and_preserves_zero(tmp_path):
    records = _complete_rag()
    row = records['Result'][0]
    row.update(raw_value='80',metric_value=80,raw_unit='%',metric_unit='%')
    _write_full_gold(tmp_path/'gold',_complete_rag())
    report = qr.record_evaluation({'D1':{'records':records}}, 'rag', tmp_path/'gold')
    assert report['metrics']['numeric_accuracy']['correct']==1
    assert qr.num(0)==0
    assert qr.num('0,96')==.96
    assert qr.num('1,278') is None
    assert qr.num('row 2: 0.96') is None
    assert not qr.same(1,100)


def test_missing_gold_is_unavailable_not_perfect_score(tmp_path):
    result = qr.record_evaluation({'D1':{'records':_complete_rag()}},'rag',tmp_path)
    assert result['status']=='unavailable' and result['metrics'] is None
    assert result['reason']


def test_cli_includes_semantic_report_without_numeric_precision(tmp_path,capsys):
    records = _complete_rag()
    records['Publication']=[dict(publication_id='D1',in_scope=True)]
    _write_full_gold(tmp_path/'gold',records)
    for row in records['Result']:
        row['provenance']={'source_page':2,'raw_value':'0.8'}
    archive=tmp_path/'D1.json'
    archive.write_text(json.dumps({'publication_id':'D1','records':records,'status':'completed'}))
    output=tmp_path/'report.json'
    assert qr.main(['--domain','rag','--archives',str(archive),'--gold-dir',str(tmp_path/'gold'),'--json',str(output)])==0
    result=json.loads(output.read_text())
    assert result['record_evaluation']['metrics']['result_detection']['aligned']==1
    assert result['record_evaluation']['metrics']['strict_matches']==0  # No verified source cache.
    assert 'precision' not in result['total']
    assert 'НЕ проверяются' in capsys.readouterr().out


def test_sqlite_reader_preserves_semantic_fields_and_source(tmp_path):
    from core.models import load_schema
    gold = _complete_rag()
    _write_full_gold(tmp_path/'gold',gold)
    db=tmp_path/'input.sqlite'
    with sqlite3.connect(db) as conn:
        conn.executescript('''create table attempts(domain,publication_id,status,processing);
            create table records(domain,publication_id,table_name,record_id,fields);
            create table sources(domain,publication_id,table_name,record_id,position,page,payload);''')
        conn.execute("insert into attempts values('rag','D1','ok','{}')")
        for name, rows in gold.items():
            entity=load_schema('rag').entities[name]
            for row in rows:
                fields={k:v for k,v in row.items() if k not in {'source_page','source_table'}}
                conn.execute('insert into records values(?,?,?,?,?)',('rag','D1',entity.csv_file[:-4],row[entity.id_field],json.dumps(fields)))
        conn.execute('insert into sources values(?,?,?,?,?,?,?)',('rag','D1','results','R',0,2,json.dumps({'status':'verified','table':'Table 1'})))
    run=qr.from_db(db,'rag')
    assert run['D1']['records']['Result'][0]['source_table']=='Table 1'
    assert qr.record_evaluation(run,'rag',tmp_path/'gold')['metrics']['strict_matches']==1


@pytest.mark.parametrize('page', [None, '', 0, -1, 'unknown', '1.5', True])
def test_numeric_match_requires_positive_page(page):
    assert qr.match([_p(page, '12')], [_g(page, '12')]) == [None]
    assert qr.miss_cause(_g(page, '12'), None, {}) == 'no_page_in_gold'


def test_archives_filter_domain_and_reject_duplicate_runs(tmp_path):
    for name, domain in [('solar', 'solar'), ('rag', 'rag')]:
        (tmp_path / (name+'.json')).write_text(json.dumps({'publication_id':'D021',
            'domain':domain, 'records':{'Result':[{'source_page':2,'metric_value':0}]}}))
    run = qr.from_archives([tmp_path], 'rag')
    assert run['D021']['preds'][0]['page'] == 2
    assert run['D021']['preds'][0]['raw_value'] == 0
    with pytest.raises(ValueError, match='Duplicate publication'):
        qr.from_archives([tmp_path])
    with pytest.raises(ValueError, match='Duplicate publication'):
        qr.merge_runs(run, run.copy())


def test_sqlite_rejects_publication_collision_between_corpora(tmp_path):
    path = tmp_path/'mixed.sqlite'
    with sqlite3.connect(path) as conn:
        conn.execute('create table attempts(domain, pdf_dir, publication_id)')
        conn.executemany('insert into attempts values(?,?,?)',
                         [('rag','dev','D021'), ('rag','test','D021')])
    with pytest.raises(ValueError, match='across SQLite corpora'):
        qr.from_db(path, 'rag')
