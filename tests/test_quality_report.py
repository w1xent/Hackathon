"""eval.quality_report: сопоставление с эталоном, допуск для оценок по графику, причины пропусков."""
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
    assert hit == [0, 1, None]  # 78% == 0.78; одно предсказание засчитывается один раз


def test_match_requires_same_page():
    assert qr.match([_p(4, "22.4")], [_g(3, "22.4")]) == [None]


def test_approximate_gold_gets_tolerance_printed_does_not():
    golds = [_g(5, "~23.8", figure="Figure 1"), _g(5, "0"), _g(5, "100")]
    assert qr.match([_p(5, "24.6")], golds)[0] == 0          # 0.8 из размаха 100 — в пределах 3%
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
        assert (r["found"], r["gold"], r["predicted"]) == (2, 3, 3)
        assert r["by_kind"] == {"table": (1, 1), "text": (0, 1), "figure": (1, 1)}
        assert r["grounding"] == {"verified": 1, "visual_only": 1, "needs_review": 1}
    assert "2/3" in qr.render(from_db)


@pytest.mark.data
def test_prototype_run_report_matches_known_totals():
    arch = ROOT / "data" / "runs" / "proto5" / "archives" / "rag"
    if not arch.exists():
        pytest.skip("нет архивов прототипа")
    gold = ROOT / "data" / "packs" / "rag" / "dev_gold"
    run = qr.from_archives([arch])
    report = qr.evaluate(run, qr.load_gold(gold, set(run)), qr.load_scope(gold))
    assert (report["total"]["found"], report["total"]["gold"]) == (180, 335)
