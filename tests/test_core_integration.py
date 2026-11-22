import csv
import json
import sqlite3
from dataclasses import replace
from pathlib import Path

import pytest

from cli import main
from core import adapter
from core.contracts import Article, ArticleResult, Decision, Document, Issue, Page, Record, Review, Source
from core.pipeline import Stages, process_article
from core.store import Store

from .test_role3_extract import PASS_NAMES, answers, document, mock_client, proof


def _csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_same_publication_in_two_corpora_and_failed_replacement(tmp_path, monkeypatch):
    db = tmp_path / "results.sqlite"
    out = tmp_path / "csv"
    corpora = [tmp_path / name for name in ("first", "second")]
    for index, corpus in enumerate(corpora, 1):
        corpus.mkdir()
        pdf = corpus / "D001.pdf"
        pdf.touch()
        parsed = Document(Article("solar", pdf), (Page(1, 100, 100),), ())
        record = Record("results", "R1", {"raw_value": str(index), "extraction_status": "extracted"},
                        (Source(1, status="visual_only", method="visual"),))
        issue = Issue("I1", "rule", "context missing", record_ids=("R1",), status="not_evaluable",
                      details={"missing": ["measurement_id"]})
        with Store(db) as store:
            store.replace_article(ArticleResult(parsed, Decision(True), Review((record,), (issue,))),
                                  "probe-v1", "pipeline")
    for index, corpus in enumerate(corpora, 1):
        with Store(db) as store:
            card = store.get_card("solar", "D001", "R1", pdf_dir=corpus)
            assert card["fields"]["raw_value"] == str(index)
            assert card["sources"][0]["status"] == "visual_only"
            assert card["issues"][0]["status"] == "not_evaluable"
            assert store.attempts("solar", corpus)["D001"]["status"] == "ok"
            with pytest.raises(ValueError, match="multiple corpora"):
                store.get_card("solar", "D001", "R1")

    def export(corpus):
        return main(["export", "solar", str(corpus), str(out), "--db", str(db)])

    assert export(corpora[0]) == 0
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    rename = Path.rename

    def fail_publication(path, target):
        if path.name == "csv" and path.parent.name.startswith(".viniti-export-"):
            raise OSError("simulated publication error")
        return rename(path, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "rename", fail_publication)
        assert export(corpora[1]) == 1
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before
    assert export(corpora[1]) == 0
    assert _csv(out / "results.csv")[0]["raw_value"] == "2"


def _pdf_version_stages():
    def parse(article):
        return Document(article, (Page(1, 100, 100),), (), {"title": article.path.read_text()})

    def screen(document):
        return Decision(False, "out of scope", document.parsed)

    return Stages("file-version", parse, screen, lambda *_: (), lambda *_: Review(()),
                  lambda *_: (), lambda *_: ())


@pytest.mark.parametrize("change_during_export", [False, True])
def test_export_rejects_changed_pdf_until_reprocessed(tmp_path, monkeypatch, capsys, change_during_export):
    pdf = tmp_path / "D001.pdf"
    pdf.write_text("Version A")
    article = Article("solar", pdf)
    db = tmp_path / "data.sqlite"
    out = tmp_path / "csv"
    export = ["export", "solar", str(tmp_path), str(out), "--db", str(db)]
    stages = _pdf_version_stages()
    with Store(db) as store:
        assert process_article(article, stages, store).status == "ok"
    assert main(export) == 0
    original = {path.name: path.read_bytes() for path in out.iterdir()}

    def replace_pdf():
        new_pdf = pdf.with_suffix(".new")
        new_pdf.write_text("Version B")
        new_pdf.replace(pdf)

    with monkeypatch.context() as patch:
        if change_during_export:
            export_rows = Store.export_rows

            def change_pdf_while_staging(store, domain, publication_id, table, **kwargs):
                if table == "materials":
                    replace_pdf()
                return export_rows(store, domain, publication_id, table, **kwargs)

            patch.setattr(Store, "export_rows", change_pdf_while_staging)
        else:
            replace_pdf()
        assert main(export) == 1
    assert "PDF changed or has no stored SHA-256: D001" in capsys.readouterr().err
    assert {path.name: path.read_bytes() for path in out.iterdir()} == original

    with Store(db) as store:
        assert process_article(article, stages, store).status == "ok"
    assert main(export) == 0
    assert _csv(out / "publications.csv")[0]["title"] == "Version B"


def test_processing_fails_if_pdf_changes_before_save(tmp_path):
    pdf = tmp_path / "D001.pdf"
    pdf.write_text("Version A")
    article = Article("solar", pdf)
    stages = _pdf_version_stages()

    def change_pdf_while_screening(document):
        pdf.write_text("Version B")
        return stages.screen(document)

    with Store(tmp_path / "data.sqlite") as store:
        assert process_article(article, stages, store).status == "ok"
        changed = replace(stages, screen=change_pdf_while_screening)
        outcome = process_article(article, changed, store)
        assert (outcome.status, outcome.stage) == ("failed", "store")
        assert "PDF changed during processing" in outcome.message
        assert store.list_publications("solar", tmp_path)[0]["fields"]["title"] == "Version A"


def test_v2_database_keeps_results_but_requires_rerun_before_export(tmp_path, capsys):
    pdf = tmp_path / "D001.pdf"
    pdf.write_text("Version A")
    db = tmp_path / "data.sqlite"
    stages = _pdf_version_stages()
    with Store(db) as store:
        assert process_article(Article("solar", pdf), stages, store).status == "ok"
    with sqlite3.connect(db) as legacy:
        legacy.execute("ALTER TABLE publications DROP COLUMN pdf_sha256")
        legacy.execute("PRAGMA user_version = 2")
    pdf.write_text("Version B")

    out = tmp_path / "csv"
    assert main(["export", "solar", str(tmp_path), str(out), "--db", str(db)]) == 1
    assert "PDF changed or has no stored SHA-256: D001" in capsys.readouterr().err
    assert not out.exists()
    with Store(db) as store:
        publication, = store.list_publications("solar", tmp_path)
        assert publication["fields"]["title"] == "Version A"
        assert publication["pdf_sha256"] is None


def _stage_fixture_pdf(raw, pdf_path, monkeypatch):
    import pymupdf

    from core import parse
    raw.update(pdf=str(pdf_path), status="success", pages=[])
    with pymupdf.open() as pdf:
        for number in range(1, 4):
            page = pdf.new_page()
            raw["pages"].append({"page": number, "width": page.rect.width, "height": page.rect.height})
            for index, block in enumerate(b for b in raw["blocks"] if b["page"] == number):
                y = 40 + index * 25
                text = block.get("text_pdf") or block.get("text") or ""
                if block["block_id"] == "p2_x1":
                    text = "We fabricated thin-film perovskite solar cells in a planar n-i-p architecture."
                page.insert_text((30, y), text)
                block.update(text=text, text_pdf=text, bbox=[28, y - 15, 530, y + 5])
                for cell in block.get("cells", ()):
                    cell["text"] = cell["text_pdf"]
        pdf.save(pdf_path)
    monkeypatch.setattr(parse, "parser_version", lambda: raw["parser_version"])
    monkeypatch.setattr(parse, "parse_cached", lambda *args, **kwargs: raw)


def test_production_adapter_runs_grounding_normalization_and_export(tmp_path, monkeypatch):
    from core import llm
    from core.filehash import sha256_file
    from core.filter import load_filter

    raw = document()
    pdf_path = tmp_path / "DUMMY.pdf"
    _stage_fixture_pdf(raw, pdf_path, monkeypatch)
    assert load_filter("solar").classify(raw).in_scope is True
    fixture = answers()
    candidates = fixture[PASS_NAMES[3]]["Result"]
    candidates[-1]["extraction_status"] = "present_not_extractable"
    candidates[1]["raw_unit"] = "%"
    monkeypatch.setattr(llm, "create_client", lambda _provider: mock_client(fixture, []))
    db = tmp_path / "results.sqlite"
    assert main(["run", "solar", str(tmp_path), "--provider", "kie", "--db", str(db),
                 "--cache-dir", str(tmp_path / "cache")]) == 0
    with Store(db) as store:
        publication, = store.list_publications("solar", tmp_path)
        assert publication["pdf_sha256"] == sha256_file(pdf_path)
        card = store.get_card("solar", "DUMMY", "R2")
        assert card["fields"]["normalized_value"] == 21.1
        assert card["sources"][0]["status"] == "verified"
        assert card["sources"][0]["checker_ok"] is True
        source = card["sources"][0]
        assert source["block_id"] == "p3_x1"
        assert source["engine"] == "pymupdf"
        assert source["bbox_exact"] is True and source["bbox_precision"] == "word"
        assert source["bboxes"] and source["value_bboxes"] and source["region"]
        assert source["fragment_source"] == "suggested"
    out = tmp_path / "csv"
    assert main(["export", "solar", str(tmp_path), str(out), "--db", str(db)]) == 0
    row = next(row for row in _csv(out / "results.csv") if row["result_id"] == "R2")
    assert row["source_page"] == "3" and "21.1" in row["source_fragment"]
    assert _csv(out / "measurements.csv")[0]["device_id"] == "DV1"


@pytest.mark.parametrize("image_reading", [False, True])
def test_model_marks_wrong_block_and_figure_without_confirming_values(tmp_path, monkeypatch, image_reading):
    raw = document()
    raw["blocks"].extend([
        dict(block_id="p3_c2", kind="caption", page=3, text="Figure 7. Stability curve.", caption_of="p3_f1"),
        dict(block_id="p3_f1", kind="picture", page=3, text="Stability plot", label="Figure 7", caption_ids=["p3_c2"]),
    ])
    if image_reading:
        raw["blocks"][-1].update(text="Stability plot 18.5%", chart_values=[{"value": "18.5", "printed": True}])
    pdf_path = tmp_path / "DUMMY.pdf"
    _stage_fixture_pdf(raw, pdf_path, monkeypatch)
    fixture = answers()
    base = dict(metric_name="PCE", raw_value="21.1", raw_unit="%", result_origin="primary")
    fixture["results"]["Result"] = [
        {**base, "result_id": "wrong", "provenance": proof("p3_x2")},
        {**base, "result_id": "fallback", "provenance": {"source_block_ids": ["p3_x2", "p3_x1"]}},
        {**base, "result_id": "chart", "raw_value": "18.5", "source_figure": "Figure 7",
         "provenance": proof("p3_f1")},
    ]
    stages = adapter.build("solar", tmp_path, cache_dir=tmp_path / "cache", client=mock_client(fixture, []))
    db = tmp_path / "results.sqlite"
    with Store(db) as store:
        outcome = process_article(Article("solar", pdf_path), stages, store)
        assert outcome.status == "ok", outcome
        wrong = store.get_card("solar", "DUMMY", "wrong")
        assert wrong["fields"]["normalized_value"] == 21.1
        source, = wrong["sources"]
        assert source["status"] == "needs_review"
        assert source["reasons"] == ["value_outside_source_blocks"]
        assert source["checker_ok"] is None and not source["value_bboxes"]
        assert wrong["issues"] and not any(issue["sources"] for issue in wrong["issues"])

        repaired = store.get_card("solar", "DUMMY", "fallback")["sources"][0]
        assert repaired["status"] == "verified" and repaired["block_id"] == "p3_x1"
        chart = store.get_card("solar", "DUMMY", "chart")
        assert chart["fields"]["normalized_value"] == 18.5
        chart_source, = chart["sources"]
        assert chart_source["status"] == "visual_only" and chart_source["method"] == "visual"
        assert chart_source["block_id"] == "p3_f1" and chart_source["region"]
        assert not chart_source["value_bboxes"]

    out = tmp_path / "csv"
    assert main(["export", "solar", str(tmp_path), str(out), "--db", str(db)]) == 0
    rows = {row["result_id"]: row for row in _csv(out / "results.csv")}
    assert rows["wrong"]["source_fragment"] == ""  # не подтверждено — цитата не выгружается
    assert rows["chart"]["source_fragment"] == "Figure 7"  # visual_only: подтверждённая подпись рисунка
    assert "21.1" in rows["fallback"]["source_fragment"]


@pytest.mark.parametrize("pce,missing_input", [("15", None), ("18", None), ("18", "FF"), ("18", "intensity_unit")])
def test_solar_validation_uses_extracted_measurement_power(tmp_path, monkeypatch, pce, missing_input):
    raw = document()
    metrics = [("Voc", "1000 ± 20", "mV"), ("Jsc", "20", "mA/cm2"),
               ("FF", "75", "%"), ("PCE", pce, "%")]
    fixture = answers()
    fixture["measurements"]["Measurement"][0].update(light_intensity=1000, intensity_unit="W/m2")
    if missing_input == "intensity_unit":
        fixture["measurements"]["Measurement"][0]["intensity_unit"] = None
    raw["blocks"][3]["text_pdf"] += " Irradiance was 1000 W/m2."
    results = []
    for metric, value, unit in metrics:
        if metric == missing_input:
            unit = None
        block_id = f"p3_{metric}"
        raw["blocks"].append(dict(block_id=block_id, kind="text", page=3, text=f"{metric} = {value} {unit}"))
        results.append(dict(result_id=metric, metric_name=metric, raw_value=value, raw_unit=unit,
                            device_id="DV1", measurement_id="MS1", aggregation="champion",
                            result_origin="primary", provenance=proof(block_id)))
    fixture["results"]["Result"] = results
    pdf_path = tmp_path / "DUMMY.pdf"
    _stage_fixture_pdf(raw, pdf_path, monkeypatch)
    from core import llm
    monkeypatch.setattr(llm, "create_client", lambda _: mock_client(fixture, []))
    db = tmp_path / "results.sqlite"
    assert main(["run", "solar", str(tmp_path), "--provider", "kie", "--db", str(db),
                 "--cache-dir", str(tmp_path / "cache")]) == 0
    with Store(db) as store:
        card = store.get_card("solar", "DUMMY", "Voc")
        assert card["fields"]["illumination_normalization"]["normalized"]["value"] == (None if missing_input == "intensity_unit" else 100)
        assert card["fields"]["illumination_normalization"]["raw"] == {"value": 1000, "unit": None if missing_input == "intensity_unit" else "W/m2"}
        assert card["fields"]["validation_context"]["measurement_id"] == "MS1"
        assert card["fields"]["raw_value"] == "1000"
        assert card["fields"]["normalized_value"] == 1
        assert card["fields"]["spread_value"] == 20
        assert card["fields"]["normalized_spread"] == pytest.approx(0.020)
        issues = store.list_issues("solar", "DUMMY", check_name="solar.pce_consistency")
        if missing_input:
            issue, = issues
            assert issue["status"] == "not_evaluable"
            assert issue["details"]["reason"] == ("incompatible_units" if missing_input == "FF" else "missing_value")
        elif pce == "15":
            assert not issues
        else:
            issue, = issues
            assert issue["status"] == "violation"
            assert issue["details"]["expected_pce"] == 15
            assert set(issue["record_ids"]) == {"Voc", "Jsc", "FF", "PCE"}
            assert any("PCE = 18" in (source["fragment"] or "") for source in issue["sources"])


@pytest.mark.parametrize("chunk_unit,tokenizer", [("words", None), ("tokens", "explicit-tokenizer-v1")])
@pytest.mark.parametrize(("overlap", "query_sets"), [(32, None), (256, ("Questions v1", "Questions v1")),
                                                     (32, ("Questions v1", "Questions v2"))])
def test_rag_validation_uses_extracted_configuration_and_protocol(tmp_path, monkeypatch, overlap, query_sets, chunk_unit, tokenizer):
    from core.models import load_schema
    from eval.score_extraction import read_gold

    raw = dict(domain="rag", publication_id="DUMMY", parser_version="fixture-1", sha256="synthetic",
               blocks=[dict(block_id="p1_x1", kind="text", page=1, section="Evaluation", text=(
                   "We evaluate retrieval-augmented generation on a benchmark dataset. "
                   "The system uses an embedding retriever. "
                   f"Chunks use 256 {chunk_unit} with an overlap of {overlap} {chunk_unit}. Tokenizer: {tokenizer}.")),
                   dict(block_id="p1_x2", kind="text", page=1, section="Evaluation", text="Recall@5 is 75%.")])
    fixture = {
        "publication_datasets_tasks": {
            "Publication": [dict(provenance=proof("p1_x1"))],
            "Dataset": [dict(dataset_id="DS1", dataset_version="1", data_split="test", provenance=proof("p1_x1"))],
            "Task": [dict(task_id="T1", provenance=proof("p1_x1"))],
        },
        "configurations": {"Configuration": [dict(config_id="C1", chunk_size=256, chunk_overlap=overlap,
                                                  chunk_unit=chunk_unit, tokenizer=tokenizer, provenance=proof("p1_x1"))]},
        "experiments": {"Experiment": [dict(experiment_id="E1", evaluation_protocol="fixed test split",
                                            provenance=proof("p1_x1"))]},
        "results": {"Result": [dict(result_id="R1", experiment_id="E1", config_id="C1", dataset_id="DS1",
                                    task_id="T1", raw_value="75", raw_unit="%", metric_name="Recall",
                                    metric_k=5, metric_variant="document", result_origin="primary",
                                    source_fragment="Recall@5 is 75%.", provenance=proof("p1_x2"))]},
    }
    if query_sets is not None:
        raw["blocks"].append(dict(block_id="p1_x3", kind="text", page=1, section="Evaluation",
                                  text="Recall@10 is 70%."))
        first, = fixture["results"]["Result"]
        first.update(query_set_id=query_sets[0], relevance_definition="Evidence-bearing documents")
        fixture["results"]["Result"].append(
            dict(first, result_id="R2", metric_k=10, raw_value="70", query_set_id=query_sets[1],
                 source_fragment="Recall@10 is 70%.", provenance=proof("p1_x3"))
        )
    pdf_path = tmp_path / "DUMMY.pdf"
    _stage_fixture_pdf(raw, pdf_path, monkeypatch)
    from core import llm
    monkeypatch.setattr(llm, "create_client", lambda _: mock_client(fixture, []))
    db = tmp_path / "results.sqlite"
    assert main(["run", "rag", str(tmp_path), "--provider", "kie", "--db", str(db),
                 "--cache-dir", str(tmp_path / "cache")]) == 0
    with Store(db) as store:
        card = store.get_card("rag", "DUMMY", "R1")
        assert card["fields"]["normalized_value"] == 0.75
        assert card["fields"]["metric_value"] == 0.75
        assert card["fields"]["metric_unit"] == "dimensionless"
        assert card["fields"]["raw_value"] == "75" and card["fields"]["raw_unit"] == "%"
        assert card["fields"]["validation_context"]["tokenizer"] == tokenizer
        assert card["sources"][0]["status"] == "verified"
        recall = store.list_issues("rag", "DUMMY", check_name="rag.recall_monotonicity")
        if query_sets is None:
            assert set(recall[0]["details"]["missing_context"]) == {"query_set_id", "relevance_definition"}
        else:
            assert card["fields"]["query_set_id"] == query_sets[0]
            assert card["fields"]["relevance_definition"] == "Evidence-bearing documents"
            violations = [issue for issue in recall if issue["status"] == "violation"]
            if query_sets[0] == query_sets[1]:
                assert len(violations) == 1
                assert set(violations[0]["record_ids"]) == {"R1", "R2"}
            else:
                assert not violations
        issues = store.list_issues("rag", "DUMMY", check_name="rag.chunk_overlap")
        if overlap == 32:
            assert not issues
        else:
            issue, = issues
            assert issue["status"] == "violation"
            assert issue["details"]["configuration_id"] == "C1"
            assert issue["record_ids"] == []
    out = tmp_path / "csv"
    assert main(["export", "rag", str(tmp_path), str(out), "--db", str(db)]) == 0
    assert _csv(out / "configurations.csv")[0]["chunk_overlap"] == str(overlap)
    result, *_ = read_gold(out, load_schema("rag"), {"DUMMY"})["Result"]
    assert {"query_set_id", "relevance_definition"}.isdisjoint(result)
    assert float(result["metric_value"]) == 0.75 and result["metric_unit"] == "dimensionless"
    if overlap == 256:
        issue, = [row for row in _csv(out / "issues.csv") if row["check_name"] == "rag.chunk_overlap"]
        assert "C1" in issue["description"]


def test_review_status_blocks_export(tmp_path):
    pdf = tmp_path / "DUMMY.pdf"
    pdf.touch()

    def cannot_extract(*_):
        pytest.fail("Articles awaiting a scope decision must not reach extraction")

    stages = Stages(
        "review-test", lambda article: Document(article, (Page(1, 100, 100),), ()),
        lambda _document: Decision(None, "missing scope evidence"),
        cannot_extract, cannot_extract, cannot_extract, cannot_extract,
    )
    db = tmp_path / "results.sqlite"
    with Store(db) as store:
        outcome = process_article(Article("solar", pdf), stages, store)
        assert outcome.status == "needs_review"
        assert store.attempts("solar", tmp_path)["DUMMY"]["message"] == "missing scope evidence"
    out = tmp_path / "csv"
    assert main(["export", "solar", str(tmp_path), str(out), "--db", str(db)]) == 1
    assert not out.exists()


@pytest.mark.parametrize("in_scope", [True, False])
def test_cli_retries_reviewed_scope_decisions_and_exports(tmp_path, monkeypatch, in_scope):
    from core import llm

    raw = document()
    raw["blocks"].append(dict(block_id="p3_x5", kind="text", page=3, section="Results",
                              text="This is a simulation-only study."))
    pdf_path = tmp_path / "DUMMY.pdf"
    _stage_fixture_pdf(raw, pdf_path, monkeypatch)
    fixture = answers()
    fixture[PASS_NAMES[3]]["Result"][-1]["extraction_status"] = "present_not_extractable"
    calls = []
    monkeypatch.setattr(llm, "create_client", lambda _provider: mock_client(fixture, calls))
    db = tmp_path / "results.sqlite"
    run = ["run", "solar", str(tmp_path), "--provider", "kie", "--db", str(db),
           "--cache-dir", str(tmp_path / "cache")]
    assert main(run) == 1
    with Store(db) as store:
        assert store.attempts("solar", tmp_path)["DUMMY"]["status"] == "needs_review"
    assert not calls

    reviews = tmp_path / "reviews.json"
    reason = "Reviewed the methods and results"
    reviews.write_text(json.dumps({"DUMMY": {
        "in_scope": in_scope, "reason": reason, "source_block_ids": ["p2_x1"],
    }}), encoding="utf-8")
    assert main([*run, "--failed-only", "--reviews", str(reviews)]) == 0
    with Store(db) as store:
        publication, = store.list_publications("solar", tmp_path)
        assert publication["fields"]["review_reason"] == reason
        assert publication["decision_blocks"] == ["p2_x1"]
    assert bool(calls) is in_scope

    out = tmp_path / "csv"
    assert main(["export", "solar", str(tmp_path), str(out), "--db", str(db)]) == 0
    publication, = _csv(out / "publications.csv")
    assert publication["in_scope"] == ("true" if in_scope else "false")
    assert publication["exclusion_reason"] == ("" if in_scope else reason)
    assert "review_reason" not in publication
