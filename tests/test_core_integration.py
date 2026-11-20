import csv
from pathlib import Path

import pytest

from cli import main
from core import adapter
from core.contracts import Article, ArticleResult, Decision, Document, Issue, Page, Record, Review, Source
from core.pipeline import Stages, process_article
from core.store import Store

from .test_role3_extract import PASS_NAMES, answers, document, mock_client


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


def test_production_adapter_runs_grounding_normalization_and_export(tmp_path, monkeypatch):
    import pymupdf

    from core import parse
    from core.filter import load_filter

    raw = document()
    pdf_path = tmp_path / "DUMMY.pdf"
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
    assert load_filter("solar").classify(raw).in_scope is True
    monkeypatch.setattr(parse, "parser_version", lambda: raw["parser_version"])
    monkeypatch.setattr(parse, "parse_cached", lambda *args, **kwargs: raw)
    fixture = answers()
    candidates = fixture[PASS_NAMES[3]]["Result"]
    candidates[-1]["extraction_status"] = "present_not_extractable"
    candidates[1]["raw_unit"] = "%"
    stages = adapter.build("solar", tmp_path, cache_dir=tmp_path / "cache", client=mock_client(fixture, []))
    db = tmp_path / "results.sqlite"
    with Store(db) as store:
        outcome = process_article(Article("solar", pdf_path), stages, store)
        assert outcome.status == "ok", outcome
        card = store.get_card("solar", "DUMMY", "R2")
        assert card["fields"]["normalized_value"] == 21.1
        assert card["sources"][0]["status"] == "verified"
        assert card["sources"][0]["checker_ok"] is True
    out = tmp_path / "csv"
    assert main(["export", "solar", str(tmp_path), str(out), "--db", str(db)]) == 0
    row = next(row for row in _csv(out / "results.csv") if row["result_id"] == "R2")
    assert row["source_page"] == "3" and "21.1" in row["source_fragment"]
    assert _csv(out / "measurements.csv")[0]["device_id"] == "DV1"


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
