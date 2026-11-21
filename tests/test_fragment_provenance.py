"""В CSV попадает только цитата, которую проверила привязка роли 2 и засчитает чекер. Проверка через
рабочий конвейер: LLM (заглушка) -> извлечение -> привязка -> адаптер -> SQLite -> CSV."""
from cli import main
from core import adapter
from core.contracts import Article
from core.pipeline import process_article
from core.store import Store

from .test_core_integration import _csv, _stage_fixture_pdf
from .test_role3_extract import answers, document, mock_client, proof

FABRICATED = "The champion device reached a record PCE of 99.9 % in our lab."


def _run(tmp_path, monkeypatch, results):
    raw = document()
    raw["blocks"].extend([
        dict(block_id="p3_c2", kind="caption", page=3, text="Figure 7. Stability curve.", caption_of="p3_f1"),
        dict(block_id="p3_f1", kind="picture", page=3, text="Stability plot", label="Figure 7", caption_ids=["p3_c2"]),
    ])
    pdf_path = tmp_path / "DUMMY.pdf"
    _stage_fixture_pdf(raw, pdf_path, monkeypatch)
    fixture = answers()
    fixture["results"]["Result"] = results
    stages = adapter.build("solar", tmp_path, cache_dir=tmp_path / "cache", client=mock_client(fixture, []))
    db = tmp_path / "results.sqlite"
    with Store(db) as store:
        outcome = process_article(Article("solar", pdf_path), stages, store)
        assert outcome.status == "ok", outcome
        cards = {r["result_id"]: store.get_card("solar", "DUMMY", r["result_id"])["sources"][0] for r in results}
    out = tmp_path / "csv"
    assert main(["export", "solar", str(tmp_path), str(out), "--db", str(db)]) == 0
    return cards, {row["result_id"]: row for row in _csv(out / "results.csv")}


BASE = dict(metric_name="PCE", raw_value="21.1", raw_unit="%", result_origin="primary")


def test_chart_exports_verified_caption_whatever_the_model_quoted(tmp_path, monkeypatch):
    cards, rows = _run(tmp_path, monkeypatch, [
        {**BASE, "result_id": "chart_no_quote", "raw_value": "18.5", "source_figure": "Figure 7",
         "provenance": proof("p3_f1")},
        {**BASE, "result_id": "chart_fake_quote", "raw_value": "18.5", "source_figure": "Figure 7",
         "source_fragment": FABRICATED, "provenance": proof("p3_f1")},
    ])
    for rid in ("chart_no_quote", "chart_fake_quote"):
        assert cards[rid]["status"] == "visual_only" and cards[rid]["checker_ok"] is True
        assert cards[rid]["fragment"] == "Figure 7" and cards[rid]["region"]
        assert rows[rid]["source_fragment"] == "Figure 7" and rows[rid]["source_figure"] == "Figure 7"
        assert FABRICATED not in rows[rid].values()


def test_text_value_exports_grounded_quote_not_model_text(tmp_path, monkeypatch):
    cards, rows = _run(tmp_path, monkeypatch, [
        {**BASE, "result_id": "text_fake_quote", "source_fragment": FABRICATED, "provenance": proof("p3_x1")},
    ])
    card, row = cards["text_fake_quote"], rows["text_fake_quote"]
    assert card["status"] == "verified" and card["fragment_source"] == "suggested"
    assert "21.1" in row["source_fragment"] and row["source_fragment"] != FABRICATED
    assert FABRICATED not in row.values()


def test_unconfirmed_value_exports_no_quote_even_if_model_gave_one(tmp_path, monkeypatch):
    cards, rows = _run(tmp_path, monkeypatch, [
        {**BASE, "result_id": "wrong_fake_quote", "source_fragment": FABRICATED, "provenance": proof("p3_x2")},
    ])
    assert cards["wrong_fake_quote"]["status"] == "needs_review"
    assert rows["wrong_fake_quote"]["source_fragment"] == ""
