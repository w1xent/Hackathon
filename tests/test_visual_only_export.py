"""visual_only и рамка рисунка сохраняются на всех путях: привязка -> адаптер -> SQLite/карточка ->
выгрузка CSV, и в рабочем конвейере, и при воспроизведении эталона (dev_gold)."""
import csv
from collections import Counter

import pytest

from core import adapter
from core.contracts import Article, ArticleResult, Decision, Record, Review, Source
from core.store import Store

from .conftest import ROOT

SOLAR_DEV = ROOT / "data" / "packs" / "solar" / "dev"


def _need(path):
    if not path.exists():
        pytest.skip(f"нет данных: {path}")
    return path


# ---------------------------------------------------------------- адаптер

def _doc():
    from core.contracts import Document, Page
    return Document(Article("solar", ROOT / "X.pdf"), (Page(1, 600, 800),), ())


@pytest.mark.parametrize("checker_ok,ground_fragment,record_fragment,expected", [
    (True, "Figure 3", None, "Figure 3"),        # подпись, проверенная ground, — выгружается
    (True, "Figure 3", "made-up quote", "Figure 3"),  # текст записи (LLM) не подменяет проверенный
    (True, None, "made-up quote", None),         # проверенного текста нет — ничего не подставляем
    (None, "Figure 3", None, None),              # чекер не подтвердил — не выгружается
    (False, "Figure 3", None, None),
])
def test_adapter_exports_only_ground_checked_fragment(checker_ok, ground_fragment, record_fragment, expected):
    g = {"status": "visual_only", "page": 1, "engine": "pymupdf", "checker_ok": checker_ok,
         "fragment": ground_fragment,
         "rects": [{"page": 1, "x0": 10, "y0": 10, "x1": 60, "y1": 20}], "bbox_source": "pdf_words",
         "bbox_precision": "word", "reasons": ["figure_visual_only"],
         "region": {"page": 1, "x0": 50, "y0": 100, "x1": 400, "y1": 500}}
    row = {"source_page": "1", "source_fragment": record_fragment, "source_figure": "Figure 3"}
    src = adapter._source(row, g, _doc())
    assert src.status == "visual_only" and src.method == "visual"
    assert src.region == (50, 100, 400, 500) and src.figure == "Figure 3"
    assert src.fragment == expected


# ---------------------------------------------------------------- SQLite, карточка и CSV

def test_visual_only_and_region_survive_store_and_csv(tmp_path):
    from cli import main
    corpus = tmp_path / "dev"
    corpus.mkdir()
    (corpus / "D001.pdf").touch()
    from core.contracts import Document, Page
    document = Document(Article("solar", corpus / "D001.pdf"), (Page(1, 600, 800),), ())
    src = Source(1, fragment="Figure 3", figure="Figure 3", method="visual", status="visual_only",
                 bboxes=((10, 10, 60, 20),), region=(50, 100, 400, 500), checker_ok=True,
                 reasons=("figure_visual_only",), bbox_precision="word", bbox_exact=True)
    record = Record("results", "R1", {"raw_value": "5.25", "extraction_status": "extracted"}, (src,))
    db = tmp_path / "db.sqlite"
    with Store(db) as store:
        store.replace_article(ArticleResult(document, Decision(True), Review((record,), ())), "v", "pipeline")
        card = store.get_card("solar", "D001", "R1", pdf_dir=corpus)["sources"][0]
    assert card["status"] == "visual_only" and card["region"] == [50, 100, 400, 500]
    assert card["bboxes"] == [[10, 10, 60, 20]] and card["figure"] == "Figure 3"
    out = tmp_path / "csv"
    assert main(["export", "solar", str(corpus), str(out), "--db", str(db)]) == 0
    row = next(csv.DictReader((out / "results.csv").open(encoding="utf-8")))
    assert row["source_figure"] == "Figure 3" and row["source_fragment"] == "Figure 3" and row["source_page"] == "1"


# ---------------------------------------------------------------- воспроизведение эталона

def _replay(pub, monkeypatch=None, no_cache=False):
    from core import dev_gold
    dev = _need(SOLAR_DEV)
    if no_cache:  # dev_gold читает кэш через core.batch.Grounder — подменяем в обоих модулях
        monkeypatch.setattr("core.parse.load_parsed", lambda *a, **k: None)
        monkeypatch.setattr("core.batch.load_parsed", lambda *a, **k: None)
    stages = dev_gold.build("solar", dev)
    article = Article("solar", dev / f"{pub}.pdf")
    document = stages.parse(article)
    decision = stages.screen(document)
    return stages.verify(document, stages.extract(document, decision)).records


@pytest.mark.data
def test_dev_gold_replay_uses_role2_grounding(tmp_path):
    """Повтор эталона подтверждает источники тем же Grounder: есть visual_only с рамкой рисунка."""
    from core.parse import load_parsed
    if load_parsed("solar", "dev", "D018", ROOT / "data" / "parsed") is None:
        pytest.skip("нет кэша разбора Solar D018")
    records = _replay("D018")  # в D018 значения с рисунков на той же странице, что и рисунок
    st = Counter(r.sources[0].status for r in records if r.sources)
    assert st["visual_only"] > 0 and st["verified"] > 0
    vis = [r.sources[0] for r in records if r.sources and r.sources[0].status == "visual_only"]
    assert any(s.region for s in vis) and all(s.method == "visual" and s.figure for s in vis)
    assert all(s.fragment for s in vis)  # указатель эталона для CSV сохранён


@pytest.mark.data
def test_dev_gold_replay_falls_back_without_parse_cache(monkeypatch):
    records = _replay("D020", monkeypatch, no_cache=True)
    st = Counter(r.sources[0].status for r in records if r.sources)
    assert "visual_only" not in st and set(st) <= {"verified", "needs_review"}  # упрощённая проверка


@pytest.mark.data
def test_dev_gold_replay_scan_requires_tesseract(monkeypatch):
    """Повтор эталона на скане RAG: без Tesseract ни одного verified/visual_only (строгое правило)."""
    from core import dev_gold, tesseract
    from core.parse import load_parsed
    dev = _need(ROOT / "data" / "packs" / "rag" / "dev")
    if load_parsed("rag", "dev", "D021", ROOT / "data" / "parsed") is None:
        pytest.skip("нет кэша разбора RAG D021")
    monkeypatch.setattr(tesseract, "available", lambda: False)
    stages = dev_gold.build("rag", dev, reader=lambda article: adapter._document(
        article, load_parsed("rag", "dev", "D021", ROOT / "data" / "parsed")))
    document = stages.parse(Article("rag", dev / "D021.pdf"))
    records = stages.verify(document, stages.extract(document, stages.screen(document))).records
    st = Counter(r.sources[0].status for r in records if r.sources)
    assert st and set(st) == {"needs_review"}, st
