"""Наша привязка согласована с tools/check_submission.py организаторов."""
import importlib.util

import pandas as pd
import pymupdf
import pytest

from core.ground import PdfDoc, ground
from core.textnorm import norm_text

from .conftest import RAG, need


@pytest.fixture(scope="module")
def checker():
    path = need(RAG / "tools" / "check_submission.py")
    spec = importlib.util.spec_from_file_location("check_submission", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("s", [
    "retrie-\nval", "a-\nb-\nc", "x -\n y", "ﬁ­le  \t\n end", "M ̨adry ̄a", "1-\n2", "word- \n\nnext",
])
def test_norm_identical_on_samples(checker, s):
    assert norm_text(s) == checker.norm(s)


def test_norm_identical_on_all_dev_pages(checker, rag_dev):
    for pdf in sorted(rag_dev.glob("*.pdf")):
        with pymupdf.open(pdf) as d:
            for p in d:
                t = p.get_text()
                assert norm_text(t) == checker.norm(t), (pdf.stem, p.number + 1)


@pytest.mark.data
def test_checker_ok_matches_checker_on_gold(checker, rag_dev, rag_gold):
    """Для каждой цитаты эталона на текстовой странице наш checker_ok совпадает с решением чекера."""
    pages = {}
    r = pd.read_csv(rag_gold / "results.csv", dtype=str, keep_default_na=False,
                    usecols=["publication_id", "source_page", "source_fragment"]).drop_duplicates()
    docs = {}
    bad = []
    for pid, page, frag in r.itertuples(index=False):
        if pid not in pages:
            pages[pid] = [[checker.norm(t) for t in v] for v in checker.read_pages(rag_dev / f"{pid}.pdf")]
            docs[pid] = PdfDoc(rag_dev / f"{pid}.pdf")
        n = int(page)
        if not any(pages[pid][n - 1]):
            continue  # скан: чекер без --ocr цитату не проверяет
        theirs = any(checker.norm(frag) in t for t in pages[pid][n - 1])
        ours = ground(docs[pid], n, frag, search_other_pages=False).checker_ok
        if ours != theirs:
            bad.append((pid, page, frag[:40], ours, theirs))
    assert not bad, bad[:10]


@pytest.mark.data
def test_checker_accepts_gold(checker, rag_dev, rag_gold):
    """Эталон проходит чекер без ошибок; без OCR не найдены только цитаты на сканах."""
    rep = checker.validate(rag_gold, rag_dev, RAG / "submission_template" / "schema.json")
    assert rep["errors"] == []
    assert all("no text layer" in w for w in rep["warnings"] if "quote not found" in w)


@pytest.mark.data
def test_tesseract_checker_ok_matches_checker_on_scans(checker, rag_dev, rag_gold):
    """Сканы: наш checker_ok через Tesseract совпадает с чекером --ocr (те же 300 dpi, eng, psm 3)."""
    from core import tesseract
    if not tesseract.available():
        pytest.skip("Tesseract не установлен")
    exe = tesseract.executable()
    r = pd.read_csv(rag_gold / "results.csv", dtype=str, keep_default_na=False,
                    usecols=["publication_id", "source_page", "source_fragment"]).drop_duplicates()
    r = r[r.publication_id == "D021"].head(60)  # один скан, чтобы тест был быстрым
    pages = [[checker.norm(t) for t in v] for v in checker.read_pages_with_ocr(rag_dev / "D021.pdf", exe)]
    doc = PdfDoc(rag_dev / "D021.pdf")
    bad = []
    for pid, page, frag in r.itertuples(index=False):
        n = int(page)
        theirs = any(checker.norm(frag) in t for t in pages[n - 1])
        if doc.ocr_checker_ok(n, frag) != theirs:
            bad.append((page, frag[:40]))
    assert not bad, bad[:10]
