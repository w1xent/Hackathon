"""Комплект Solar (предметная область 1): профиль чекера alnum и локаторы таблиц."""
import importlib.util
import json
import re

import pandas as pd
import pytest

from core.ground import PdfDoc, ground
from core.parse import find_labeled, load_parsed
from core.pdftext import Rect

from .conftest import ROOT, need

SOLAR = ROOT / "data" / "packs" / "solar"


@pytest.fixture(scope="module")
def solar_dev():
    return need(SOLAR / "dev")


@pytest.fixture(scope="module")
def solar_checker():
    path = need(SOLAR / "tools" / "check_submission.py")
    spec = importlib.util.spec_from_file_location("solar_check", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_quote_found_by_us_but_not_by_checker_is_flagged(solar_dev):
    # В PDF «mA/cm 2» с отделённым индексом; pypdf (единственный движок чекера) цитату не даёт
    d = PdfDoc(solar_dev / "D003.pdf", checker="alnum")
    r = ground(d, 6, "a JSC of 24.89 mA/cm2", "24.89")
    assert r.rects and r.value_in_fragment
    assert r.checker_ok is False and "checker_mismatch" in r.reasons and r.status == "needs_review"


def test_supplementary_reference(solar_dev):
    d = PdfDoc(solar_dev / "D001.pdf", checker="alnum")
    r = ground(d, 5, "Supplementary Table S2", "1.2")
    assert r.reasons == ["supplementary_reference"]


@pytest.mark.data
def test_checker_ok_matches_solar_checker(solar_checker, solar_dev):
    """Для каждой цитаты эталона, которую проверяет чекер Solar, наш checker_ok совпадает с его решением."""
    from pypdf import PdfReader

    gold = need(SOLAR / "dev_gold")
    rows = []
    for t in ("results", "issues"):
        df = pd.read_csv(gold / f"{t}.csv", dtype=str, keep_default_na=False)
        rows += list(df[["publication_id", "source_page", "source_fragment"]].itertuples(index=False))
    pages, docs, bad, n = {}, {}, [], 0
    for pid, page, frag in set(rows):
        frag = frag.strip()
        if not frag or not page or re.match(r"^(Table|TABLE|Supplementary)", frag):
            continue  # чекер такие строки не проверяет
        if pid not in pages:
            pages[pid] = [solar_checker.norm(p.extract_text() or "") for p in PdfReader(solar_dev / f"{pid}.pdf").pages]
            docs[pid] = PdfDoc(solar_dev / f"{pid}.pdf", checker="alnum")
        k = int(float(page))
        theirs = 1 <= k <= len(pages[pid]) and solar_checker.norm(frag) in pages[pid][k - 1]
        ours = ground(docs[pid], k, frag, search_other_pages=False).checker_ok
        n += 1
        if bool(ours) != theirs:
            bad.append((pid, page, frag[:50], ours, theirs))
    assert n > 100 and not bad, bad[:10]


def test_table_locator_row_value(solar_dev):
    parsed = load_parsed("solar", "dev", "D004", ROOT / "data" / "parsed")
    if parsed is None:
        pytest.skip("нет кэша разбора Solar D004")
    t = find_labeled(parsed, 11, "Table 2", "t")
    assert t is not None
    d = PdfDoc(solar_dev / "D004.pdf", ocr_pages=None, checker="alnum")
    r = ground(d, 11, "Table 2, строка [24]", "13.1", kind="table", hint=Rect(11, *t["bbox"]))
    assert r.value_where == "row" and r.value_rects and r.rects
    assert r.status == "verified", r.reasons


@pytest.mark.parametrize("frag,spec", [
    ("Table 2, строка [24]", {"table": "Table 2", "row": "[24]", "col": None}),
    ("Table 3, столбец 40Ge", {"table": "Table 3", "row": None, "col": "40Ge"}),
    ("Table 2, столбец PCE(AVG), Spiro-OMeTAD", {"table": "Table 2", "row": "Spiro-OMeTAD", "col": "PCE(AVG)"}),
    ("Table 2, строка FTO/ZnO (50 nm)/ITO (повтор строки Table 1)",
     {"table": "Table 2", "row": "FTO/ZnO (50 nm)/ITO", "col": None}),
    ("Table 1: Main results", None),
])
def test_parse_locator(frag, spec):
    from core.ground import parse_locator
    assert parse_locator(frag) == spec


def test_spaced_caption_label():
    from core.parse import unspace_caps
    assert unspace_caps("T A B L E 1 Composition of CIGS") == "TABLE 1 Composition of CIGS"


def test_grid_locator_with_unmerged_row_label(solar_dev):
    """«Spiro-OMeTAD Reverse»: Docling не объединил ячейку метки — строку Reverse находим протяжкой вниз."""
    parsed = load_parsed("solar", "dev", "D005", ROOT / "data" / "parsed")
    if parsed is None:
        pytest.skip("нет кэша разбора Solar D005")
    t = find_labeled(parsed, 6, "Table 2", "t")
    d = PdfDoc(solar_dev / "D005.pdf", checker="alnum")
    r = ground(d, 6, "Table 2, строка Spiro-OMeTAD Reverse", "25.51", kind="table", table=t)
    assert r.status == "verified" and r.value_where == "cell" and r.block_id.endswith("_r2c2")
    r2 = ground(d, 6, "Table 2, строка Spiro-OMeTAD Reverse", "25.50", kind="table", table=t)
    assert r2.status == "needs_review"  # 25.50 — значение строки Forward


@pytest.mark.data
def test_no_false_verified_against_solar_checker(solar_dev):
    """Сверка по каждой записи эталона: ни одного verified, которое официальный чекер не засчитает."""
    from eval.checker_agreement import main as agreement
    gold = need(SOLAR / "dev_gold")
    assert agreement([str(gold), "--domain", "solar", "--set", "dev"]) == 0


@pytest.mark.data
def test_completeness_counts_records_without_source_and_missing(solar_dev, tmp_path, capsys):
    """Одна подтверждённая запись из трёх — не 100 %: записи без цитаты и пропущенные значения
    эталона входят в знаменатель."""
    import csv

    from eval.checker_agreement import main as agreement
    gold = need(SOLAR / "dev_gold")
    rows = list(csv.DictReader((gold / "results.csv").open(encoding="utf-8-sig")))
    pick = [dict(r) for r in rows if r["publication_id"] == "D001" and r["source_fragment"].startswith("the best")][:3]
    for r in pick[1:]:
        r["source_fragment"] = r["source_page"] = ""
    sub = tmp_path / "sub"
    sub.mkdir()
    with (sub / "results.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(pick)
    agreement([str(sub), "--domain", "solar", "--set", "dev", "--gold", str(gold)])
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert summary["output_records"] == 3 and summary["verified"] == 1 and summary["expected"] == 653
