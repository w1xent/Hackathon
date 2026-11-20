"""Библиография: год по каскаду источников, авторы, сверка с эталонами dev."""
import pathlib
import re
import unicodedata

import pandas as pd
import pytest

from core.bibliography import extract, format_authors, publication_year
from core.parse import load_parsed

from .conftest import ROOT


@pytest.mark.parametrize("page,xmp,doi,year,src", [
    ("Published: January 6, 2025\n2026 Downloaded from wiley", "", None, 2025, "published_line"),
    ("Accepted 9 February 2024\nPublished 23 March 2024", "", None, 2024, "published_line"),
    ("", "<prism:publicationDate>09/08/2021</prism:publicationDate>", None, 2021, "xmp_publication_date"),
    ("Sol. RRL 2022, 6, 2100909\n2367198x, 2022, 1, Downloaded from https://x", "", None, 2022, "citation_line"),
    ("Findings of the Association", "", "10.18653/2026.findings-emnlp.1242", 2026, "doi"),
    ("arXiv:2502.19280v2 [cs.LG] 9 Apr 2026", "", None, 2025, "arxiv_id"),
])
def test_publication_year_cascade(page, xmp, doi, year, src):
    assert publication_year(page, xmp, doi) == (year, src)


def test_format_authors_styles():
    names = ["Hong Wei", "Shih-Chi Yang", "Alex J. Lopez-Garcia"]
    assert format_authors(names) == "Hong Wei; Shih-Chi Yang; Alex J. Lopez-Garcia"
    assert format_authors(names, "surname_initials") == "Wei H.; Yang S.-C.; Lopez-Garcia A.J."


def _fold(s):
    return re.sub(r"[^a-z]", "", unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower())


def _first_page_readable(pdf: pathlib.Path, parsed: dict | None) -> bool:
    """Есть ли чем прочитать первую страницу: текстовый слой, OCR из кэша разбора или Tesseract."""
    import pymupdf

    from core import tesseract
    with pymupdf.open(pdf) as d:
        if d[0].get_text().strip():
            return True
    return bool(parsed and parsed.get("ocr_pages", {}).get("1", {}).get("words")) or tesseract.available()


@pytest.mark.data
@pytest.mark.parametrize("domain,min_year,min_author_recall", [("rag", 18, 0.90), ("solar", 21, 0.85)])
def test_bibliography_against_gold(domain, min_year, min_author_recall):
    """Полнота фамилий считается по статьям, у которых первую страницу есть чем прочитать. Скан без
    кэша OCR и без Tesseract исключается явно: это не ошибка извлечения, а отсутствие источника текста.
    Измерено (21.11.2026): RAG 99,2 % с кэшем, 96,9 % без кэша с Tesseract, 100 % (109/109) без обоих;
    Solar 90,0 % во всех режимах."""
    pack = ROOT / "data" / "packs" / domain
    if not (pack / "dev_gold").exists():
        pytest.skip(f"нет эталона {domain}")
    g = pd.read_csv(pack / "dev_gold" / "publications.csv", dtype=str, keep_default_na=False)
    years = hit = total = 0
    unreadable, missed = [], []
    for row in g.itertuples(index=False):
        pdf = pathlib.Path(pack / "dev" / f"{row.publication_id}.pdf")
        parsed = load_parsed(domain, "dev", row.publication_id, ROOT / "data" / "parsed")
        r = extract(pdf, parsed)
        years += str(r["year"]) == row.year
        if not _first_page_readable(pdf, parsed):
            unreadable.append(row.publication_id)
            continue
        gold = [n.split()[0] if domain == "solar" else n.split()[-1]
                for n in row.authors.split(";") if n.strip() and "et al" not in n]
        ours = {_fold(n.split()[-1]) for n in r["authors_list"] if n.split()}
        h = sum(_fold(s) in ours for s in gold)
        hit += h
        total += len(gold)
        if h < len(gold):
            missed.append(f"{row.publication_id} {h}/{len(gold)}")
    if not unreadable:  # год проверяем только когда все первые страницы читаемы
        assert years >= min_year
    assert total and hit / total >= min_author_recall, \
        f"{hit}/{total}={hit / max(1, total):.1%}; пропуски: {missed}; исключены нечитаемые сканы: {unreadable}"


@pytest.mark.parametrize("line,names", [
    # номера аффилиаций «1,2,3» не считаются отдельными «именами» (D011, D012)
    ("Ke Yang1,2,3, Shuguang Yuan1,2,3*, Jing Yu1,2,3, Chi Chen1,2,3",
     ["Ke Yang", "Shuguang Yuan", "Jing Yu", "Chi Chen"]),
    ("Huiling Ge1,2,3, Zhiguo Shi1,2,3,*, Yungui Nie1,2,3", ["Huiling Ge", "Zhiguo Shi", "Yungui Nie"]),
    # символы сносок ∥ § ¶ ∗ † ‡ вычищаются (D016)
    ("Ryan C. Barron†‡∥, Vesselin Grantcharov§∥, Selma Wanna∗¶, Maksim E. Eren∗‡,",
     ["Ryan C. Barron", "Vesselin Grantcharov", "Selma Wanna", "Maksim E. Eren"]),
    ("Charles Nicholas‡∗, Kim Ø. Rasmussen†, Cynthia Matuszek‡∗, and Boian S. Alexandrov†",
     ["Charles Nicholas", "Kim Ø. Rasmussen", "Cynthia Matuszek", "Boian S. Alexandrov"]),
])
def test_author_line_cleanup(line, names):
    from core.bibliography import _name_parts, _split_names
    assert _split_names(line) == names
    assert len(_name_parts(line)) == len(names)


@pytest.mark.data
@pytest.mark.parametrize("pub,expected", [
    ("D003", {"han", "kim", "park", "newman", "kotha", "jung", "zou", "choi"}),  # «Synthetic» в аннотации
    ("D007", {"jeong", "baek", "cho", "hwang", "park"}),                         # авторы в одной строке-сетке
    ("D011", {"yang", "yuan", "yu", "chen"}),
    ("D016", {"barron", "grantcharov", "wanna", "eren", "bhattarai", "solovyev"}),
])
def test_page1_authors_regressions(rag_dev, pub, expected):
    """Без кэша разбора и без метаданных: авторы берутся со страницы под блоком названия."""
    r = extract(pathlib.Path(rag_dev / f"{pub}.pdf"), None)
    assert expected <= {_fold(n.split()[-1]) for n in r["authors_list"]}
