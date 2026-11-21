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


# ---------------------------------------------------------------- P1: служебные заголовки, формат Solar, сканы

from core.bibliography import _COUNTRY_TAIL, junk_title  # noqa: E402


@pytest.mark.parametrize("title,junk", [
    ("cm4c02530 1..10", True), ("fenrg-2021-692059 1..7", True), ("degruyter_htmp_htmp-2021-0047 439..445 ++", True),
    ("PathTowardHigh-EﬃciencyCZTSSolar CellswithBuﬀerLayerOptimization", True), ("Microsoft Word - draft", True),
    ("Band Gap Narrowing in Lead-Halide Perovskites by Dynamic Defect Self-Doping", False),
    ("MoRSE: Bridging the Gap in Cybersecurity", False),
])
def test_junk_titles(title, junk):
    assert junk_title(title) is junk


def test_solar_author_format_particles_and_caps():
    assert format_authors(["Elena Del Canale", "Jia-Ahn Pan", "D. WIDHIYANURIYAWAN"], "surname_initials") == \
        "Del Canale E.; Pan J.-A.; Widhiyanuriyawan D."


@pytest.mark.parametrize("page", [
    "2605.14488v1 [cs.AI] 14 May 2026\nDeepchecks", "14 May 2026 [cs.AI] 2605.14488v!\nDeepchecks"])
def test_arxiv_stamp_year(page):
    assert publication_year(page, "", None) == (2026, "arxiv_stamp")


def test_affiliation_line_with_country():
    assert _COUNTRY_TAIL.search("} Deepchecks, Ramat Gan, Israel")
    assert not _COUNTRY_TAIL.search("Israel Cohen, Dana Levi")


@pytest.mark.data
def test_solar_d006_title_and_authors():
    pdf = ROOT / "data" / "packs" / "solar" / "dev" / "D006.pdf"
    if not pdf.exists():
        pytest.skip("нет Solar D006")
    parsed = load_parsed("solar", "dev", "D006") or {"domain": "solar", "blocks": []}
    r = extract(pdf, parsed)
    assert r["title"].startswith("Band Gap Narrowing in Lead-Halide Perovskites") and r["title_source"] == "layout"
    assert r["authors"] == "Shi Y.; Chu W.; Zhang L.; Wang B.; Saidi W.A.; Zhao J.; Prezhdo O.V."
    assert r["missing_reasons"] == {}


@pytest.mark.data
def test_rag_d021_scan_title_year_authors(rag_dev):
    from core import tesseract
    if not tesseract.available():
        pytest.skip("Tesseract не установлен")
    r = extract(rag_dev / "D021.pdf", load_parsed("rag", "dev", "D021"))
    assert r["title"] == "Deepchecks: Evaluating Retrieval-Augmented Generation (RAG)"
    assert r["title_source"] == "tesseract_layout" and (r["year"], r["year_source"]) == (2026, "arxiv_stamp")
    names = r["authors"].split("; ")
    assert names[0] == "Assaf Gerner" and "Jonatan Liberman" in names and names[-1] == "Lior Rokach"
    assert not any(n in names for n in ("Generation RAG", "Israel", "Deepchecks"))
    assert r["missing_reasons"] == {"doi": "doi_not_found_in_metadata_or_text"}
