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


@pytest.mark.data
@pytest.mark.parametrize("domain,min_year,min_author_recall", [("rag", 18, 0.75), ("solar", 21, 0.80)])
def test_bibliography_against_gold(domain, min_year, min_author_recall):
    pack = ROOT / "data" / "packs" / domain
    if not (pack / "dev_gold").exists():
        pytest.skip(f"нет эталона {domain}")
    g = pd.read_csv(pack / "dev_gold" / "publications.csv", dtype=str, keep_default_na=False)
    years = hit = total = 0
    for row in g.itertuples(index=False):
        r = extract(pathlib.Path(pack / "dev" / f"{row.publication_id}.pdf"),
                    load_parsed(domain, "dev", row.publication_id, ROOT / "data" / "parsed"))
        years += str(r["year"]) == row.year
        gold = [n.split()[0] if domain == "solar" else n.split()[-1]
                for n in row.authors.split(";") if n.strip() and "et al" not in n]
        ours = {_fold(n.split()[-1]) for n in r["authors_list"] if n.split()}
        hit += sum(_fold(s) in ours for s in gold)
        total += len(gold)
    assert years >= min_year
    assert hit / total >= min_author_recall
