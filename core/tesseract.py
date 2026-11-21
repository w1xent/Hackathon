"""Tesseract как дополнительная проверка цитат на сканах (страницы без текстового слоя).

Основное распознавание остаётся за RapidOCR (через Docling, с координатами строк).
Tesseract нужен, чтобы заранее знать, засчитает ли цитату проверяющий скрипт RAG
(`check_submission.py --ocr`): параметры совпадают с ним — рендер страницы PyMuPDF в
300 dpi, `tesseract <png> stdout -l eng --psm 3`, та же нормализация текста.

Tesseract — необязательная системная зависимость. Путь: переменная TESSERACT_CMD,
затем PATH, затем стандартная папка установки в Windows. Если его нет, available() == False
и проверка на сканах не выполняется (checker_ok = None).

Результаты кэшируются в data/cache/tesseract/<sha256 PDF[:16]>/p<страница>_<lang>_<dpi>.txt.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import pymupdf

DEFAULT_DPI = 300
DEFAULT_LANG = "eng"
CACHE_DIR = Path(os.environ.get("VINITI_TESSERACT_CACHE", "data/cache/tesseract"))
_WIN_DEFAULTS = [r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                 r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"]


@lru_cache(maxsize=1)
def executable() -> str | None:
    cand = [os.environ.get("TESSERACT_CMD"), shutil.which("tesseract"), *_WIN_DEFAULTS]
    for c in cand:
        if c and Path(c).exists() or (c and shutil.which(c)):
            return c
    return None


def available() -> bool:
    return executable() is not None


def tessdata_dir() -> str | None:
    """Каталог языковых моделей Tesseract (для OCR через PyMuPDF, которому нужен явный путь):
    TESSDATA_PREFIX, иначе tessdata рядом с найденным tesseract.exe."""
    env = os.environ.get("TESSDATA_PREFIX")
    if env and Path(env).exists():
        return env
    exe = executable()
    if exe:
        cand = Path(shutil.which(exe) or exe).resolve().parent / "tessdata"
        if cand.exists():
            return str(cand)
    return None


@lru_cache(maxsize=1)
def version() -> str | None:
    exe = executable()
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "--version"], capture_output=True, encoding="utf-8", errors="replace", timeout=30)
        return (out.stdout or out.stderr).splitlines()[0].strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _pdf_key(pdf: Path) -> str:
    h = hashlib.sha256()
    with pdf.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def page_text(pdf: str | Path, page: int, lang: str = DEFAULT_LANG, dpi: int = DEFAULT_DPI,
              cache_dir: Path | None = None) -> str | None:
    """Текст страницы (с 1) от Tesseract или None, если Tesseract недоступен или упал.
    Совпадает побайтно с тем, что видит check_submission.py --ocr (проверено)."""
    res = _run(pdf, page, lang, dpi, cache_dir)
    return None if res is None else res[0]


def page_words(pdf: str | Path, page: int, lang: str = DEFAULT_LANG, dpi: int = DEFAULT_DPI,
               cache_dir: Path | None = None) -> list[dict] | None:
    """Слова Tesseract с координатами в PDF points (левый верхний угол, система отображаемой
    страницы): {x0, y0, x1, y1, text, line, conf}. Того же запуска, что и page_text."""
    res = _run(pdf, page, lang, dpi, cache_dir)
    if res is None:
        return None
    k = 72.0 / dpi
    words = []
    for row in res[1].splitlines()[1:]:
        f = row.split("\t")
        if len(f) < 12 or f[0] != "5" or not f[11].strip():
            continue
        left, top, w, h = (int(x) for x in f[6:10])
        words.append({"x0": round(left * k, 2), "y0": round(top * k, 2), "x1": round((left + w) * k, 2),
                      "y1": round((top + h) * k, 2), "text": f[11], "line": [int(f[2]), int(f[3]), int(f[4])],
                      "conf": float(f[10])})
    return words


def _run(pdf: str | Path, page: int, lang: str, dpi: int, cache_dir: Path | None) -> tuple[str, str] | None:
    """Один запуск Tesseract: текст (txt) и слова с координатами (tsv), с кэшем на диске."""
    exe = executable()
    if not exe:
        return None
    pdf = Path(pdf)
    cdir = (cache_dir or CACHE_DIR) / _pdf_key(pdf)
    base = cdir / f"p{page}_{lang}_{dpi}"
    txt, tsv = base.with_suffix(".txt"), base.with_suffix(".tsv")
    if txt.exists() and tsv.exists():
        return txt.read_text(encoding="utf-8"), tsv.read_text(encoding="utf-8")
    with pymupdf.open(pdf) as doc, tempfile.TemporaryDirectory(prefix="viniti_ocr_") as tmp:
        png = Path(tmp) / f"page_{page}.png"
        doc[page - 1].get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False).save(png)
        out = Path(tmp) / "ocr"
        try:
            subprocess.run([exe, str(png), str(out), "-l", lang, "--psm", "3", "txt", "tsv"],
                           capture_output=True, check=True, timeout=180)
        except (OSError, subprocess.SubprocessError):
            return None
        t = out.with_suffix(".txt").read_text(encoding="utf-8", errors="replace")
        s = out.with_suffix(".tsv").read_text(encoding="utf-8", errors="replace")
    cdir.mkdir(parents=True, exist_ok=True)
    txt.write_text(t, encoding="utf-8")
    tsv.write_text(s, encoding="utf-8")
    return t, s
