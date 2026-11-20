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
    """Текст страницы (с 1) от Tesseract или None, если Tesseract недоступен или упал."""
    exe = executable()
    if not exe:
        return None
    pdf = Path(pdf)
    cdir = (cache_dir or CACHE_DIR) / _pdf_key(pdf)
    cfile = cdir / f"p{page}_{lang}_{dpi}.txt"
    if cfile.exists():
        return cfile.read_text(encoding="utf-8")
    with pymupdf.open(pdf) as doc, tempfile.TemporaryDirectory(prefix="viniti_ocr_") as tmp:
        png = Path(tmp) / f"page_{page}.png"
        doc[page - 1].get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False).save(png)
        try:
            proc = subprocess.run([exe, str(png), "stdout", "-l", lang, "--psm", "3"],
                                  capture_output=True, encoding="utf-8", errors="replace", check=True, timeout=120)
        except (OSError, subprocess.SubprocessError):
            return None
    cdir.mkdir(parents=True, exist_ok=True)
    cfile.write_text(proc.stdout or "", encoding="utf-8")
    return proc.stdout or ""
