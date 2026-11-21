"""Проверка цитаты и привязка значения к месту в PDF.

Вход: страница, дословный фрагмент, исходная запись значения и (необязательно)
область блока из разбора (`hint`). Выход: статус, режим подтверждения,
причины и прямоугольники для подсветки.

Принципы:
- запись никогда не удаляется: всё, что не подтверждено, получает
  `needs_review` и список причин;
- заявленная страница не исправляется молча: если фрагмент найден на другой
  странице, это причина `wrong_page` с перечнем найденных страниц;
- значение с графика автоматически не подтверждается (режим `visual`).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Iterable, Literal

import logging

import pymupdf

logging.getLogger("pypdf").setLevel(logging.ERROR)

from .pdftext import Match, PageText, Rect, union
import re

from .textnorm import alnum_checker_norm, loose_key, main_number, nfkc, norm_text, number_regex, numeric_tokens, to_float

# Профили проверяющих скриптов организаторов (у каждого комплекта свой):
#   nfkc  - pypdf или PyMuPDF, NFKC + пробелы + перенос через дефис (комплект RAG);
#   alnum - только pypdf, нижний регистр и символы [a-z0-9.%] (комплект Solar);
#           цитаты, начинающиеся с Table/Supplementary, этот скрипт не проверяет.
CHECKER_PROFILES = ("nfkc", "alnum")

# Локатор таблицы вместо цитаты: «Table 2, строка [24]», «Table 3, столбец 40Ge»,
# «Table 2, столбец PCE(AVG), Spiro-OMeTAD», «Table 1, row pristine (комментарий)»
LOCATOR_RE = re.compile(
    r"^\s*(?:Table|TABLE|Tab\.)\s*([A-Z]?\d+[a-z]?|[IVXLC]+)\s*[,;:]\s*"
    r"(?=(?:строка|строки|row|столбец|column|col\.)\b)(.+?)\s*$", re.I)
_LOC_PART = re.compile(r"^(строка|строки|row|столбец|column|col\.)\s+(.+)$", re.I)


def parse_locator(fragment: str) -> dict | None:
    """«Table 2, строка X» -> {"table": "Table 2", "row": "X", "col": None}."""
    m = LOCATOR_RE.match(fragment or "")
    if not m:
        return None
    rest = re.sub(r"\([^)]*[А-Яа-яЁё][^)]*\)", " ", m.group(2))  # комментарии на русском в скобках
    spec = {"table": f"Table {m.group(1)}", "row": None, "col": None}
    last = None
    for part in (x.strip() for x in rest.split(",")):
        if not part:
            continue
        pm = _LOC_PART.match(part)
        if pm:
            last = "col" if pm.group(1).lower().startswith(("стол", "col")) else "row"
            spec[last] = pm.group(2).strip()
        elif last == "col" and spec["row"] is None:
            spec["row"] = part  # «столбец PCE(AVG), Spiro-OMeTAD»: после столбца — метка строки
        elif last:
            spec[last] = f"{spec[last]}, {part}"
    return spec
# Метка подписи в начале фрагмента: «Figure 6:», «Fig. 3a», «Table 2.», «F I G U R E 5», «Supplementary Table S2».
# Её номер — не измеренное значение.
CAPTION_LABEL_RE = re.compile(
    r"^\s*(?:Supplementary\s+)?(?:Table|Tab\.?|Fig\.?|Figure|T\s?A\s?B\s?L\s?E|F\s?I\s?G\s?U\s?R\s?E)\s*"
    r"(?:[A-Z]?\d+[a-z]?|[IVXLC]+\b)(?:\s*[.:|])?", re.I)


def label_word_count(text: str) -> int:
    """Сколько слов в начале текста занимает метка подписи (0, если метки нет)."""
    m = CAPTION_LABEL_RE.match(text or "")
    return len(m.group(0).split()) if m else 0


def strip_caption_label(text: str) -> str:
    return CAPTION_LABEL_RE.sub("", text or "", count=1)


ADJACENT_WORDS = 4  # сколько слов после цитаты просматривать в поисках числа
MIN_CONTEXT_HITS = 2  # сколько подписей контекста должно совпасть, чтобы выбрать ячейку
APPROX_MIN_SCORE = 70.0  # минимальное сходство (rapidfuzz) для приблизительных координат на скане
_CAPTION_ANCHOR = re.compile(r"^\s*(Table|TABLE|Fig\.?|Figure|FIGURE)\s*[A-Z]?\d+", re.I)
SUPPLEMENTARY_RE = re.compile(r"^\s*(Supplementary|SI\b|Supporting)", re.I)

# verified     — число найдено в указанном месте, место однозначно, чекер засчитает цитату;
# visual_only  — подтверждено только место (рисунок/подпись на странице), само значение
#                прочитано с графика и автоматически не подтверждается;
# needs_review — что-то не сходится, причины в reasons. Ни один статус не удаляет запись.
Status = Literal["verified", "visual_only", "needs_review"]
Mode = Literal["text", "table", "ocr", "visual", "none"]
Kind = Literal["text", "table", "figure"]

# Причины needs_review (закрытый список, его же видят UI и отчёты)
REASONS = {
    "page_out_of_range": "страницы с таким номером нет в PDF",
    "no_text_layer": "на странице нет текстового слоя и OCR-слов",
    "fragment_empty": "пустой фрагмент",
    "fragment_not_found": "фрагмент не найден на заявленной странице",
    "wrong_page": "фрагмент найден на другой странице",
    "ocr_unverified": "цитата не совпала буквально с OCR-текстом",
    "ocr_fuzzy_match": "цитата найдена в OCR-тексте только приблизительно",
    "table_not_found": "таблица из локатора не найдена в разборе страницы",
    "row_not_found": "метка строки из локатора не найдена в таблице",
    "column_not_found": "метка столбца из локатора не найдена в таблице",
    "supplementary_reference": "ссылка на supplementary: в PDF статьи значения нет",
    "checker_text_only": "цитата есть в тексте чекера, координаты найдены поиском PyMuPDF",
    "checker_mismatch": "наш индекс нашёл цитату, а текст чекера — нет (не будет засчитана)",
    "tesseract_only": "на скане цитату нашёл только Tesseract (как чекер), координаты по словам Tesseract",
    "checker_unverified": "скан: Tesseract недоступен или не дал результата — подтверждение чекером не проверено",
    "tesseract_mismatch": "на скане цитата есть в нашем OCR, но не в тексте Tesseract, которым проверяет чекер",
    "ambiguous_location": "фрагмент встречается на странице несколько раз",
    "value_not_in_fragment": "числа нет во фрагменте, найдено только на странице",
    "value_not_found": "числа нет ни во фрагменте, ни на странице",
    "value_outside_source_blocks": "число найдено за пределами блоков, указанных при извлечении",
    "ambiguous_value": "число встречается в блоке несколько раз в разных строках",
    "figure_visual_only": "значение с графика, нужна визуальная проверка",
    "no_bbox": "координаты не получены",
}


@dataclass
class GroundResult:
    status: Status
    mode: Mode
    reasons: list[str]
    page: int
    rects: list[dict] = field(default_factory=list)  # подсветка фрагмента
    value_rects: list[dict] = field(default_factory=list)  # подсветка самого числа
    candidates: int = 0  # сколько раз фрагмент встретился на странице
    found_pages: list[int] = field(default_factory=list)  # при wrong_page
    value_in_fragment: bool | None = None
    value_where: str | None = None  # fragment | block | page
    value_match: str | None = None  # literal | numeric (8.8 == 8.80)
    engine: str = ""  # pymupdf | pypdf | ocr
    score: float | None = None  # для приблизительного OCR-совпадения
    region: dict | None = None  # область блока (таблица, рисунок, ячейка), если передана
    checker_ok: bool | None = None  # найдёт ли цитату tools/check_submission.py (None — OCR-страница)
    block_id: str | None = None  # ячейка таблицы, в которой найдено число (для локаторов)
    # Откуда координаты подсветки и насколько они точны. Подтверждение цитаты (status, checker_ok)
    # и точность координат — разные вещи: verified с bbox_precision=approximate допустим.
    bbox_source: str | None = None  # pdf_words | pdf_search | rapidocr_lines | tesseract_words | table_cell | approximate
    bbox_precision: str | None = None  # word | line | cell | approximate
    # Только для страниц-сканов, два независимых показателя (None — не применимо / не проверялось):
    rapidocr_found: bool | None = None  # нашёл ли цитату наш OCR (RapidOCR через Docling)
    tesseract_found: bool | None = None  # нашёл ли её Tesseract — им проверяет официальный чекер --ocr

    def to_dict(self) -> dict:
        return asdict(self)


class PdfDoc:
    """Открытый PDF с кэшем текстов страниц.

    `ocr_pages` — OCR-слова для страниц без текстового слоя из кэша разбора:
    {page: {"width":..,"height":..,"words":[{x0,y0,x1,y1,text,line}]}}.
    """

    def __init__(self, path: str | Path, ocr_pages: dict[int, dict] | None = None, checker: str = "nfkc"):
        if checker not in CHECKER_PROFILES:
            raise ValueError(f"checker: {checker} not in {CHECKER_PROFILES}")
        self.checker = checker
        self._tess: dict[int, str | None] = {}
        self._tess_words: dict[tuple, PageText | None] = {}
        self.path = Path(path)
        self.doc = pymupdf.open(self.path)
        self.ocr_pages = ocr_pages or {}
        self._pages: dict[int, PageText] = {}

    @property
    def page_count(self) -> int:
        return self.doc.page_count

    def page_text(self, page: int) -> PageText | None:
        """Текст страницы: PDF-слой, иначе OCR-слова, иначе None."""
        if page in self._pages:
            return self._pages[page]
        pt = PageText.from_pymupdf(self.doc[page - 1])
        if not pt.has_text and page in self.ocr_pages:
            o = self.ocr_pages[page]
            pt = PageText.from_words(page, o["width"], o["height"], o["words"], "ocr")
        res = pt if pt.has_text else None
        self._pages[page] = res
        return res

    def page_text_ocr(self, page: int) -> PageText | None:
        """OCR-слова страницы, у которой есть и текстовый слой (режим auto распознал её как
        подозрительную, или режим on). Запасной путь, если цитата не нашлась в слое PDF."""
        key = ("ocr", page)
        if key not in self._tess_words:
            o = self.ocr_pages.get(page)
            self._tess_words[key] = PageText.from_words(page, o["width"], o["height"], o["words"], "ocr") \
                if o and o.get("words") else None
        return self._tess_words[key]

    def page_text_unclipped(self, page: int) -> PageText | None:
        """Запасной текст страницы без отсечения MuPDF по mediabox (см. PageText.from_pymupdf)."""
        key = -page
        if key not in self._pages:
            pt = PageText.from_pymupdf(self.doc[page - 1], unclipped=True)
            self._pages[key] = pt if pt.has_text else None
        return self._pages[key]

    @cached_property
    def _pypdf_pages(self) -> list[str]:
        try:
            import pypdf
            return [norm_text(p.extract_text() or "") for p in pypdf.PdfReader(self.path).pages]
        except Exception:
            return []

    @cached_property
    def _pypdf_loose(self) -> list[str]:
        try:
            import pypdf
            return [alnum_checker_norm(p.extract_text() or "") for p in pypdf.PdfReader(self.path).pages]
        except Exception:
            return []

    @cached_property
    def _mupdf_pages(self) -> list[str]:
        return [norm_text(p.get_text() or "") for p in self.doc]

    def checker_engines(self, page: int, fragment: str) -> list[str]:
        """Какие движки проверяющего скрипта найдут цитату на странице буквально
        (тот же текст и та же нормализация, что в tools/check_submission.py)."""
        if self.checker == "alnum":
            f = alnum_checker_norm(fragment.strip())
            pages = self._pypdf_loose
            return ["pypdf"] if f and 0 < page <= len(pages) and f in pages[page - 1] else []
        f = norm_text(fragment)
        out = []
        for name, pages in (("pymupdf", self._mupdf_pages), ("pypdf", self._pypdf_pages)):
            if f and 0 < page <= len(pages) and f in pages[page - 1]:
                out.append(name)
        return out

    def native_text(self, page: int) -> bool:
        """Видит ли проверяющий скрипт на странице текст без OCR. Как в check_submission.py:
        RAG — есть текст хотя бы у одного из pypdf/PyMuPDF (тогда OCR страницу он не распознаёт);
        Solar — есть текст у pypdf."""
        if self.checker == "alnum":
            pages = self._pypdf_loose
            return 0 < page <= len(pages) and bool(pages[page - 1])
        return any(0 < page <= len(p) and bool(p[page - 1]) for p in (self._mupdf_pages, self._pypdf_pages))

    def checker_verdict(self, page: int, fragment: str) -> bool | None:
        """Засчитает ли цитату официальный скрипт комплекта — решение по типу СТРАНИЦЫ, а не по тому,
        каким движком мы сами нашли цитату. Страница с текстом: только текст PDF (OCR скрипт на ней
        не запускает, даже если наш OCR цитату нашёл). Страница без текста: Tesseract, как --ocr
        (None — Tesseract не установлен). Solar-скрипт OCR не делает вовсе."""
        if self.checker == "alnum" or self.native_text(page):
            return bool(self.checker_engines(page, fragment))
        return self._tesseract_has(page, fragment)

    def ocr_checker_ok(self, page: int, fragment: str) -> bool | None:
        """Совместимость: то же, что checker_verdict."""
        return self.checker_verdict(page, fragment)

    def _tesseract_has(self, page: int, fragment: str) -> bool | None:
        """Есть ли цитата в тексте Tesseract страницы (параметры как у check_submission.py --ocr)."""
        if self.checker != "nfkc":
            return None
        from . import tesseract
        if not tesseract.available():
            return None
        if page not in self._tess:
            t = tesseract.page_text(self.path, page)
            self._tess[page] = norm_text(t) if t is not None else None
        text = self._tess[page]
        return None if text is None else norm_text(fragment) in text

    def tesseract_page(self, page: int) -> PageText | None:
        """Слова Tesseract с координатами (тот же запуск, что и текст для ocr_checker_ok)."""
        key = ("tess", page)
        if key not in self._tess_words:
            from . import tesseract
            words = tesseract.page_words(self.path, page) if tesseract.available() else None
            if words:
                r = self.doc[page - 1].rect
                self._tess_words[key] = PageText.from_words(page, r.width, r.height, words, "ocr")
            else:
                self._tess_words[key] = None
        return self._tess_words[key]

    def search_rects(self, page: int, fragment: str) -> list[Rect]:
        """Запасной путь к координатам: поиск PyMuPDF по строкам фрагмента."""
        p = self.doc[page - 1]
        rects: list[Rect] = []
        for line in filter(None, (norm_text(x) for x in fragment.splitlines())):
            for q in p.search_for(line)[:1]:
                if p.rotation:  # в систему отображаемой страницы, как у PageText
                    q = q * p.rotation_matrix
                rects.append(Rect(page, min(q.x0, q.x1), min(q.y0, q.y1), max(q.x0, q.x1), max(q.y0, q.y1)))
        return rects

    def close(self) -> None:
        self.doc.close()


def _pick(pt: PageText, matches: list[Match], hint: Rect | None, vf: "ValueFinder") -> list[Match]:
    """Сужаем несколько вхождений: по области блока, затем по наличию числа."""
    if len(matches) <= 1:
        return matches
    if hint is not None:
        inside = [m for m in matches if any(r.intersects(hint, 2.0) for r in pt.rects(m.word_ids))]
        if inside:
            matches = inside
    if len(matches) > 1 and vf:
        with_val = [m for m in matches if vf.in_text(strip_caption_label(pt.match_text(m)))]
        if with_val:
            matches = with_val
    whole = [m for m in matches if not m.partial_word]
    return whole or matches


class ValueFinder:
    """Ищет число в словах страницы: сначала буквально (с вариантами записи),
    затем по числовому значению (`8.8` == `8.80`, `1467.53` == `1,467.53`)."""

    def __init__(self, raw_value: str | None):
        self.token = main_number(raw_value) if raw_value else None
        self.regex = number_regex(self.token) if self.token else None
        self.value = to_float(self.token) if self.token else None

    def __bool__(self) -> bool:
        return self.regex is not None

    def in_text(self, text: str) -> str | None:
        if self.regex is None:
            return None
        if self.regex.search(text):
            return "literal"
        if self.value is not None and any(abs(v - self.value) < 1e-9 for _, v in numeric_tokens(text)):
            return "numeric"
        return None

    def words(self, pt: PageText, within: Iterable[int] | None = None) -> tuple[list[int], str | None]:
        ids = list(within) if within is not None else range(len(pt.words))
        lit = [i for i in ids if self.regex.search(nfkc(pt.words[i].text))]
        if lit:
            return lit, "literal"
        num = [i for i in ids if self.value is not None and
               any(abs(v - self.value) < 1e-9 for _, v in numeric_tokens(pt.words[i].text))]
        return num, ("numeric" if num else None)


def ground(doc: PdfDoc, page: int, fragment: str, raw_value: str | None = None, **kw) -> GroundResult:
    """Привязка записи (см. _ground_impl) + обязательная проверка страниц-сканов: на скане verified
    и visual_only допустимы только при ПОЛОЖИТЕЛЬНОМ подтверждении Tesseract (им проверяет чекер --ocr).
    Tesseract недоступен или не дал результата -> needs_review (checker_unverified); отклонил ->
    needs_review (tesseract_mismatch). Отсутствие проверки не считается её прохождением."""
    res = _ground_impl(doc, page, fragment, raw_value, **kw)
    if 1 <= page <= doc.page_count and (fragment or "").strip() and not doc.native_text(page):
        _scan_guard(doc, page, fragment, res)
    return res


def _scan_guard(doc: PdfDoc, page: int, fragment: str, res: GroundResult) -> None:
    rapid = doc.page_text(page)
    res.rapidocr_found = bool(rapid.find(fragment)) if rapid is not None and rapid.source == "ocr" else None
    res.tesseract_found = doc._tesseract_has(page, fragment)
    verdict = doc.checker_verdict(page, fragment)
    res.checker_ok = verdict
    if res.status not in ("verified", "visual_only"):
        return
    if verdict is None:
        res.reasons.append("checker_unverified")
    elif verdict is False and "tesseract_mismatch" not in res.reasons:
        res.reasons.append("tesseract_mismatch")
    res.status = _status(res.reasons)


def _ground_impl(doc: PdfDoc, page: int, fragment: str, raw_value: str | None = None, *,
           kind: Kind | None = None, hint: Rect | None = None, table: dict | None = None,
           context: list[str] | None = None, search_other_pages: bool = True) -> GroundResult:
    """Привязка одной записи. `hint` — область блока из разбора (таблица, ячейка,
    абзац): в ней выбираем вхождение фрагмента и ищем число, если его нет во фрагменте.
    `context` — подписи, по которым выбирается ячейка, если число встречается в таблице
    несколько раз: метрика, датасет, вариант системы, метка прибора и т. п.
    `table` — блок таблицы из разбора (с ячейками) для локаторов «Table N, строка X»."""
    reasons: list[str] = []
    is_figure = kind == "figure"
    vf = ValueFinder(raw_value)

    if not 1 <= page <= doc.page_count:
        return GroundResult("needs_review", "none", ["page_out_of_range"], page)
    if not norm_text(fragment or ""):
        return GroundResult("needs_review", "none", ["fragment_empty"], page)

    if SUPPLEMENTARY_RE.match(fragment):
        return GroundResult("needs_review", "none", ["supplementary_reference"], page)

    pt = doc.page_text(page)
    engine = "ocr" if pt is not None and pt.source == "ocr" else "pymupdf"
    if pt is None:
        # Нет ни текстового слоя, ни слов RapidOCR (OCR не запускался или вернул пустую страницу):
        # слова Tesseract — тот же источник, которым страницу проверит чекер --ocr.
        pt = doc.tesseract_page(page)
        if pt is None:
            return GroundResult("needs_review", "visual", ["no_text_layer"], page)
        engine = "tesseract"

    spec = parse_locator(fragment)
    if spec:
        if table and table.get("cells"):
            return _ground_grid(pt, page, spec, vf, table, engine)
        if spec["row"]:
            return _ground_locator(pt, page, spec["row"], vf, hint, engine)
        return GroundResult("needs_review", "table", ["table_not_found"], page, engine=engine)

    matches = pt.find(fragment)
    if not matches and engine == "pymupdf":
        # запасной путь: слова, которые MuPDF по умолчанию отсекает по mediabox
        alt = doc.page_text_unclipped(page)
        if alt is not None and (alt_matches := alt.find(fragment)):
            pt, matches, engine = alt, alt_matches, "pymupdf_unclipped"
    if not matches and engine == "pymupdf":
        # слой PDF испорчен или неполон, а страница распознана OCR (auto: garbled / image_little_text)
        alt = doc.page_text_ocr(page)
        if alt is not None and (alt_matches := alt.find(fragment)):
            pt, matches, engine = alt, alt_matches, "ocr"
    if not matches and engine == "ocr" and doc.checker_verdict(page, fragment):
        # RapidOCR цитату не распознал, а Tesseract (которым проверяет чекер) — да
        tpt = doc.tesseract_page(page)
        tmatches = tpt.find(fragment) if tpt is not None else []
        if tmatches:
            pt, matches, engine = tpt, tmatches, "tesseract"
        else:
            return _tesseract_text_only(tpt or pt, page, fragment, vf, is_figure)
    if not matches and engine == "tesseract" and doc.checker_verdict(page, fragment):
        # страница только из слов Tesseract: текст подтверждён, последовательности слов нет
        return _tesseract_text_only(pt, page, fragment, vf, is_figure)
    if not matches:
        is_ocr = engine in ("ocr", "tesseract")
        res = GroundResult("needs_review", "ocr" if is_ocr else "none", [], page, engine=engine)
        if is_ocr:
            res.reasons.append("ocr_unverified")
            res.checker_ok = doc.checker_verdict(page, fragment)
            _fuzzy_ocr(pt, fragment, res)
            return res
        engines = doc.checker_engines(page, fragment)
        if engines:  # чекер цитату найдёт, но наш индекс слов разошёлся (диакритика, служебные символы)
            res.engine, res.checker_ok = engines[0] + "_text", True
            res.rects = [r.as_dict() for r in doc.search_rects(page, fragment)]
            res.reasons.append("checker_text_only" if res.rects else "no_bbox")
            if res.rects:
                res.bbox_source, res.bbox_precision = "pdf_search", "word"
            return res
        res.checker_ok = False
        if search_other_pages:
            res.found_pages = [p for p in range(1, doc.page_count + 1)
                               if p != page and (t := doc.page_text(p)) is not None and t.find(fragment, 1)]
        res.reasons.append("wrong_page" if res.found_pages else "fragment_not_found")
        return res

    # Вердикт чекера — по типу страницы (см. PdfDoc.checker_verdict), а не по движку, которым мы нашли
    # цитату: на странице с текстовым слоем цитата из нашего OCR чекером НЕ засчитывается.
    checker_ok = doc.checker_verdict(page, fragment)
    if checker_ok is False:
        reasons.append("checker_mismatch" if doc.native_text(page) else "tesseract_mismatch")
    total = len(matches)
    matches = _pick(pt, matches, hint, vf)
    best = matches[0]
    # Дословный повтор длинной цитаты, в которой есть само число, не делает значение
    # неоднозначным: подтверждение одинаково в любом месте. Короткий фрагмент («0.88») — делает.
    long_with_value = len(norm_text(fragment)) >= 15 and vf and vf.in_text(strip_caption_label(pt.match_text(best)))
    if len(matches) > 1 and not long_with_value:
        reasons.append("ambiguous_location")
    rects = pt.rects(best.word_ids)

    value_in_frag: bool | None = None
    value_where: str | None = None
    value_match: str | None = None
    resolved_cell: str | None = None
    vids: list[int] = []
    if vf:
        # номер в метке подписи («Figure 6:», «Table 2.») — не значение: ищем число после метки
        value_match = vf.in_text(strip_caption_label(pt.match_text(best)))
        value_in_frag = value_match is not None
        if value_in_frag:
            vids, _ = vf.words(pt, best.word_ids[label_word_count(pt.match_text(best)):])
            value_where = "fragment"
        elif is_figure:
            reasons.append("figure_visual_only")
        else:
            # «highest PCE of» + «17.06%»: число сразу за цитатой в том же блоке текста
            if kind != "table" and not _CAPTION_ANCHOR.match(fragment):
                last, blk = best.word_ids[-1], pt.words[best.word_ids[-1]].line[0]
                after = [i for i in range(last + 1, min(last + 1 + ADJACENT_WORDS, len(pt.words)))
                         if pt.words[i].line[0] == blk]
                vids, how = vf.words(pt, after[:1]) if after else ([], None)
                if not vids and after:
                    vids, how = vf.words(pt, after)
                if vids:
                    vids, value_match, value_where = vids[:1], how, "adjacent"
            if not vids and hint is not None:
                vids, value_match = vf.words(pt, pt.words_in(hint))
                value_where = "block" if vids else None
                if len(vids) > 1 and len({pt.words[i].line for i in vids}) > 1:
                    cell = _cell_by_context(table, vf, context) if table and context else None
                    if cell is not None:
                        ids, value_match = vf.words(pt, pt.words_in(Rect(page, *cell["bbox"]), pad=-1.0))
                        vids = ids or vids[:1]
                        value_where = "cell"
                        resolved_cell = cell["cell_id"]
                    else:
                        reasons.append("ambiguous_value")
            if not vids:
                vids, value_match = vf.words(pt)
                value_where = "page" if vids else None
                reasons.append("value_not_in_fragment" if vids else "value_not_found")
    elif is_figure:
        reasons.append("figure_visual_only")

    if not rects:
        reasons.append("no_bbox")

    if engine in ("ocr", "tesseract"):
        mode: Mode = "ocr"
    elif is_figure and not value_in_frag:
        mode = "visual"
    elif kind == "table":
        mode = "table"
    else:
        mode = "text"

    return GroundResult(
        status=_status(reasons),
        mode=mode, reasons=reasons, page=page,
        rects=[r.as_dict() for r in rects],
        value_rects=[r.as_dict() for r in pt.rects(vids[:50])],
        candidates=total, value_in_fragment=value_in_frag, value_where=value_where,
        value_match=value_match, engine=engine, region=hint.as_dict() if hint else None,
        checker_ok=checker_ok, block_id=resolved_cell,
        bbox_source={"ocr": "rapidocr_lines", "tesseract": "tesseract_words"}.get(engine, "pdf_words") if rects else None,
        bbox_precision=("line" if engine == "ocr" else "word") if rects else None,
    )


def _tesseract_text_only(pt: PageText, page: int, fragment: str, vf: "ValueFinder",
                         is_figure: bool) -> GroundResult:
    """Цитату засчитает чекер (она есть в тексте Tesseract), но ни RapidOCR, ни слова
    Tesseract её не дают как последовательность (иначе склеены строки). Подтверждение по тексту
    есть, координаты — только приблизительные (по похожему месту в строках RapidOCR)."""
    res = GroundResult("needs_review", "ocr", [], page, engine="tesseract_text", checker_ok=True)
    _fuzzy_ocr(pt, fragment, res, threshold=APPROX_MIN_SCORE)
    if "ocr_fuzzy_match" in res.reasons:  # текст подтверждён чекером; приблизительны лишь координаты
        res.reasons.remove("ocr_fuzzy_match")
    if not res.rects:
        res.reasons.append("no_bbox")
    if vf:
        res.value_match = vf.in_text(strip_caption_label(norm_text(fragment)))
        res.value_in_fragment = res.value_match is not None
        if res.value_in_fragment:
            res.value_where = "fragment"
        elif is_figure:
            res.reasons.append("figure_visual_only")
        else:
            res.reasons.append("value_not_in_fragment")
    elif is_figure:
        res.reasons.append("figure_visual_only")
    res.status = _status(res.reasons)
    return res


def _status(reasons: list[str]) -> Status:
    if not reasons:
        return "verified"
    if reasons == ["figure_visual_only"]:  # место найдено, сомнений нет, кроме чтения с графика
        return "visual_only"
    return "needs_review"


def _label_in(label: str, text: str) -> bool:
    """Подпись встречается в тексте: короткие (EM, F1, B3) — как отдельный токен,
    длинные — как подстрока мягкой формы."""
    lab = loose_key(label)
    if not lab:
        return False
    if len(lab) <= 4:
        return lab in {loose_key(t) for t in re.split(r"[^\w.%@-]+", text)}
    return lab in loose_key(text)


def _cell_by_context(table: dict, vf: "ValueFinder", context: list[str]) -> dict | None:
    """Ячейка с числом, у которой подписи строки и заголовки столбца лучше всего
    совпадают с контекстом записи. None, если лучший кандидат не единственный."""
    cells = [c for c in table.get("cells", []) if c.get("bbox")]
    hits = [c for c in cells if not c["header"] and vf.in_text(_cell_text(c))]
    if len(hits) < 2:
        return hits[0] if hits else None
    filled = _filled_row_labels(cells)
    ctx = [c for c in context if c and loose_key(c)]

    def describe(c: dict) -> str:
        rows = range(c["row"], c["row"] + max(1, c["row_span"]))
        cols = range(c["col"], c["col"] + max(1, c["col_span"]))
        row_txt = [_cell_text(x) for r in rows for x in _covering(cells, "row", r)
                   if not numeric_tokens(_cell_text(x)) or re.search(r"[A-Za-z]{2,}", _cell_text(x))]
        row_txt += [t for r in rows for t in filled.get(r, {}).values()]
        col_txt = [_cell_text(x) for k in cols for x in _covering(cells, "col", k)
                   if x["header"] or x["row"] < c["row"] and re.search(r"[A-Za-z]{2,}", _cell_text(x))]
        return " | ".join(row_txt + col_txt)

    # ячейка с одним числом (а не склеенный Docling столбец значений)
    hits = [c for c in hits if len(numeric_tokens(_cell_text(c))) <= 3] or hits
    scored = sorted(((sum(_label_in(lab, describe(c)) for lab in ctx), c) for c in hits),
                    key=lambda x: -x[0])
    # нужны минимум две совпавшие подписи (обычно строка и столбец) и единственный лидер
    if scored[0][0] < MIN_CONTEXT_HITS or (len(scored) > 1 and scored[1][0] == scored[0][0]):
        return None
    return scored[0][1]


def _ground_locator(pt: PageText, page: int, row_label: str, vf: "ValueFinder",
                    hint: Rect | None, engine: str) -> GroundResult:
    """«Table N, строка X»: таблица - область `hint`, в ней метка строки X,
    число ищем в той же визуальной строке таблицы. Чекер такие локаторы не проверяет."""
    res = GroundResult("needs_review", "ocr" if engine == "ocr" else "table", [], page, engine=engine,
                       region=hint.as_dict() if hint else None)
    if hint is None:
        res.reasons.append("table_not_found")
        return res
    rows = [m for m in pt.find(row_label) if any(r.intersects(hint, 2.0) for r in pt.rects(m.word_ids))]
    res.candidates = len(rows)
    if not rows:
        res.reasons.append("row_not_found")
        return res
    in_table = pt.words_in(hint)
    found = []  # (строка, слова числа, как совпало)
    for m in rows:
        band = pt.rects(m.word_ids)
        y0, y1 = min(r.y0 for r in band), max(r.y1 for r in band)
        same_row = [i for i in in_table if pt.words[i].y0 < y1 - 1 and pt.words[i].y1 > y0 + 1]
        if vf:
            ids, how = vf.words(pt, same_row)
            if ids:
                found.append((m, ids, how))
        else:
            found.append((m, [], None))
    best = found[0] if found else (rows[0], [], None)
    res.rects = [r.as_dict() for r in pt.rects(best[0].word_ids)]
    res.value_rects = [r.as_dict() for r in pt.rects(best[1])]
    res.value_where = "row" if best[1] else None
    res.value_match = best[2]
    res.value_in_fragment = False
    if vf and not found:
        ids, _ = vf.words(pt, in_table)
        res.reasons.append("value_not_in_fragment" if ids else "value_not_found")
    elif len(found) > 1 or (best[1] and len({pt.words[i].line for i in best[1]}) > 1):
        res.reasons.append("ambiguous_value")
    res.status = "needs_review" if res.reasons else "verified"
    return res


def _covering(cells: list[dict], axis: str, i: int) -> list[dict]:
    span = "row_span" if axis == "row" else "col_span"
    return [c for c in cells if c[axis] <= i < c[axis] + max(1, c.get(span) or 1)]


def _cell_text(c: dict) -> str:
    return c.get("text_pdf") or c.get("text") or ""


def _filled_row_labels(cells: list[dict]) -> dict[int, dict[int, str]]:
    """Пустая ячейка под текстовой меткой наследует её: Docling не всегда объединяет
    ячейку «Spiro-OMeTAD» на строки Forward/Reverse. Числа вниз не протягиваются."""
    grid: dict[tuple[int, int], str] = {}
    for c in cells:
        for r in range(c["row"], c["row"] + max(1, c["row_span"])):
            for k in range(c["col"], c["col"] + max(1, c["col_span"])):
                grid[(r, k)] = _cell_text(c)
    if not grid:
        return {}
    n_rows = max(r for r, _ in grid) + 1
    n_cols = max(k for _, k in grid) + 1
    out: dict[int, dict[int, str]] = {}
    for k in range(n_cols):
        carry = None
        for r in range(n_rows):
            t = grid.get((r, k), "").strip()
            if t:
                carry = t if re.search(r"[A-Za-zА-Яа-я]{2,}", t) and not numeric_tokens(t) == [t] else None
            elif carry:
                out.setdefault(r, {})[k] = carry
    return out


def _label_hits(cells: list[dict], axis: str, label: str, n: int, header_only: bool) -> list[int]:
    """Индексы строк/столбцов, чьи ячейки содержат метку. Сначала точное совпадение
    ячейки, затем вхождение метки в склейку ячеек строки (объединённые ячейки учтены)."""
    want = loose_key(label)
    if not want:
        return []
    filled = _filled_row_labels(cells) if axis == "row" else {}
    exact: list[tuple[int, int]] = []  # (индекс, столбец совпавшей ячейки)
    contains = []
    for i in range(n):
        cov = [c for c in _covering(cells, axis, i) if c["header"] or not header_only or axis == "row"]
        cov = sorted(cov, key=lambda c: (c["row"], c["col"]))
        pairs = [(c["col"], loose_key(_cell_text(c))) for c in cov]
        if axis == "row":  # метки, протянутые сверху (необъединённая «объединённая» ячейка)
            pairs = [(k, loose_key(t)) for k, t in sorted(filled.get(i, {}).items())] + pairs
        cols = [k for k, key in pairs if key == want]
        if cols:
            exact.append((i, min(cols)))
        elif want in "".join(key for _, key in pairs):
            contains.append(i)
    if exact and axis == "row":
        # метка строки живёт в левом столбце подписей: «B3» в первом столбце важнее «B3» в данных
        left = min(k for _, k in exact)
        return [i for i, k in exact if k == left]
    return [i for i, _ in exact] or contains


def _ground_grid(pt: PageText, page: int, spec: dict, vf: "ValueFinder", table: dict,
                 engine: str) -> GroundResult:
    """Локатор по сетке ячеек Docling: строка и столбец по тексту ячеек, число — на пересечении."""
    cells = table["cells"]
    bbox = table["bbox"]
    res = GroundResult("needs_review", "ocr" if engine == "ocr" else "table", [], page, engine=engine,
                       region=Rect(page, *bbox).as_dict())
    n_rows = max([c["row"] + max(1, c["row_span"]) for c in cells] + [table.get("n_rows") or 0])
    n_cols = max([c["col"] + max(1, c["col_span"]) for c in cells] + [table.get("n_cols") or 0])
    rows = _label_hits(cells, "row", spec["row"], n_rows, False) if spec["row"] else list(range(n_rows))
    cols = _label_hits(cells, "col", spec["col"], n_cols, True) if spec["col"] else list(range(n_cols))
    if spec["col"] and not cols:  # заголовок не помечен как header — ищем по всем ячейкам столбца
        cols = _label_hits(cells, "col", spec["col"], n_cols, False)
    if spec["row"] and not rows:
        res.reasons.append("row_not_found")
        return res
    if spec["col"] and not cols:
        res.reasons.append("column_not_found")
        return res
    rows_s, cols_s = set(rows), set(cols)
    cand = [c for c in cells if not c["header"] and c.get("bbox")
            and rows_s & set(range(c["row"], c["row"] + max(1, c["row_span"])))
            and cols_s & set(range(c["col"], c["col"] + max(1, c["col_span"])))]
    hits = [c for c in cand if vf and vf.in_text(_cell_text(c))] if vf else []
    res.candidates = len(hits)
    label_cells = [c for c in cells if c.get("bbox") and (
        (spec["row"] and c["row"] in rows_s and loose_key(spec["row"]) in loose_key(_cell_text(c))) or
        (spec["col"] and c["col"] in cols_s and loose_key(spec["col"]) in loose_key(_cell_text(c))))]
    res.rects = [Rect(page, *c["bbox"]).as_dict() for c in label_cells[:6]]
    if not vf:
        res.status = "verified" if res.rects else "needs_review"
        return res
    if not hits:
        ids, _ = vf.words(pt, pt.words_in(Rect(page, *bbox)))
        res.reasons.append("value_not_in_fragment" if ids else "value_not_found")
        return res
    if len(hits) > 1:
        res.reasons.append("ambiguous_value")
    cell = hits[0]
    ids, how = vf.words(pt, pt.words_in(Rect(page, *cell["bbox"]), pad=-1.0))
    res.value_rects = [r.as_dict() for r in pt.rects(ids)] or [Rect(page, *cell["bbox"]).as_dict()]
    res.value_where, res.value_match, res.value_in_fragment = "cell", how or "literal", False
    res.block_id = cell.get("cell_id")
    res.bbox_source, res.bbox_precision = ("pdf_words", "word") if ids else ("table_cell", "cell")
    if not res.rects:
        res.rects = [Rect(page, *cell["bbox"]).as_dict()]
    res.status = "needs_review" if res.reasons else "verified"
    return res


def _fuzzy_ocr(pt: PageText, fragment: str, res: GroundResult, threshold: float = 85.0) -> None:
    """Для сканов: приблизительное место цитаты в OCR-тексте (только подсказка для UI)."""
    from rapidfuzz import fuzz

    frag = norm_text(fragment)
    text = pt.text("join")
    if not frag or not text:
        return
    al = fuzz.partial_ratio_alignment(frag, text)
    res.score = round(al.score, 1)
    if al.score >= threshold:
        idx = pt._index("join")
        wids = sorted({w for w in idx.char2word[al.dest_start:al.dest_end] if w >= 0})
        res.rects = [r.as_dict() for r in pt.rects(wids)]
        res.reasons.append("ocr_fuzzy_match")
        res.bbox_source, res.bbox_precision = "approximate", "approximate"


def to_viewer(rect: dict, page_height: float | None = None) -> dict:
    """Формат для streamlit-pdf-viewer: {page, x, y, width, height} в points, top-left."""
    return {"page": rect["page"], "x": rect["x0"], "y": rect["y0"],
            "width": rect["x1"] - rect["x0"], "height": rect["y1"] - rect["y0"]}


def union_rect(rects: list[dict]) -> dict | None:
    u = union([Rect(**r) for r in rects])
    return u.as_dict() if u else None
