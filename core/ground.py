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
from .textnorm import main_number, nfkc, norm_text, number_regex, numeric_tokens, to_float

Status = Literal["verified", "needs_review"]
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
    "checker_text_only": "цитата есть в тексте чекера, координаты найдены поиском PyMuPDF",
    "checker_mismatch": "наш индекс нашёл цитату, а текст чекера — нет (не будет засчитана)",
    "ambiguous_location": "фрагмент встречается на странице несколько раз",
    "value_not_in_fragment": "числа нет во фрагменте, найдено только на странице",
    "value_not_found": "числа нет ни во фрагменте, ни на странице",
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

    def to_dict(self) -> dict:
        return asdict(self)


class PdfDoc:
    """Открытый PDF с кэшем текстов страниц.

    `ocr_pages` — OCR-слова для страниц без текстового слоя из кэша разбора:
    {page: {"width":..,"height":..,"words":[{x0,y0,x1,y1,text,line}]}}.
    """

    def __init__(self, path: str | Path, ocr_pages: dict[int, dict] | None = None):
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

    @cached_property
    def _pypdf_pages(self) -> list[str]:
        try:
            import pypdf
            return [norm_text(p.extract_text() or "") for p in pypdf.PdfReader(self.path).pages]
        except Exception:
            return []

    @cached_property
    def _mupdf_pages(self) -> list[str]:
        return [norm_text(p.get_text() or "") for p in self.doc]

    def checker_engines(self, page: int, fragment: str) -> list[str]:
        """Какие движки проверяющего скрипта найдут цитату на странице буквально
        (тот же текст и та же нормализация, что в tools/check_submission.py)."""
        f = norm_text(fragment)
        out = []
        for name, pages in (("pymupdf", self._mupdf_pages), ("pypdf", self._pypdf_pages)):
            if f and 0 < page <= len(pages) and f in pages[page - 1]:
                out.append(name)
        return out

    def search_rects(self, page: int, fragment: str) -> list[Rect]:
        """Запасной путь к координатам: поиск PyMuPDF по строкам фрагмента."""
        p = self.doc[page - 1]
        rects: list[Rect] = []
        for line in filter(None, (norm_text(x) for x in fragment.splitlines())):
            for q in p.search_for(line)[:1]:
                rects.append(Rect(page, q.x0, q.y0, q.x1, q.y1))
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
        with_val = [m for m in matches if vf.in_text(pt.match_text(m))]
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


def ground(doc: PdfDoc, page: int, fragment: str, raw_value: str | None = None, *,
           kind: Kind | None = None, hint: Rect | None = None,
           search_other_pages: bool = True) -> GroundResult:
    """Привязка одной записи. `hint` — область блока из разбора (таблица, ячейка,
    абзац): в ней выбираем вхождение фрагмента и ищем число, если его нет во фрагменте."""
    reasons: list[str] = []
    is_figure = kind == "figure"
    vf = ValueFinder(raw_value)

    if not 1 <= page <= doc.page_count:
        return GroundResult("needs_review", "none", ["page_out_of_range"], page)
    if not norm_text(fragment or ""):
        return GroundResult("needs_review", "none", ["fragment_empty"], page)

    pt = doc.page_text(page)
    if pt is None:
        return GroundResult("needs_review", "visual", ["no_text_layer"], page)
    engine = "ocr" if pt.source == "ocr" else "pymupdf"

    matches = pt.find(fragment)
    if not matches:
        res = GroundResult("needs_review", "ocr" if engine == "ocr" else "none", [], page, engine=engine)
        if engine == "ocr":
            res.reasons.append("ocr_unverified")
            _fuzzy_ocr(pt, fragment, res)
            return res
        engines = doc.checker_engines(page, fragment)
        if engines:  # чекер цитату найдёт, но наш индекс слов разошёлся (диакритика, служебные символы)
            res.engine, res.checker_ok = engines[0] + "_text", True
            res.rects = [r.as_dict() for r in doc.search_rects(page, fragment)]
            res.reasons.append("checker_text_only" if res.rects else "no_bbox")
            return res
        res.checker_ok = False
        if search_other_pages:
            res.found_pages = [p for p in range(1, doc.page_count + 1)
                               if p != page and (t := doc.page_text(p)) is not None and t.find(fragment, 1)]
        res.reasons.append("wrong_page" if res.found_pages else "fragment_not_found")
        return res

    checker_ok: bool | None = None  # для OCR-страниц чекер использует Tesseract: заранее неизвестно
    if engine != "ocr":
        checker_ok = bool(doc.checker_engines(page, fragment))
        if not checker_ok:
            reasons.append("checker_mismatch")
    total = len(matches)
    matches = _pick(pt, matches, hint, vf)
    if len(matches) > 1:
        reasons.append("ambiguous_location")
    best = matches[0]
    rects = pt.rects(best.word_ids)

    value_in_frag: bool | None = None
    value_where: str | None = None
    value_match: str | None = None
    vids: list[int] = []
    if vf:
        value_match = vf.in_text(pt.match_text(best))
        value_in_frag = value_match is not None
        if value_in_frag:
            vids, _ = vf.words(pt, best.word_ids)
            value_where = "fragment"
        elif is_figure:
            reasons.append("figure_visual_only")
        else:
            if hint is not None:
                vids, value_match = vf.words(pt, pt.words_in(hint))
                value_where = "block" if vids else None
                if len(vids) > 1 and len({pt.words[i].line for i in vids}) > 1:
                    reasons.append("ambiguous_value")
            if not vids:
                vids, value_match = vf.words(pt)
                value_where = "page" if vids else None
                reasons.append("value_not_in_fragment" if vids else "value_not_found")
    elif is_figure:
        reasons.append("figure_visual_only")

    if not rects:
        reasons.append("no_bbox")

    if engine == "ocr":
        mode: Mode = "ocr"
    elif is_figure and not value_in_frag:
        mode = "visual"
    elif kind == "table":
        mode = "table"
    else:
        mode = "text"

    return GroundResult(
        status="needs_review" if reasons else "verified",
        mode=mode, reasons=reasons, page=page,
        rects=[r.as_dict() for r in rects],
        value_rects=[r.as_dict() for r in pt.rects(vids[:50])],
        candidates=total, value_in_fragment=value_in_frag, value_where=value_where,
        value_match=value_match, engine=engine, region=hint.as_dict() if hint else None,
        checker_ok=checker_ok,
    )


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


def to_viewer(rect: dict, page_height: float | None = None) -> dict:
    """Формат для streamlit-pdf-viewer: {page, x, y, width, height} в points, top-left."""
    return {"page": rect["page"], "x": rect["x0"], "y": rect["y0"],
            "width": rect["x1"] - rect["x0"], "height": rect["y1"] - rect["y0"]}


def union_rect(rects: list[dict]) -> dict | None:
    u = union([Rect(**r) for r in rects])
    return u.as_dict() if u else None
