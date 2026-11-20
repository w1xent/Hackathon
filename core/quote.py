"""Подбор дословной цитаты для значения.

Роль 3 (извлечение) знает страницу, значение и, по возможности, блок или ячейку.
Модель может пересказать или исказить цитату, поэтому `suggest_fragment` строит её
из слов самого PDF: самый короткий фрагмент вокруг напечатанного числа, который
- содержит это число;
- встречается на странице один раз (место однозначно);
- будет засчитан проверяющим скриптом комплекта (`PdfDoc.checker_engines`).

    from core.quote import suggest_fragment
    s = suggest_fragment(doc, page=6, raw_value=".204", hint=Rect(6, *cell["bbox"]))
    s["fragment"], s["rects"], s["status"]
"""
from __future__ import annotations

from .ground import PdfDoc, ValueFinder, label_word_count
from .pdftext import PageText, Rect
from .textnorm import norm_text


def _windows(pt: PageText, vid: int, max_left: int, max_right: int):
    """Окна слов вокруг слова с числом в пределах одного блока PyMuPDF.
    Порядок: сначала короче, при равной длине — больше контекста слева."""
    block = pt.words[vid].line[0]
    lo = vid
    while lo > 0 and vid - lo < max_left and pt.words[lo - 1].line[0] == block:
        lo -= 1
    hi = vid
    while hi + 1 < len(pt.words) and hi - vid < max_right and pt.words[hi + 1].line[0] == block:
        hi += 1
    left_max, right_max = vid - lo, hi - vid
    start = 2 if left_max + right_max >= 1 else 1  # хотя бы одно соседнее слово, если есть
    for total in range(start, left_max + right_max + 2):
        for left in range(min(left_max, total - 1), -1, -1):
            right = total - 1 - left
            if right <= right_max:
                yield list(range(vid - left, vid + right + 1))


_STOP = {"of", "the", "a", "an", "and", "or", "to", "in", "on", "at", "is", "was", "were", "be", "by",
          "with", "for", "as", "that", "this", "from", "than", "while", "which", "its", "it", "are"}


def _informative(pt: PageText, win: list[int], vid: int) -> bool:
    """В окне есть содержательное слово кроме самого числа («PCE of 17.06», а не «of 17.06»)."""
    for i in win:
        if i == vid:
            continue
        w = "".join(ch for ch in pt.words[i].text.lower() if ch.isalpha())
        if len(w) >= 2 and w not in _STOP:
            return True
    return False


def _is_label_number(pt: PageText, vid: int) -> bool:
    """Число — номер в метке подписи («Figure 6», «Table 2»), а не значение."""
    lo = max(0, vid - 7)  # «F I G U R E 5» занимает до 7 слов
    for start in range(lo, vid):
        text = " ".join(pt.words[i].text for i in range(start, vid + 1))
        if label_word_count(text) == vid - start + 1:
            return True
    return False


def _candidates(pt: PageText, ids: list[int], max_left: int, max_right: int):
    """Сначала окна с содержательным словом, затем любые (для таблиц из одних чисел)."""
    for strict in (True, False):
        for vid in ids:
            for win in _windows(pt, vid, max_left, max_right):
                if _informative(pt, win, vid) == strict:
                    yield vid, win


def suggest_fragment(doc: PdfDoc, page: int, raw_value: str, *, hint: Rect | None = None,
                     max_left: int = 6, max_right: int = 3) -> dict:
    """Дословная цитата с числом. status: ok | ambiguous | not_checker_safe | value_not_found |
    no_text_layer | no_number. Для ok/ambiguous: fragment, rects, value_rects."""
    out = {"status": None, "fragment": None, "page": page, "rects": [], "value_rects": [],
           "value_where": None, "checker_ok": None, "unique": None}
    if not 1 <= page <= doc.page_count:
        out["status"] = "page_out_of_range"
        return out
    pt = doc.page_text(page)
    if pt is None:
        pt = doc.tesseract_page(page)  # скан без слов RapidOCR: слова Tesseract (как у чекера --ocr)
    if pt is None:
        out["status"] = "no_text_layer"
        return out
    vf = ValueFinder(raw_value)
    if not vf:
        out["status"] = "no_number"
        return out
    ids, _ = vf.words(pt, pt.words_in(hint, pad=-1.0) if hint is not None else None)
    out["value_where"] = "block" if hint is not None and ids else "page"
    if not ids and hint is not None:
        ids, _ = vf.words(pt)
        out["value_where"] = "page_outside_block" if ids else None
    if not ids:
        out["status"] = "value_not_found"
        return out

    fallback = None
    for vid, win in _candidates(pt, ids, max_left, max_right):
        if True:
            frag = norm_text(" ".join(pt.words[i].text for i in win))
            if not vf.in_text(frag) or _is_label_number(pt, vid):
                continue
            # скан: Tesseract (если установлен) должен видеть цитату так же, как чекер с --ocr
            checker_ok = doc.ocr_checker_ok(page, frag) if pt.source == "ocr" else bool(doc.checker_engines(page, frag))
            if checker_ok is False:
                continue
            matches = pt.find(frag, loose=False)
            unique = len(matches) == 1
            res = {**out, "fragment": frag, "rects": [r.as_dict() for r in pt.rects(win)],
                   "value_rects": [r.as_dict() for r in pt.rects([vid])],
                   "checker_ok": checker_ok, "unique": unique}
            if unique:
                res["status"] = "ok"
                return res
            fallback = fallback or {**res, "status": "ambiguous"}
    if fallback:
        return fallback
    out["status"] = "not_checker_safe"
    return out
