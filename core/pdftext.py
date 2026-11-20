"""Текст страницы со словами и координатами: поиск цитаты и прямоугольники.

Система координат везде одна: PDF points, начало в левом верхнем углу
страницы (как в PyMuPDF), страницы нумеруются с 1.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Literal

import pymupdf

from .textnorm import loose_key, nfkc, norm_text

Source = Literal["pdf", "ocr"]


@dataclass(frozen=True)
class Word:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    line: tuple  # ключ строки: слова одной строки дают один прямоугольник


@dataclass
class Rect:
    page: int
    x0: float
    y0: float
    x1: float
    y1: float

    def as_dict(self) -> dict:
        return {"page": self.page, "x0": round(self.x0, 2), "y0": round(self.y0, 2),
                "x1": round(self.x1, 2), "y1": round(self.y1, 2)}

    def intersects(self, o: "Rect", pad: float = 0.0) -> bool:
        return not (self.x1 + pad < o.x0 or o.x1 + pad < self.x0 or
                    self.y1 + pad < o.y0 or o.y1 + pad < self.y0)

    def center(self) -> tuple[float, float]:
        return (self.x0 + self.x1) / 2, (self.y0 + self.y1) / 2


@dataclass
class Match:
    start: int
    end: int
    word_ids: list[int]
    partial_word: bool  # совпадение начинается или кончается внутри слова
    hyphen_mode: str  # "join" или "keep"


@dataclass
class _Index:
    text: str
    char2word: list[int]  # -1 для пробела-разделителя


@dataclass
class PageText:
    page: int  # с 1
    width: float
    height: float
    words: list[Word]
    source: Source = "pdf"
    _idx: dict[str, _Index] = field(default_factory=dict, repr=False)

    # ------------------------------------------------------------ построение
    @classmethod
    def from_pymupdf(cls, page, unclipped: bool = False) -> "PageText":
        # unclipped: MuPDF по умолчанию отбрасывает символы, чей шрифтовой bbox «выходит» за
        # страницу. Иногда так пропадают видимые слова, которые есть в pypdf (таблицы D004 и D021
        # Solar), но иногда — и скрытые копии текста. Поэтому без отсечения — только запасной путь.
        flags = pymupdf.TEXTFLAGS_WORDS & ~pymupdf.TEXT_MEDIABOX_CLIP if unclipped else pymupdf.TEXTFLAGS_WORDS
        raw = page.get_text("words", sort=False, flags=flags)
        if page.rotation:
            # PyMuPDF отдаёт слова в системе неповёрнутой страницы, а Docling и просмотрщик —
            # в системе отображаемой (повёрнутой). Приводим всё к отображаемой.
            m = page.rotation_matrix
            raw = [(*tuple(pymupdf.Rect(x0, y0, x1, y1) * m), t, b, ln, wn) for x0, y0, x1, y1, t, b, ln, wn in raw]
        r = page.rect
        ws = [Word(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1), t, (b, ln))
              for x0, y0, x1, y1, t, b, ln, _ in raw
              if -2 <= (x0 + x1) / 2 <= r.width + 2 and -2 <= (y0 + y1) / 2 <= r.height + 2]
        return cls(page.number + 1, r.width, r.height, ws, "pdf")

    @classmethod
    def from_words(cls, page: int, width: float, height: float,
                   words: Iterable[dict], source: Source = "ocr") -> "PageText":
        ws = [Word(w["x0"], w["y0"], w["x1"], w["y1"], w["text"], tuple(w.get("line", (i,))))
              for i, w in enumerate(words)]
        return cls(page, width, height, ws, source)

    @property
    def has_text(self) -> bool:
        return any(w.text.strip() for w in self.words)

    # ------------------------------------------------------------ индекс
    def _index(self, hyphen_mode: str) -> _Index:
        if hyphen_mode in self._idx:
            return self._idx[hyphen_mode]
        if hyphen_mode == "loose":  # только [a-z0-9.%], с отображением на слова
            base = self._index("join")
            chars, c2w = [], []
            for ch, w in zip(base.text, base.char2word):
                k = loose_key(ch)
                if k and w >= 0:
                    chars.append(k)
                    c2w.extend([w] * len(k))
            idx = _Index("".join(chars), c2w)
            self._idx["loose"] = idx
            return idx
        parts: list[str] = []
        c2w: list[int] = []
        prev: Word | None = None
        for i, w in enumerate(self.words):
            t = nfkc(w.text)
            if not t:
                continue
            glue = " "
            if prev is not None and prev.line != w.line and parts and parts[-1].endswith("-") \
                    and len(parts[-1]) > 1 and parts[-1][-2].isalnum() and t[0].isalnum():
                # перенос слова на границе строк
                glue = ""
                if hyphen_mode == "join":
                    parts[-1] = parts[-1][:-1]
                    c2w.pop()
            if parts and glue:
                parts.append(glue)
                c2w.append(-1)
            parts.append(t)
            c2w.extend([i] * len(t))
            prev = w
        idx = _Index("".join(parts), c2w)
        self._idx[hyphen_mode] = idx
        return idx

    def text(self, hyphen_mode: str = "join") -> str:
        return self._index(hyphen_mode).text

    # ------------------------------------------------------------ поиск
    def find(self, fragment: str, max_hits: int = 200, loose: bool = True) -> list[Match]:
        """Все вхождения цитаты на странице: буквально после нормализации, а если
        их нет — в мягкой форме (без пробелов, знаков и регистра)."""
        out = self._find(fragment, max_hits, ("join", "keep"))
        if not out and loose:
            out = self._find(fragment, max_hits, ("loose",))
        return out

    def _find(self, fragment: str, max_hits: int, modes: tuple[str, ...]) -> list[Match]:
        out: list[Match] = []
        seen: set[tuple[int, ...]] = set()
        forms = {"join": lambda f: norm_text(f, join_hyphens=True),
                 "keep": lambda f: norm_text(f, join_hyphens=False),
                 "loose": loose_key}
        for mode, frag in ((m, forms[m](fragment)) for m in modes):
            if not frag:
                continue
            idx = self._index(mode)
            pos = idx.text.find(frag)
            while pos != -1 and len(out) < max_hits:
                end = pos + len(frag)
                wids = sorted({w for w in idx.char2word[pos:end] if w >= 0})
                key = tuple(wids)
                if wids and key not in seen:
                    seen.add(key)
                    partial = (pos > 0 and idx.char2word[pos - 1] == idx.char2word[pos]) or \
                              (end < len(idx.char2word) and idx.char2word[end] == idx.char2word[end - 1])
                    out.append(Match(pos, end, wids, partial, mode))
                pos = idx.text.find(frag, pos + 1)
        # целые слова раньше частичных совпадений
        out.sort(key=lambda m: (m.partial_word, m.start))
        return out

    def match_text(self, m: Match) -> str:
        if m.hyphen_mode == "loose":
            return " ".join(nfkc(self.words[i].text) for i in m.word_ids)
        return self._index(m.hyphen_mode).text[m.start:m.end]

    # ------------------------------------------------------------ прямоугольники
    def rects(self, word_ids: Iterable[int]) -> list[Rect]:
        """Объединённый прямоугольник на каждую строку текста."""
        lines: dict[tuple, list[Word]] = {}
        for i in word_ids:
            w = self.words[i]
            lines.setdefault(w.line, []).append(w)
        out = [Rect(self.page, min(w.x0 for w in ws), min(w.y0 for w in ws),
                    max(w.x1 for w in ws), max(w.y1 for w in ws)) for ws in lines.values()]
        out.sort(key=lambda r: (r.y0, r.x0))
        return out

    def words_in(self, box: Rect, pad: float = 1.0) -> list[int]:
        return [i for i, w in enumerate(self.words)
                if Rect(self.page, w.x0, w.y0, w.x1, w.y1).intersects(box, pad)]


def union(rects: list[Rect]) -> Rect | None:
    if not rects:
        return None
    return Rect(rects[0].page, min(r.x0 for r in rects), min(r.y0 for r in rects),
                max(r.x1 for r in rects), max(r.y1 for r in rects))
