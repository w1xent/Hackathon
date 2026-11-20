"""Нормализация текста цитат и разбор чисел.

Нормализация повторяет правила проверяющего скрипта организаторов:
только Unicode (NFKC), пробелы и перенос слова через дефис на границе строк.
Кириллица, цифры и знаки не удаляются.
"""
from __future__ import annotations

import re
import unicodedata

SOFT_HYPHEN = "­"
# Буквально как norm() в tools/check_submission.py (тест tests/test_checker_parity.py)
_HYPHEN_BREAK = re.compile(r"(?<=\w)-\s*\r?\n\s*(?=\w)")
_WS = re.compile(r"\s+")


def nfkc(s: str) -> str:
    return unicodedata.normalize("NFKC", s).replace(SOFT_HYPHEN, "")


def norm_text(s: str, *, join_hyphens: bool = True) -> str:
    """Нормализованная форма для буквального сравнения цитаты с текстом страницы."""
    s = nfkc(s)
    if join_hyphens:
        s = _HYPHEN_BREAK.sub("", s)
    return _WS.sub(" ", s).strip()


_LOOSE_DROP = re.compile(r"[^a-z0-9.%]+")


def loose_key(s: str) -> str:
    """Мягкая форма: нижний регистр, только буквы a-z, цифры, точка и %.
    Повторяет norm() из tools/check_submission.py предметной области 1 (Solar)."""
    s = nfkc(s).replace("−", "-").replace("–", "-")
    return _LOOSE_DROP.sub("", s.lower())


_ALNUM_DROP = re.compile(r"[^a-z0-9.%]+")


def alnum_checker_norm(s: str) -> str:
    """Буквальная копия norm() из tools/check_submission.py комплекта Solar — только для решения
    «засчитает ли чекер». Без NFKC: «R²» даёт «r», а не «r2» (в отличие от loose_key)."""
    s = (s.replace("ﬁ", "fi").replace("ﬂ", "fl").replace("ﬀ", "ff")
         .replace("−", "-").replace("–", "-"))
    return _ALNUM_DROP.sub("", s.lower())


# ---------------------------------------------------------------- числа

MINUS_CHARS = "-−–‒‐"  # дефис, минус, en dash, figure dash, hyphen
_NUM = re.compile(rf"[{MINUS_CHARS}+]?(?:\d+(?:[.,]\d+)*|[.,]\d+)")


def number_tokens(raw: str) -> list[str]:
    """Числовые токены исходной записи значения в порядке появления."""
    return [m.group(0) for m in _NUM.finditer(nfkc(raw or ""))]


def main_number(raw: str) -> str | None:
    toks = number_tokens(raw)
    return toks[0] if toks else None


def number_variants(token: str) -> set[str]:
    """Допустимые способы напечатать то же число: знак минуса, десятичная
    запятая, ведущий ноль, разделитель тысяч."""
    sign, body = "", token
    if body and body[0] in MINUS_CHARS + "+":
        sign, body = body[0], body[1:]
    bodies = {body}
    if body[:1] in ".,":
        bodies.add("0" + body)  # .204 -> 0.204
    elif re.fullmatch(r"0[.,]\d+", body):
        bodies.add(body[1:])  # 0.204 -> .204
    for b in list(bodies):
        if re.fullmatch(r"\d*[.,]\d+", b):  # одна десятичная точка или запятая
            bodies.add(b.replace(".", "\0").replace(",", ".").replace("\0", ","))
    if re.fullmatch(r"\d{1,3}(,\d{3})+", body):  # 12,345 -> 12345
        bodies.add(body.replace(",", ""))
    if re.fullmatch(r"\d{4,}", body):  # 12345 -> 12,345
        bodies.add(f"{int(body):,}")
    signs = {""} if sign in ("", "+") else set(MINUS_CHARS)
    if sign == "+":
        signs.add("+")
    return {s + b for s in signs for b in bodies}


def to_float(token: str) -> float | None:
    """Числовое значение токена: юникодный минус, десятичная запятая, разделитель тысяч."""
    t = nfkc(token).strip()
    sign = -1.0 if t[:1] in MINUS_CHARS else 1.0
    t = t.lstrip(MINUS_CHARS + "+")
    if re.fullmatch(r"\d{1,3}(,\d{3})+(\.\d+)?", t):
        t = t.replace(",", "")
    elif re.fullmatch(r"\d*,\d+", t):
        t = t.replace(",", ".")
    try:
        return sign * float(t)
    except ValueError:
        return None


def numeric_tokens(text: str) -> list[tuple[str, float]]:
    out = []
    for m in _NUM.finditer(nfkc(text)):
        v = to_float(m.group(0))
        if v is not None:
            out.append((m.group(0), v))
    return out


def number_regex(token: str) -> re.Pattern[str]:
    """Регулярка, которая находит число целиком, а не как часть другого числа."""
    alts = sorted(number_variants(token), key=len, reverse=True)
    body = "|".join(re.escape(a) for a in alts)
    # без знака: не совпадаем с отрицательным числом (U+2212); дефис оставляем — он бывает в диапазонах
    signed = token[:1] in MINUS_CHARS
    lb = r"(?<![\d.,])" if signed else r"(?<![\d.,−])"
    return re.compile(rf"{lb}(?:{body})(?![\d]|[.,]\d)")
