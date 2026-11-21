"""Russian labels and small visual components for SciExtract."""

from base64 import b64encode
from functools import lru_cache
from html import escape
from pathlib import Path

import streamlit as st


DOMAINS = {"solar": "Солнечные", "rag": "RAG"}
EXTRACTION = {
    "extracted": ("Извлечено", "ok"),
    "present_not_extractable": ("Есть в статье, не извлечено", "warning"),
    "absent": ("Не указано", ""),
}
NORMALIZATION = {
    "normalized": ("Нормализовано", "ok"),
    "ambiguous": ("Неоднозначно", "warning"),
    "not_reported": ("Не указано", ""),
    "invalid": ("Некорректное значение", "error"),
    "unsupported": ("Преобразование недоступно", "warning"),
}
SOURCE = {
    "pending": ("Ожидает сверки", ""),
    "verified": ("Источник подтверждён", "ok"),
    "visual_only": ("Найдена область", "warning"),
    "needs_review": ("Нужна ручная сверка", "warning"),
}
ISSUE = {"violation": ("Нарушение", "error"), "not_evaluable": ("Проверка невозможна", "warning")}
ATTEMPT = {
    "ok": ("Обработка завершена", "ok"),
    "failed": ("Ошибка обработки", "error"),
    "incomplete": ("Неполный прогон", "error"),
    "needs_review": ("Нужно решение", "warning"),
}
MODE = {
    "dev_gold_replay": "Воспроизведение эталона",
    "dev_gold": "Воспроизведение эталона",
    "pipeline": "Рабочий прогон",
    "demo": "Демо · синтетические данные",
}
SEVERITY = {"info": "Информация", "warning": "Предупреждение", "error": "Ошибка"}
METHOD = {"native": "Текст PDF", "ocr": "OCR", "visual": "Визуальная сверка"}


@lru_cache(maxsize=1)
def stylesheet() -> str:
    root = Path(__file__).resolve().parent
    rules = []
    for weight, name in ((400, "Regular"), (500, "Medium")):
        data = b64encode((root / "assets" / f"Poppins-{name}.ttf").read_bytes()).decode("ascii")
        rules.append(f'@font-face{{font-family:Poppins;src:url("data:font/ttf;base64,{data}") '
                     f'format("truetype");font-weight:{weight};font-display:swap;}}')
    return "<style>" + "".join(rules) + (root / "style.css").read_text(encoding="utf-8") + "</style>"


def known(value) -> bool:
    return value is not None and value != ""


def show(value) -> str:
    if not known(value):
        return "Не указано"
    if isinstance(value, bool):
        return "Да" if value else "Нет"
    if isinstance(value, (list, tuple)):
        return ", ".join(map(str, value)) or "Не указано"
    return str(value)


def value_label(value, unit) -> str:
    if not known(value):
        return "Не указано"
    if not known(unit) or unit == "dimensionless":
        return show(value)
    return f"{show(value)} {unit}"


def result_value(fields: dict) -> str:
    if fields.get("normalization_status") == "normalized" and known(fields.get("normalized_value")):
        return value_label(fields["normalized_value"], fields.get("normalized_unit"))
    if known(fields.get("raw_value")):
        return value_label(fields["raw_value"], fields.get("raw_unit")) + " (исх.)"
    return value_label(fields.get("metric_value"), fields.get("metric_unit"))


def metric_label(fields: dict) -> str:
    metric = show(fields.get("metric_name"))
    k = fields.get("metric_k")
    if known(fields.get("metric_name")) and known(k) and "@" not in metric:
        return f"{metric}@{k}"
    return metric


def status_text(mapping, value) -> str:
    return mapping.get(value, (show(value), ""))[0]


def status_chip(mapping, value) -> str:
    label, color = mapping.get(value, (show(value), ""))
    return f'<span class="se-chip se-{color}">{escape(label)}</span>'


def facts(rows) -> None:
    items = "".join(f"<dt>{escape(label)}</dt><dd>{escape(show(value))}</dd>" for label, value in rows)
    if items:
        st.html(f'<dl class="se-facts">{items}</dl>')


def title(text: str, level: int = 2) -> None:
    st.html(f"<h{level}>{escape(text)}</h{level}>")


def empty(message: str) -> None:
    st.html(f'<div class="se-empty"><span class="se-empty-icon" aria-hidden="true">▤</span>'
            f'<span>{escape(message)}</span></div>')


def pdf_image(image: bytes, width: str, page: int) -> None:
    data = b64encode(image).decode("ascii")
    st.html(f'<div class="se-pdf"><img src="data:image/png;base64,{data}" '
            f'style="width:{width}" alt="Страница {page} PDF"></div>')
