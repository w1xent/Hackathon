"""Lossless normalization. Explicit evidence is required for numeric scales."""
from copy import deepcopy
from decimal import Decimal
import math
import re
import pint
from core.rules import metric_spec
from core.contracts import adapt_record
from core.numbers import parse_number

UNITS = pint.UnitRegistry(non_int_type=Decimal)
UNITS.define("token = [token]")
UNITS.define("word = [word]")
UNITS.define("character = [character]")
ALIASES = {"%": "percent", "fraction": "dimensionless", "ratio": "dimensionless",
           "1": "dimensionless", "tokens": "token", "words": "word", "chars": "character",
           "mA/cm²": "mA/cm^2", "mW/cm²": "mW/cm^2", "W/m²": "W/m^2"}
SCALE_UNITS = {"fraction": "dimensionless", "percent": "percent"}


def unit_name(unit):
    if not isinstance(unit, str):
        return None
    unit = unit.strip().replace('−', '-').replace('²', '^2')
    unit = re.sub(r'\b(cm|mm|m)2\b', r'\1^2', unit)
    unit = re.sub(r'\b(cm|mm|m)\s*-\s*2\b', r'\1^-2', unit)
    unit = re.sub(r'\bs\s*-\s*1\b', 's^-1', unit)
    return ALIASES.get(unit, unit) or None


def normalize_record(record: dict, domain: str) -> dict:
    """Return a deep copy; raw, source, context and extraction status survive unchanged.

    Accepted raw shape is {value, unit}; flat value/unit is an integration adapter.
    scale_evidence must contain nonempty text and kind 'text' or 'header'. It is
    extraction evidence, not a claim that grounding has verified the source.
    """
    record = adapt_record(record)
    out = deepcopy(record)
    raw = deepcopy(record.get("raw", {"value": record.get("value"), "unit": record.get("unit")}))
    out["raw"] = raw
    out["normalized"] = {"value": None, "unit": None}

    def finish(status, note):
        out["normalized_value"] = out["normalized"]["value"]
        out["normalized_unit"] = out["normalized"]["unit"]
        out["normalization_status"] = status
        out["normalization_note"] = note
        return out

    value = raw.get("value")
    if value is None or value == "":
        return finish("not_reported", "Числовое значение не сообщено; исходная запись сохранена.")
    source_unit = unit_name(raw.get("unit"))
    number, parsed_status, approximate, suffix = parse_number(value, record, source_unit)
    out["value_approximate"] = approximate
    if parsed_status != "parsed":
        return finish(parsed_status, "Разделитель числа неоднозначен: нужны decimal_separator или согласованное metric_value с той же единицей." if parsed_status == "ambiguous" else
                      "Значение не является одиночным конечным числом; интервалы и ± не угадываются.")
    if suffix:
        if source_unit not in {None, "percent"}:
            return finish("ambiguous", "Знак % в числе противоречит исходной единице.")
        source_unit = "percent"
    spec = metric_spec(record, domain)
    if spec is None:
        return finish("unsupported", "Метрика отсутствует в словаре: единица, шкала и пределы не предполагаются.")
    out["canonical_metric"] = spec["name"]
    target_unit = spec.get("unit")
    scale = record.get("scale")
    evidence = record.get("scale_evidence") or {}
    if spec.get("require_scale_evidence"):
        explicit_scale = {"percent": "percent", "dimensionless": "fraction"}.get(source_unit)
        evidenced_scale = scale if (evidence.get("kind") in {"text", "header"} and
                                    isinstance(evidence.get("text"), str) and evidence["text"].strip()) else None
        if evidenced_scale and evidenced_scale not in SCALE_UNITS:
            return finish("ambiguous", "Неизвестная шкала: ожидается fraction или percent.")
        if explicit_scale and evidenced_scale and explicit_scale != evidenced_scale:
            return finish("ambiguous", "Единица и подтверждение шкалы противоречат друг другу.")
        if source_unit and not explicit_scale:
            return finish("invalid", "Единица не соответствует безразмерной метрике.")
        if not explicit_scale and not evidenced_scale:
            return finish("ambiguous", "Шкала не указана в единице, тексте или заголовке; по величине числа она не угадывается.")
        source_unit = SCALE_UNITS[explicit_scale or evidenced_scale]
    if not source_unit:
        return finish("ambiguous", "Исходная единица неизвестна; преобразование невозможно.")
    if spec["name"] in {"chunk_size", "chunk_overlap"}:
        if source_unit not in {"token", "word", "character"}:
            return finish("invalid", "Размер чанка требует token, word или character; проценты без определения не переводятся в длину.")
        target_unit = source_unit
    try:
        quantity = UNITS.Quantity(number, source_unit).to(target_unit)
    except (pint.PintError, ValueError, TypeError, AssertionError):
        return finish("invalid", f"Несовместимые или неизвестные единицы: {source_unit} → {target_unit}.")
    if not math.isfinite(float(quantity.magnitude)):
        return finish("invalid", "Преобразование не дало конечного числа.")
    out["normalized"] = {"value": float(quantity.magnitude), "unit": target_unit}
    return finish("normalized", ("Приближённое значение; " if approximate else "") + ("Разделитель согласован с decimal_separator/metric_value; " if "," in str(value) else "") + f"pint: {number:g} {source_unit} → {quantity.magnitude:g} {target_unit}; raw сохранён.")


def normalize_records(records: list[dict], domain: str) -> list[dict]:
    return [normalize_record(record, domain) for record in records]
