"""Lossless normalization. Explicit evidence is required for numeric scales."""
from copy import deepcopy
from decimal import Decimal
import math
import re
import tokenize
import pint
from core.rules import metric_spec
from core.contracts import adapt_record
from core.numbers import decimal_or_none, join_approx, parse_number, split_reported

UNITS = pint.UnitRegistry(non_int_type=Decimal)
UNITS.define("token = [token]")
UNITS.define("word = [word]")
UNITS.define("character = [character]")
ALIASES = {"%": "percent", "fraction": "dimensionless", "ratio": "dimensionless",
           "1": "dimensionless", "tokens": "token", "words": "word", "chars": "character",
           "mA/cm²": "mA/cm^2", "mW/cm²": "mW/cm^2", "W/m²": "W/m^2"}
SCALE_UNITS = {"fraction": "dimensionless", "percent": "percent"}
# pint разбирает строку единицы токенизатором Python: на тексте вроде «Cohen's κ» или «3x» он бросает
# tokenize.TokenError / SyntaxError — это не PintError, и без перехвата падала нормализация всей статьи (RAG D012).
UNIT_ERRORS = (pint.PintError, ValueError, TypeError, AssertionError, ArithmeticError, tokenize.TokenError,
               SyntaxError)


def unit_name(unit):
    if not isinstance(unit, str):
        return None
    unit = unit.strip().replace('−', '-').replace('²', '^2').replace('·', '*').replace('Ω', 'ohm')
    unit = re.sub(r'\bOhm\b', 'ohm', unit)
    unit = re.sub(r'\b(cm|mm|m)2\b', r'\1^2', unit)
    unit = re.sub(r'\b(cm|mm|m)\s*-\s*2\b', r'\1^-2', unit)
    unit = re.sub(r'\bs\s*-\s*1\b', 's^-1', unit)
    return ALIASES.get(unit, unit) or None


def same_unit(left, right) -> bool:
    """Equal spellings or exactly the same unit for pint (mA cm-2 and mA/cm^2)."""
    left, right = unit_name(left), unit_name(right)
    if left == right:
        return True
    if not left or not right:
        return False
    try:
        return UNITS.Quantity(Decimal(1), left).to(right).magnitude == 1
    except UNIT_ERRORS:
        return False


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
    out["normalized_spread"] = None
    if value is None or value == "":
        return finish("not_reported", "Числовое значение не сообщено; исходная запись сохранена.")
    source_unit = unit_name(raw.get("unit"))
    spread = record.get("spread_value")
    parts = split_reported(value)
    if parts and parts.get("asymmetric"):
        return finish("ambiguous", "Асимметричный разброс (+a/−b) не сводится к одному spread_value; raw сохранён.")
    if parts and (parts["spread"] is not None or parts["unit"]):
        # «21.5 ± 0.5 %»: основное значение, разброс и единица разделяются, а не объявляются ошибкой.
        if parts["unit"]:
            printed = unit_name(parts["unit"])
            if source_unit and not same_unit(printed, source_unit):
                return finish("ambiguous", f"Единица в значении ({parts['unit']}) противоречит raw_unit; raw сохранён.")
            source_unit = printed
        if parts["spread"] is not None:
            spread = parts["spread"]
        value = join_approx(parts["approx"], parts["value"])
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
        if source_unit == "score":
            return finish("ambiguous", "Для score нужны определение метрики и шкала из источника; по величине числа они не определяются.")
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
        if source_unit == "score":
            if not evidenced_scale:
                return finish("ambiguous", "Шкала score неизвестна: требуется явное подтверждение из текста или заголовка.")
            source_unit = None  # 'score' itself never defines percent or fraction.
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
    except UNIT_ERRORS:
        return finish("invalid", f"Несовместимые или неизвестные единицы: {source_unit} → {target_unit}.")
    if not math.isfinite(float(quantity.magnitude)):
        return finish("invalid", "Преобразование не дало конечного числа.")
    out["normalized"] = {"value": float(quantity.magnitude), "unit": target_unit}
    if spread is not None and spread != "":
        spread_number = decimal_or_none(spread)
        if spread_number is not None:
            out["normalized_spread"] = abs(float(UNITS.Quantity(spread_number, source_unit).to(target_unit).magnitude))
    return finish("normalized", ("Приближённое значение; " if approximate else "") + ("Разделитель согласован с decimal_separator/metric_value; " if "," in str(value) else "") + f"pint: {number:g} {source_unit} → {quantity.magnitude:g} {target_unit}; raw сохранён.")


def normalize_records(records: list[dict], domain: str) -> list[dict]:
    return [normalize_record(record, domain) for record in records]


def normalize_illumination(record: dict) -> dict:
    """Normalize an explicitly reported illumination pair through the Pin contract.

    No standard illumination or unit is inferred. The diagnostic is JSON-safe
    and preserves both raw components even when normalization is impossible.
    """
    from core.contracts import missing
    from core.rules import context
    ctx = context(adapt_record(record))
    raw = {"value": ctx.get("light_intensity"), "unit": ctx.get("intensity_unit")}
    absent = [key for key in ("light_intensity", "intensity_unit") if missing(ctx.get(key))]
    result = {"raw": deepcopy(raw), "normalized": {"value": None, "unit": "mW/cm^2"},
              "missing_fields": absent, "status": "not_evaluable", "reason": None}
    if absent:
        result["reason"] = "missing_context"
        return result
    try:
        UNITS.Quantity(Decimal(1), unit_name(raw["unit"])).to("mW/cm^2")
    except UNIT_ERRORS:
        result["reason"] = "unsupported_intensity_unit"
        return result
    row = normalize_record({"metric": "Pin", "raw": raw}, "solar")
    result["normalized"] = row["normalized"]
    result["message"] = row["normalization_note"]
    if row["normalization_status"] != "normalized":
        result["reason"] = "invalid_intensity_value"
    elif row["normalized_value"] <= 0:
        result["reason"] = "nonpositive_intensity"
    else:
        result["status"] = "normalized"
    return result


def reported_numeric_pair(record: dict) -> dict:
    """Preserve a finite reported scalar without claiming a normalized scale.

    A number/unit conflict, interval or ambiguous separator is not resolved by
    choosing the model's preferred value. Zero is a valid reported number.
    """
    record = adapt_record(record)
    raw = record['raw']
    value, unit = raw.get('value'), raw.get('unit')
    if value is None or value == '':
        value, unit = record.get('metric_value'), record.get('metric_unit')
    parts = split_reported(value)
    if parts and parts.get('asymmetric'):
        return {'value': None, 'unit': unit, 'reason': 'non_scalar_value'}
    if parts:
        printed = parts.get('unit')
        if printed and unit and not same_unit(printed, unit):
            return {'value': None, 'unit': unit, 'reason': 'conflicting_units'}
        unit = unit or printed
        value = join_approx(parts.get('approx'), parts['value'])
    amount, status, _, suffix = parse_number(value, record, unit_name(unit))
    if suffix:
        if unit and not same_unit(unit, '%'):
            return {'value': None, 'unit': unit, 'reason': 'conflicting_units'}
        unit = unit or '%'
    if status != 'parsed' or not math.isfinite(float(amount)):
        return {'value': None, 'unit': unit, 'reason': 'ambiguous_number' if status == 'ambiguous' else 'non_numeric_value'}
    return {'value': float(amount), 'unit': unit, 'reason': 'reported_number_preserved'}
