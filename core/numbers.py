"""Parse a single reported number without guessing an ambiguous separator."""
from decimal import Decimal, InvalidOperation
import re


def parse_number(value, record, source_unit):
    if isinstance(value, bool):
        return None, 'invalid', False, None
    text = str(value).strip()
    approximate = bool(re.match(r'^(?:[~∼≈]|about\b|approximately\b)', text, re.I))
    text = re.sub(r'^(?:[~∼≈]\s*|(?:about|approximately)\s+)', '', text, flags=re.I)
    suffix = '%' if text.endswith('%') else None
    if suffix:
        text = text[:-1].strip()
    if ',' in text:
        candidates = {}
        # A single comma can denote a decimal separator; grouped triples can
        # denote thousands. Without evidence neither interpretation wins.
        if re.fullmatch(r'[+-]?\d+,\d+(?:[eE][+-]?\d+)?', text):
            candidates['comma'] = text.replace(',', '.')
        if re.fullmatch(r'[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?', text):
            candidates['dot'] = text.replace(',', '')
        selected = record.get('decimal_separator')
        if selected in {',', '.'}:
            chosen = candidates.get('comma' if selected == ',' else 'dot')
            if chosen is None:
                return None, 'invalid', approximate, suffix
            text = chosen
        else:
            # Corroborate, do not silently replace raw with metric_value.
            from core.normalize import unit_name
            other_unit = unit_name(record.get('metric_unit'))
            try:
                other = Decimal(str(record.get('metric_value')))
                matching = {v for v in candidates.values() if Decimal(v) == other}
            except InvalidOperation:
                matching = set()
            if source_unit is None or source_unit != other_unit or len(matching) != 1:
                return None, 'ambiguous', approximate, suffix
            text = matching.pop()
    if not re.fullmatch(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?', text):
        return None, 'invalid', approximate, suffix
    try:
        number = Decimal(text)
    except InvalidOperation:
        return None, 'invalid', approximate, suffix
    return (number, 'parsed', approximate, suffix) if number.is_finite() else (None, 'invalid', approximate, suffix)
