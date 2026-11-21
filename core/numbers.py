"""Parse a single reported number without guessing an ambiguous separator."""
from decimal import Decimal, InvalidOperation
import re

APPROX = r'(?:[~∼≈]|about\b|approximately\b|around\b|nearly\b|close\s+to\b|ca\.)'
_NUM = r'[+\-−]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)(?:[eE][+\-−]?\d+)?'
_PM = r'(?:±|\+/-|\+/−|\+-|\+−)'
_REPORTED = re.compile(
    rf'^\s*(?P<approx>{APPROX}\s*)?(?P<main>{_NUM})\s*'
    rf'(?:{_PM}\s*(?P<spread>{_NUM}))?\s*(?P<unit>[^\d\s±+\-−–—.,][^±]*?)?\s*$', re.I)
_ASYMMETRIC = re.compile(rf'^\s*(?:{APPROX}\s*)?{_NUM}\s*(?:\+\s*{_NUM}\s*/\s*[-−]\s*{_NUM}|[-−]\s*{_NUM}\s*/\s*\+\s*{_NUM})', re.I)


def split_reported(value):
    """Split a printed value such as '21.5 ± 0.5 %' into its parts without converting them.

    Returns {'approx', 'value', 'spread', 'unit'} with strings as printed (unit may be None),
    {'asymmetric': True} for '+a/−b' spreads, or None if the text is not one reported number.
    The spread is the magnitude printed after ±; a ± spread has no sign of its own.
    """
    if not isinstance(value, str):
        return None
    if _ASYMMETRIC.match(value):
        return {'asymmetric': True}
    match = _REPORTED.match(value)
    if not match:
        return None
    return {'approx': (match['approx'] or '').strip(), 'value': match['main'].replace('−', '-'),
            'spread': match['spread'].replace('−', '-') if match['spread'] else None,
            'unit': match['unit'].strip() if match['unit'] else None}


def join_approx(approx, value):
    """'about' + '21.5' -> 'about 21.5'; '~' + '21.5' -> '~21.5'. Keeps the approximate marker."""
    approx = (approx or "").strip()
    if not approx:
        return value
    return f"{approx} {value}" if approx[-1].isalpha() or approx[-1] == "." else approx + value


def decimal_or_none(text):
    """A spread or standalone number: a comma counts as a decimal mark only when it
    cannot be a thousands separator (not exactly three digits after it)."""
    if text is None:
        return None
    text = str(text).strip().replace('−', '-')
    if ',' in text:
        if re.fullmatch(r'[+-]?\d+,\d{3}', text) or text.count(',') > 1:
            return None
        text = text.replace(',', '.')
    try:
        number = Decimal(text)
    except InvalidOperation:
        return None
    return number if number.is_finite() else None


def parse_number(value, record, source_unit):
    if isinstance(value, bool):
        return None, 'invalid', False, None
    text = str(value).strip()
    approximate = bool(re.match(rf'^{APPROX}', text, re.I))
    text = re.sub(rf'^{APPROX}\s*', '', text, flags=re.I)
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
