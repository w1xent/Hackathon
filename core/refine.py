"""Deterministic role-3 post-processing of extracted rows.

Runs once after the last LLM pass. Cached answers and their request keys are therefore
unchanged, and an archived run can be replayed with these fixes at no cost. Every step
works on plain dicts (``model_dump(exclude_unset=True)``) and returns diagnostics instead
of silently dropping information. Steps are enabled per domain in ``extract.yaml``
(``postprocess``) so that a domain without an approved vocabulary is not rewritten.
"""

from __future__ import annotations

from copy import deepcopy
import re

from core.normalize import UNITS, same_unit, unit_name
from core.numbers import decimal_or_none, join_approx, split_reported
from core.rules import canonical_metric_name

STEPS = ("metric_names", "value_spread", "cited_reference", "unanchored_results", "shared_layers")

# A primary value introduced only by such a hedge, without a device, is a remark rather
# than a measured characteristic (for example "close to 24 mA/cm2").
_HEDGE = re.compile(r"^\s*(?:close\s+to|nearly|around|roughly|approximately|about|up\s+to|over|"
                    r"more\s+than|less\s+than|higher\s+than|lower\s+than|[<>≤≥])", re.I)
_ABBREVIATIONS = re.compile(r"\b(?:et al|refs?|Refs?|Fig|Figs|Eq|Eqs|e\.g|i\.e|approx|ca|vs|No)\.", re.I)
_BRACKET = re.compile(r"\[\s*\d+[a-z]?(?:\s*[–—\-,;]\s*\d+[a-z]?)*\s*\]")
_REF_WORD = re.compile(r"\bRefs?\.\s*\[?\s*\d+(?:\s*[–—\-,;]\s*\d+)*\s*\]?", re.I)
_AUTHOR_YEAR = re.compile(
    r"\(([^()]*?[A-Z][A-Za-z'’\-]+(?:\s+et\s+al\.?|\s+(?:and|&)\s+[A-Z][A-Za-z'’\-]+)?,?\s*(?:19|20)\d{2}[a-z]?[^()]*)\)")
_LAYER_FIELDS = ("layer_order", "layer_function", "layer_material", "layer_thickness", "thickness_unit",
                 "deposition_method", "annealing_temperature", "annealing_time", "atmosphere")


def refine(steps, records, *, domain, publication_id, sources):
    """Apply the enabled steps in place order and return (records, diagnostics).

    ``records`` maps entity -> list of row dicts; ``sources`` maps parser block/cell IDs to
    parser objects with ``text``/``text_pdf``. Diagnostics are (code, detail, record_id).
    """
    unknown = set(steps) - set(STEPS)
    if unknown:
        raise ValueError(f"Unknown post-processing steps: {sorted(unknown)}")
    records = {entity: [deepcopy(row) for row in rows] for entity, rows in records.items()}
    diagnostics = []
    results = records.get("Result", [])
    for step in STEPS:
        if step not in steps:
            continue
        if step == "metric_names":
            for row in results:
                _metric_name(row, domain)
        elif step == "value_spread":
            for row in results:
                diagnostics.extend(_value_spread(row))
        elif step == "cited_reference":
            for row in results:
                diagnostics.extend(_cited_reference(row, publication_id, sources))
        elif step == "unanchored_results":
            _, found = _unanchored(results, records.get("Measurement", []))
            diagnostics.extend(found)
        elif step == "shared_layers":
            diagnostics.extend(_shared_layers(records, sources))
    return records, diagnostics


def _note(row, text):
    note = row.get("note")
    if note and text in note:
        return
    row["note"] = f"{note}; {text}" if note else text


def _provenance(row):
    provenance = row.get("provenance")
    if provenance is None:
        provenance = row["provenance"] = {}
    return provenance


# 1. Metric names -----------------------------------------------------------------------

def _metric_name(row, domain):
    name = row.get("metric_name")
    canonical = canonical_metric_name(name, domain)
    if canonical == name:
        return
    row["metric_name"] = canonical
    context = _provenance(row).setdefault("context", [])
    if name.strip() and name not in context:
        # The printed label still helps PDF grounding find the row or column.
        context.append(name)


# 2. raw_value / spread_value ------------------------------------------------------------

# Physical quantities that a printed solar value can carry; anything else ("(RS)" parses as
# ronnasiemens, "a" as a year) is a label, not a unit.
_UNIT_KINDS = ("V", "mA/cm^2", "mW/cm^2", "ohm*cm^2", "ohm", "eV", "nm", "cm^2", "hour", "kelvin", "mA")


def is_unit(text):
    if not isinstance(text, str) or re.search(r"[()\[\]]", text):
        return False
    name = unit_name(text)
    if name in {"percent", "dimensionless"}:
        return True
    if not name or not re.search(r"[A-Za-z°]", name):
        return False
    try:
        quantity = UNITS.Quantity(1, name)
        return any(quantity.is_compatible_with(kind) for kind in _UNIT_KINDS)
    except Exception:  # pint raises several unrelated error types for unknown text
        return False


def _value_spread(row):
    raw = row.get("raw_value")
    record_id = row.get("result_id")
    parts = split_reported(raw)
    if parts is None:
        return []
    if parts.get("asymmetric"):
        _note(row, "Асимметричный разброс сохранён в raw_value: одно spread_value его не передаёт")
        return [("asymmetric_spread", f"{raw!r}: spread_value не заполнен", record_id)]
    if parts["spread"] is None and not parts["unit"]:
        return []
    unit, raw_unit = parts["unit"], row.get("raw_unit")
    if unit and not is_unit(unit):
        return []
    if unit and raw_unit and not same_unit(unit, raw_unit):
        _note(row, f"Единица в значении ({unit}) расходится с raw_unit ({raw_unit}); запись не изменена")
        return [("ambiguous_unit", f"{raw!r} при raw_unit={raw_unit!r}", record_id)]
    diagnostics = []
    spread = None
    if parts["spread"] is not None:
        number = decimal_or_none(parts["spread"])
        if number is None:
            _note(row, f"Разброс {parts['spread']!r} с неоднозначным разделителем; запись не изменена")
            return [("ambiguous_spread", f"{raw!r}", record_id)]
        spread = abs(float(number))
        previous = row.get("spread_value")
        if previous is not None and abs(float(previous) - spread) > 1e-12:
            diagnostics.append(("spread_mismatch", f"{raw!r}: модель указала {previous}, в тексте {spread}", record_id))
            _note(row, f"spread_value взят из напечатанного значения ({spread}), модель указала {previous}")
    row["raw_value"] = join_approx(parts["approx"], parts["value"])
    row["raw_unit"] = raw_unit or unit
    if spread is not None:
        row["spread_value"] = spread
    provenance = _provenance(row)
    provenance["raw_value"] = row["raw_value"]
    if row["raw_unit"] is not None:
        provenance["raw_unit"] = row["raw_unit"]
    return diagnostics


# 5. cited_publication_id ----------------------------------------------------------------

def _sentences(text):
    protected = _ABBREVIATIONS.sub(lambda m: m[0].replace(".", "․"), text)
    protected = re.sub(r"(?<=\d)\.(?=\d)", "․", protected)
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z(\[])", protected)
    return [part.replace("․", ".") for part in parts]


def _markers(sentence):
    """Citation markers as printed, with their positions; author-year keeps the inner text."""
    found = []
    for pattern in (_BRACKET, _REF_WORD):
        found.extend((m.start(), m.end(), " ".join(m[0].split())) for m in pattern.finditer(sentence))
    for m in _AUTHOR_YEAR.finditer(sentence):
        found.append((m.start(), m.end(), " ".join(m[1].split())))
    unique = {}
    for start, end, text in sorted(found):
        if not any(s <= start and end <= e for s, e, _ in unique.values()):
            unique[text] = (start, end, text)
    return sorted(unique.values())


_NUMBER_TOKEN = re.compile(r"(?<![\w.,])[+\-−]?\d[\d,]*(?:\.\d+)?(?:[eE][+\-−]?\d+)?(?![\w])")


def _same_number(token, value):
    """Whole numbers only: 21 ≠ 21.5, 210, 2.1e3. Equivalent spellings (21 = 21.0) only via
    explicit parsing; a thousands comma ('1,278') must match as printed."""
    if token == value:
        return True
    left, right = decimal_or_none(token), decimal_or_none(value)
    return left is not None and right is not None and left == right


def _value_positions(sentence, value, markers=()):
    """(start, end) of whole number tokens equal to the value, outside citation markers."""
    plain = re.sub(r"^[~∼≈]\s*|^(?:about|approximately|around|nearly|close\s+to)\s+", "", value, flags=re.I)
    if not plain:
        return []
    return [(m.start(), m.end()) for m in _NUMBER_TOKEN.finditer(sentence)
            if _same_number(m[0].replace("−", "-"), plain.replace("−", "-"))
            and not any(start <= m.start() < end for start, end, _ in markers)]


def cited_reference(texts, value):
    """Return (marker, reason). A marker is taken only from the sentence that prints the value:
    the single marker of that sentence, or the marker printed right after the value with no
    other number in between. Anything else is ambiguous and returns None with a reason."""
    candidates = []
    for text in texts:
        for sentence in _sentences(text or ""):
            markers = _markers(sentence)
            positions = _value_positions(sentence, value, markers)
            if not positions:
                continue
            if len(markers) == 1:
                candidates.append(markers[0][2])
                continue
            for position, value_end in positions:
                after = [m for m in markers if m[0] >= value_end]
                if after:
                    between = sentence[value_end:after[0][0]]
                    if not re.search(r"\d", between):
                        candidates.append(after[0][2])
                        continue
                if markers:
                    candidates.append(None)
    distinct = set(candidates)
    if not candidates:
        return None, "marker_not_found"
    if None in distinct or len(distinct) > 1:
        return None, "ambiguous_marker"
    return distinct.pop(), None


def _cited_reference(row, publication_id, sources):
    if row.get("result_origin") != "cited":
        return []
    record_id = row.get("result_id")
    current = row.get("cited_publication_id")
    if isinstance(current, str) and current.strip():
        if current.strip() != publication_id:
            return []
        row["cited_publication_id"] = None
        _note(row, "cited_publication_id указывал на текущую публикацию и очищен")
    provenance = row.get("provenance") or {}
    texts = []
    for block_id in provenance.get("source_block_ids", []):
        source = sources.get(block_id)
        if source is None:
            continue
        parent = sources.get(source.get("parent")) if source.get("parent") else None
        for item in (source, parent):
            if item:
                texts.extend(t for t in (item.get("text_pdf"), item.get("text")) if t)
    value = split_reported(row.get("raw_value") or "")
    if not texts or not value or value.get("asymmetric"):
        _note(row, "Ссылка на цитируемую работу не определена: нет текста источника")
        return [("cited_reference_missing", "no source text", record_id)]
    marker, reason = cited_reference(dict.fromkeys(texts), value["value"])
    if marker is None:
        text = ("Неоднозначная ссылка на цитируемую работу" if reason == "ambiguous_marker"
                else "Ссылка на цитируемую работу в предложении со значением не найдена")
        _note(row, text)
        return [("cited_reference_" + ("ambiguous" if reason == "ambiguous_marker" else "missing"), text, record_id)]
    row["cited_publication_id"] = marker
    return []


# 6. Values without a device -------------------------------------------------------------

def _measurement_devices(measurements):
    devices = {}
    for row in measurements:
        value = row.get("device_id")
        items = value if isinstance(value, list) else str(value or "").split(";")
        devices[row.get("measurement_id")] = [str(item).strip() for item in items if item and str(item).strip()]
    return devices


def _unanchored(results, measurements=()):
    """Never drop a value. A missing device is taken from the linked measurement only when that
    measurement names exactly one device; otherwise the row stays with the reason in note and
    diagnostics, and it is not presented as a confirmed characteristic of a device."""
    via = _measurement_devices(measurements)
    diagnostics = []
    for row in results:
        record_id = row.get("result_id")
        if row.get("result_origin") == "cited" or row.get("device_id"):
            continue
        raw = row.get("raw_value")
        detail = f"{row.get('metric_name')}={raw!r} {row.get('raw_unit') or ''} p.{row.get('source_page')}".strip()
        measurement = row.get("measurement_id")
        linked = via.get(measurement, []) if measurement else []
        if len(linked) == 1:
            row["device_id"] = linked[0]
            _note(row, f"device_id взят из связанного измерения {measurement}")
            diagnostics.append(("device_from_measurement", f"{detail}: {measurement} -> {linked[0]}", record_id))
            continue
        if len(linked) > 1:
            _note(row, f"Измерение {measurement} связано с несколькими приборами ({', '.join(linked)}); прибор не назначен")
            diagnostics.append(("ambiguous_device", f"{detail}: {measurement} -> {', '.join(linked)}", record_id))
            continue
        hedged = isinstance(raw, str) and _HEDGE.match(raw)
        _note(row, "Кандидат без прибора: значение с оговоркой, не характеристика конкретного прибора"
              if hedged else "Значение не привязано к конкретному прибору")
        diagnostics.append(("unanchored_candidate" if hedged else "unanchored_result", detail, record_id))
    return results, diagnostics


# 7. Layers of devices that share one documented stack ------------------------------------

def _signature(layers):
    """Stack without the absorber material: the shared part of the fabrication."""
    if not layers or any(layer.get("layer_order") is None for layer in layers):
        return None
    if [layer.get("layer_function") for layer in layers].count("absorber") != 1:
        return None
    return tuple(
        tuple(layer.get(name) for name in _LAYER_FIELDS if not (layer.get("layer_function") == "absorber"
                                                                  and name == "layer_material"))
        for layer in sorted(layers, key=lambda item: item["layer_order"])
    )


_GROUP_SCOPE = re.compile(
    r"\b(?:all|each|every)\s+(?:of\s+)?(?:the\s+)?(?:[\w\-]+\s+){0,3}?"
    r"(?:devices?|cells?|samples?|PSCs?|films?|solar\s+cells?|modules?)\b", re.I)


def _group_scoped(layer, sources):
    """Every evidence block of the layer states explicitly that it covers a group of devices
    ("all devices", "each cell"). A generic description of one device never qualifies."""
    ids = (layer.get("provenance") or {}).get("source_block_ids") or []
    if not ids:
        return False
    for block_id in ids:
        source = sources.get(block_id)
        if source is None:
            return False
        parent = sources.get(source.get("parent")) if source.get("parent") else None
        text = " ".join(t for item in (source, parent) if item for t in (item.get("text_pdf"), item.get("text")) if t)
        if not _GROUP_SCOPE.search(text):
            return False
    return True


def _shared_layers(records, sources=None):
    """Copy layers to a device without layers only with an explicit statement of the article.

    Required: the extraction linked the very same stack to at least two devices, the target has
    the same architecture, type and substrate (supporting checks only), and each copied layer
    rests solely on blocks that explicitly cover a group of devices ("all devices were ...").
    Only such layers are copied, with that group evidence; a layer without it is not created and
    the reason is kept. The absorber material is the target's own Material."""
    sources = sources or {}
    devices = {row["device_id"]: row for row in records.get("Device", [])}
    layers = records.setdefault("Layer", [])
    by_device = {}
    for layer in layers:
        by_device.setdefault(layer.get("device_id"), []).append(layer)
    materials = {row.get("material_id"): row for row in records.get("Material", [])}
    shared = {}
    for device_id, stack in by_device.items():
        signature = _signature(stack)
        if device_id in devices and signature is not None:
            shared.setdefault(signature, []).append(device_id)
    shared = {signature: ids for signature, ids in shared.items() if len(ids) >= 2}
    if not shared:
        return []

    def profile(device):
        return tuple(device.get(name) for name in ("architecture", "device_type", "substrate_type"))

    diagnostics = []
    ids = {layer.get("layer_id") for layer in layers}
    for device_id, device in devices.items():
        if by_device.get(device_id):
            continue
        matching = [(signature, owners) for signature, owners in shared.items()
                    if {profile(devices[owner]) for owner in owners} == {profile(device)}
                    and all(value is not None for value in profile(device))]
        if len(matching) != 1:
            if matching:
                diagnostics.append(("shared_stack_ambiguous", "several shared stacks fit", device_id))
            continue
        _, owners = matching[0]
        template = sorted(by_device[owners[0]], key=lambda item: item["layer_order"])
        confirmed = [layer for layer in template if _group_scoped(layer, sources)]
        if not confirmed:
            diagnostics.append(("shared_stack_unconfirmed",
                                f"стек {owners[0]} не перенесён: статья явно не относит его к этому прибору", device_id))
            continue
        material = materials.get(device.get("absorber_material_id")) or {}
        absorber = material.get("material_name_raw") or material.get("formula_normalized")
        copied = 0
        for layer in template:
            if not any(layer is item for item in confirmed):
                diagnostics.append(("shared_layer_unconfirmed",
                                    f"слой {layer.get('layer_order')} ({layer.get('layer_function')}) без явного группового основания",
                                    device_id))
                continue
            if layer.get("layer_function") == "absorber" and not absorber:
                diagnostics.append(("shared_stack_no_absorber", "absorber material unknown", device_id))
                continue
            new = deepcopy(layer)
            new["device_id"] = device_id
            new_id = f"{device_id}_L{layer['layer_order']}"
            suffix = 1
            while new_id in ids:
                suffix += 1
                new_id = f"{device_id}_L{layer['layer_order']}_{suffix}"
            ids.add(new_id)
            new["layer_id"] = new_id
            if layer.get("layer_function") == "absorber":
                new["layer_material"] = absorber
            new["note"] = "Перенесено по явному указанию статьи на общую методику для группы приборов"
            context = new.setdefault("provenance", {}).setdefault("context", [])
            context.append("group statement covers this device")
            layers.append(new)
            copied += 1
        if copied:
            diagnostics.append(("shared_stack_applied", f"{copied} layers from {owners[0]} (group statement)", device_id))
    return diagnostics
