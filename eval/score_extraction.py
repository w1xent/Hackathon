"""Offline scoring of Extractor archives against a domain's annotated CSVs."""

import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import re
import sys
import unicodedata

from core.models import load_schema


def clean(value):
    return unicodedata.normalize("NFKC", str(value if value is not None else "")).strip()


def token(value):
    return re.sub(r"[\W_]+", "", clean(value).casefold())


METRIC_ALIASES = {
    "jsc": ("short circuit current density",),
    "voc": ("open circuit voltage",),
    "ff": ("fill factor",),
    "pce": ("power conversion efficiency",),
    "jmpp": ("MPP current density", "current density at MPP"),
    "vmpp": ("MPP bias voltage", "MPP voltage", "voltage at MPP"),
    "jsceqe": ("EQE-integrated photocurrent density", "EQE-integrated current density"),
    "stabilizedpce": ("stabilized efficiency", "stabilized power conversion efficiency"),
}
ALIASES = {token(alias): name for name, aliases in METRIC_ALIASES.items() for alias in aliases}


def metric(value):
    name = token(value)
    return ALIASES.get(name, name)


def number(value, *, raw=False):
    """Canonical decimal. Raw English thousands and CSV decimal commas are distinct."""
    original = str(value if value is not None else "")
    value = clean(re.sub(r"[×·]\s*10\s*([⁻⁺⁰¹²³⁴⁵⁶⁷⁸⁹]+)", r"e\1", original)).replace("−", "-")
    value = re.sub(r"\s*[×·]\s*10\s*\^\s*([+-]?\d+)", r"e\1", value)
    value = re.sub(r"\s+e(?=[+-]?\d)", "e", value)
    value = re.sub(r"^(?:[~∼≈]|about\s+|approximately\s+)", "", value, flags=re.I)
    value = value.strip().removesuffix("%").strip()
    value = re.sub(r"(?<=\d)[ '’](?=\d{3}(?:\D|$))", "", value)
    if re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", value) and (
        "." in value or value.count(",") > 1 or raw and not value.lstrip("+-").startswith("0,")
    ):
        value = value.replace(",", "")
    elif re.fullmatch(r"[+-]?\d{1,3}(?:\.\d{3})+,\d+", value):
        value = value.replace(".", "").replace(",", ".")
    else:
        value = value.replace(",", ".")
    if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", value):
        return None
    try:
        return Decimal(value)
    except InvalidOperation:
        return None


# Canonical units use volts, A/m², W/m², dimensionless fractions, seconds, and m².
UNITS = {
    "V": ("voltage", "1"), "mV": ("voltage", ".001"), "kV": ("voltage", "1000"),
    "A/m2": ("current_density", "1"), "mA/cm2": ("current_density", "10"),
    "A/cm2": ("current_density", "10000"), "mA/m2": ("current_density", ".001"),
    "W/m2": ("irradiance", "1"), "mW/cm2": ("irradiance", "10"),
    "fraction": ("ratio", "1"), "dimensionless": ("ratio", "1"), "1": ("ratio", "1"),
    "%": ("ratio", ".01"), "percent": ("ratio", ".01"),
    "ms": ("time", ".001"), "s": ("time", "1"), "min": ("time", "60"), "h": ("time", "3600"),
    "cm2": ("area", ".0001"), "mm2": ("area", ".000001"), "m2": ("area", "1"),
    "V/s": ("scan_rate", "1"), "mV/s": ("scan_rate", ".001"),
    "eV": ("energy", "1"), "meV": ("energy", ".001"),
}


def unit_key(unit):
    unit = re.sub(r"[\s^·⋅]", "", clean(unit)).replace("−", "-")
    return re.sub(r"(cm|mm|m|s)-(2|1)$", lambda m: "/" + m[1] + ("2" if m[2] == "2" else ""), unit)


def quantity(value, unit, *, raw=False, default=""):
    amount = number(value, raw=raw)
    unit = unit_key(unit) or default
    if amount is None:
        return None
    dimension, factor = UNITS.get(unit, (f"unit:{unit}" if unit else "unit:unknown", "1"))
    return dimension, amount * Decimal(factor)


def result_quantity(row):
    name = metric(row.get("metric_name"))
    for value_key, unit_field in (("metric_value", "metric_unit"), ("normalized_value", "normalized_unit"),
                                  ("raw_value", "raw_unit")):
        unit = row.get(unit_field)
        if not clean(unit) and value_key == "metric_value":
            unit = row.get("raw_unit")
        if not clean(unit) and clean(row.get("raw_value")).endswith("%"):
            unit = "%"
        value = quantity(row.get(value_key), unit, raw=value_key == "raw_value",
                         default="fraction" if name == "ff" else "")
        if value is not None and value[0] != "unit:unknown":
            return value
        if value is not None and value_key == "raw_value":
            return value
    return None


def variant(value):
    """Use explicit concentration/solute or a control label, never a Result value."""
    value = clean(value)
    matches = {(str(number(amount).normalize()), solute.casefold())
               for amount, solute in re.findall(
                   r"(?<![\d.])([0-9]+(?:[.,][0-9]+)?)\s*(?:M|mol\s*/\s*L)\s+([A-Z][A-Za-z0-9]+)",
                   value)
               if number(amount) is not None}
    if len(matches) == 1:
        return ("concentration", *matches.pop())
    if not matches and re.search(r"\b(?:pristine|undoped)\b", value, re.I):
        return ("control",)
    return None


def label_key(value):
    explicit = variant(value)
    if explicit:
        return explicit
    label = clean(value)
    sample = re.match(r"^([A-Z]{1,2}\d{1,3})(?=\s*(?:$|[(:–—]))", label)
    if sample:
        return "sample_code", sample[1]
    return ("label", token(label)) if token(label) else None


def references(value):
    return value if isinstance(value, list) else [part.strip() for part in clean(value).split(";") if part.strip()]


def scan(value):
    value = token(value)
    return {"fbsc": "reverse", "scfb": "forward"}.get(value, value)


def locator(value):
    return re.sub(r"(fig|tab)(?=s?\d)", lambda m: {"fig": "figure", "tab": "table"}[m[1]], token(value))


PROTOCOL_FIELDS = ("measurement_type", "scan_direction", "spectrum", "light_intensity", "scan_rate",
                   "mask_used", "certified", "certification_lab", "temperature", "stability_protocol",
                   "stress_conditions")


def protocol(row):
    fields = {field: token(row.get(field)) or None for field in PROTOCOL_FIELDS}
    fields["scan_direction"] = scan(row.get("scan_direction")) or None
    fields["spectrum"] = (fields["spectrum"] or "").removeprefix("simulated") or None
    fields["light_intensity"] = quantity(row.get("light_intensity"), row.get("intensity_unit"))
    rate = re.fullmatch(r"([\d.,]+)\s*(.+)", clean(row.get("scan_rate")))
    if rate:
        fields["scan_rate"] = quantity(*rate.groups())
    for field in ("mask_used", "certified"):
        fields[field] = {"1": "true", "0": "false", "yes": "true", "no": "false"}.get(fields[field], fields[field])
    return fields


def protocol_group(row):
    fields = protocol(row)
    return fields["measurement_type"], fields["scan_direction"]


class SolarIndex:
    """Resolve local references within one archive; identities are publication scoped."""

    def __init__(self, records):
        self.records = records
        self.devices = self.index("Device", "device_id")
        self.materials = self.index("Material", "material_id")
        self.measurements = self.index("Measurement", "measurement_id")
        self.device_keys = {key: label_key(row.get("device_label")) for key, row in self.devices.items()}
        hints = defaultdict(set)
        for key, row in self.devices.items():
            if self.device_keys[key]:
                hints[key[0], row.get("absorber_material_id")].add(self.device_keys[key])
        self.material_keys = {}
        for key, row in self.materials.items():
            explicit = variant(row.get("material_name_raw")) or variant(row.get("additives"))
            linked = hints[key]
            signature = explicit or (next(iter(linked)) if len(linked) == 1 else None)
            formula = token(row.get("formula_normalized") or row.get("material_name_raw"))
            self.material_keys[key] = (formula, signature, None if signature else token(row.get("additives")))

    def index(self, entity, field):
        index = {}
        for row in self.records.get(entity, ()):
            key = row["publication_id"], row[field]
            if key in index:
                raise ValueError(f"Duplicate {entity} identifier {key!r}")
            index[key] = row
        return index

    def resolve(self, row, field):
        key = row["publication_id"], row.get(field)
        if field == "device_id":
            return self.device_keys.get(key)
        if field == "material_id":
            return self.material_keys.get(key)
        return self.measurements.get(key)


class SolarEvidence:
    def __init__(self, documents=()):
        self.cells = {}
        for document in documents:
            for block in document["blocks"]:
                cells = block.get("cells", ())
                labels = {cell["row"]: cell.get("text_pdf") or cell.get("text", "")
                          for cell in cells if cell["col"] == 0}
                headers = {cell["col"]: cell.get("text") or cell.get("text_pdf", "")
                           for cell in cells if cell["row"] == 0}
                for cell in cells:
                    if cell["row"] and cell["col"]:
                        self.cells[document["publication_id"], cell["cell_id"]] = (
                            block.get("label"), labels.get(cell["row"], ""),
                            headers.get(cell["col"], ""), block["page"], headers.get(0, ""),
                        )

    def table_row(self, row):
        provenance = row.get("provenance") or {}
        cells = {self.cells[row["publication_id"], key] for key in provenance.get("source_block_ids", ())
                 if (row["publication_id"], key) in self.cells}
        return next(iter(cells)) if len(cells) == 1 else None


def result_scope(row, index, evidence):
    device = index.resolve(row, "device_id")
    measurement = index.resolve(row, "measurement_id") or {}
    table = evidence.table_row(row)
    # A physical cell's row label takes precedence over the model's foreign key.
    label = table[1] if table else None
    if table and token(table[4]) in {"sample", "samples", "device", "devices", "composition", "variant"}:
        device = label_key(label) or device
    device = variant(label) or device
    return device, scan(label) if scan(label) in {"reverse", "forward"} else scan(measurement.get("scan_direction")), table


def identity_rank(row, gold, actual, expected, evidence):
    """Rank structural evidence only. Numeric agreement cannot create/disambiguate a pair."""
    if metric(row.get("metric_name")) != metric(gold.get("metric_name")) or not metric(row.get("metric_name")):
        return 0
    origin = token(row.get("result_origin"))
    if not origin or origin != token(gold.get("result_origin")):
        return 0
    aggregation, gold_aggregation = (token(item.get("aggregation")) for item in (row, gold))
    if aggregation and gold_aggregation and aggregation != gold_aggregation:
        return 0
    time = [quantity(item.get("time_point"), item.get("time_unit")) for item in (row, gold)]
    if all(time) and time[0] != time[1]:
        return 0
    pub1, pub2 = (token(item.get("cited_publication_id")) for item in (row, gold))
    if pub1 and pub2 and pub1 != pub2:
        return 0
    device, direction, cell = result_scope(row, actual, evidence)
    gold_device, gold_direction, _ = result_scope(gold, expected, SolarEvidence())
    source_table = locator((cell[0] if cell else None) or row.get("source_table"))
    source_figure = locator(row.get("source_figure"))
    tables = source_table, locator(gold.get("source_table"))
    figures = source_figure, locator(gold.get("source_figure"))
    page = number(row.get("source_page"))
    same_page = page is not None and page == number(gold.get("source_page"))
    if any(a and b and a != b for a, b in (tables, figures)):
        return 0
    same_locator = any(a and a == b for a, b in (tables, figures))
    if (cell and device == gold_device and device and tables[0] and tables[0] == tables[1]
            and number(cell[3]) == number(gold.get("source_page"))
            and metric(cell[2].split("(")[0]) == metric(gold["metric_name"])):
        if not direction or not gold_direction or direction == gold_direction:
            return 4
    if device and gold_device and device != gold_device:
        return 0
    actual_protocol = actual.resolve(row, "measurement_id")
    gold_protocol = expected.resolve(gold, "measurement_id")
    if direction and gold_direction and direction != gold_direction:
        return 0
    if actual_protocol and gold_protocol and any(
        a is not None and b is not None and a != b
        for a, b in zip(protocol(actual_protocol).values(), protocol(gold_protocol).values())
    ):
        return 0
    if device and device == gold_device:
        if same_locator:
            return 3
        if aggregation == gold_aggregation and (same_page or actual_protocol and gold_protocol):
            return 2
    if origin == "cited" and aggregation == gold_aggregation and (pub1 and pub1 == pub2 or same_page):
        return 2
    if same_locator or same_page or device and device == gold_device or (
        not device and origin == "primary" and aggregation and aggregation == gold_aggregation
    ):
        return 1  # review candidate only
    return 0


def one_to_one(edges):
    """Pair mutual unique best edges. Unresolved ties remain independent of input order."""
    edges = dict(edges)
    pairs = {}
    while edges:
        left, right = defaultdict(list), defaultdict(list)
        for (prediction, gold), rank in edges.items():
            if rank > 1:
                left[prediction].append((rank, gold))
                right[gold].append((rank, prediction))

        def unique(candidates, pair):
            top = max(rank for rank, _ in candidates)
            return [key for rank, key in candidates if rank == top] == [pair]

        accepted = {prediction: gold for prediction, gold in edges
                    if prediction in left and gold in right and edges[prediction, gold] > 1
                    and unique(left[prediction], gold) and unique(right[gold], prediction)}
        if not accepted:
            break
        pairs.update(accepted)
        used = set(accepted.values())
        edges = {(p, g): rank for (p, g), rank in edges.items() if p not in accepted and g not in used}
    return pairs


def compare_relation(row, gold, field, actual, expected):
    a, b = actual.resolve(row, field), expected.resolve(gold, field)
    if not row.get(field) or not gold.get(field):
        return not row.get(field) and not gold.get(field)
    if not a or not b:
        return False
    if field != "measurement_id":
        return a == b
    if protocol_group(a) != protocol_group(b):
        return False
    actual_device = actual.resolve(row, "device_id")
    if gold.get("device_id") and (not actual_device or row.get("device_id") not in references(a.get("device_id"))):
        return False
    return all(x is None or y is None or x == y for x, y in zip(protocol(a).values(), protocol(b).values()))


RELATIONS = ("device_id", "material_id", "measurement_id")
RESULT_FIELDS = ("metric_name", "result_origin", "aggregation", "cited_publication_id",
                 "n_devices", "time_point", "spread_value", "extraction_status",
                 "source_page", "source_section", "source_table", "source_figure")
RANK_REASON = {4: "physical table cell and experimental variant",
               3: "experimental variant and common table/figure",
               2: "experimental variant and scan/source or cited record and citation/page",
               1: "weak metadata overlap; insufficient for alignment"}


def fields_for(row):
    result = {field: token(row.get(field)) for field in RESULT_FIELDS}
    result["metric_name"] = metric(row.get("metric_name"))
    for field in ("source_table", "source_figure"):
        result[field] = locator(row.get(field))
    for field in ("n_devices", "source_page"):
        result[field] = number(row.get(field))
    result["time_point"] = quantity(row.get("time_point"), row.get("time_unit"))
    result["spread_value"] = quantity(row.get("spread_value"), row.get("metric_unit") or row.get("raw_unit"),
                                      default="fraction" if result["metric_name"] == "ff" else "")
    return result


def paired_diagnostic(row, gold, rank, actual, expected, ground):
    got, want = fields_for(row), fields_for(gold)
    fields = {field: got[field] == want[field] for field in RESULT_FIELDS
              if (got[field] is not None and got[field] != "") or (want[field] is not None and want[field] != "")}
    relations = {field: compare_relation(row, gold, field, actual, expected)
                 for field in RELATIONS if row.get(field) or gold.get(field)}
    a, b = result_quantity(row), result_quantity(gold)
    numeric = (None if a is None and b is None else
               a == b and a is not None and a[0] != "unit:unknown")
    secondary = {}
    for prefix in ("raw", "normalized"):
        if not clean(row.get(f"{prefix}_value")):
            continue
        raw_unit = row.get(f"{prefix}_unit")
        if not clean(raw_unit) and clean(row[f"{prefix}_value"]).endswith("%"):
            raw_unit = "%"
        parsed = {
            quantity(row[f"{prefix}_value"], raw_unit, raw=raw,
                     default="fraction" if got["metric_name"] == "ff" else "")
            for raw in (False, True) if not raw or prefix == "raw"
        }
        expected_number = number(gold.get(f"{prefix}_value"), raw=prefix == "raw")
        # For English raw thousands with supporting numeric fields, prefer that
        # parse over a CSV decimal interpretation. Do not compare opaque raw prose.
        if parsed - {None} and b is not None:
            secondary[f"{prefix}_representation"] = a in parsed and a == b
        elif expected_number is not None:
            secondary[f"{prefix}_representation"] = False
    fields.update(secondary)
    differences = {field: {"prediction": row.get(field), "gold": gold.get(field)}
                   for field, ok in {**fields, **relations}.items() if not ok}
    for field in secondary:
        if field in differences:
            key = field.split("_")[0]
            differences[field] = {name: {part: item.get(f"{key}_{part}") for part in ("value", "unit")}
                                  for name, item in (("prediction", row), ("gold", gold))}
    if numeric is False:
        differences["quantity"] = {"prediction": a, "gold": b}
    a_measure, b_measure = (index.resolve(item, "measurement_id")
                            for index, item in ((actual, row), (expected, gold)))
    conditions_missing = []
    if a_measure and b_measure:
        conditions_missing = [field for field, value in protocol(a_measure).items()
                              if value is None and protocol(b_measure)[field] is not None]
    strict = (all(fields.values()) and all(relations.values()) and numeric is not False
              and ground == "verified" and not conditions_missing)
    return {"prediction": row, "gold": gold, "reason": RANK_REASON[rank], "rank": rank,
            "status": ("link_error" if not all(relations.values()) else
                       "strict_match" if strict else "partial_match"),
            "fields": fields, "relations": relations, "numeric": numeric,
            "grounding": ground, "differences": differences, "strict": strict,
            "measurement_conditions_missing": conditions_missing}


def repetition(row, other, actual, evidence):
    """Require shared scope and positive evidence for a repeated occurrence."""
    lhs, lhs_scan, _ = result_scope(row, actual, evidence)
    rhs, rhs_scan, _ = result_scope(other, actual, evidence)
    row_prov = row.get("provenance") or {}
    other_prov = other.get("provenance") or {}
    if not lhs and not row.get("device_id"):
        lhs = variant(" ".join(row_prov.get("context") or []))
    if not rhs and not other.get("device_id"):
        rhs = variant(" ".join(other_prov.get("context") or []))
    if lhs != rhs or (lhs_scan and rhs_scan and lhs_scan != rhs_scan):
        return None
    for field in ("result_origin", "aggregation", "cited_publication_id"):
        if token(row.get(field)) != token(other.get(field)):
            return None
    t1, t2 = (quantity(item.get("time_point"), item.get("time_unit")) for item in (row, other))
    if t1 != t2 or metric(row.get("metric_name")) != metric(other.get("metric_name")):
        return None
    a, b = result_quantity(row), result_quantity(other)
    reference = row.get("duplicate_of") == other["result_id"] or other.get("duplicate_of") == row["result_id"]
    locator_pairs = [(locator(row.get(field)), locator(other.get(field))) for field in ("source_table", "source_figure")]
    if any(x and y and x != y for x, y in locator_pairs):
        return None
    same_locator = any(x and x == y for x, y in locator_pairs)
    same_evidence = bool(set(row_prov.get("source_block_ids") or []) & set(other_prov.get("source_block_ids") or []))
    protocols = [actual.resolve(item, "measurement_id") for item in (row, other)]
    if all(protocols) and any(x is not None and y is not None and x != y
                              for x, y in zip(*(protocol(value).values() for value in protocols))):
        return None
    if lhs and (reference or same_locator or same_evidence) and a is not None and a == b and a[0] != "unit:unknown":
        return "confirmed"
    if lhs and (reference or same_locator or a is not None and a == b):
        return "probable"
    return None


def measure_groups(actual, expected):
    details = []
    for (publication, gold_id), gold in sorted(expected.measurements.items()):
        candidates = {}
        for (doc, pred_id), row in actual.measurements.items():
            if doc != publication or protocol_group(gold) != protocol_group(row):
                continue
            pred_fields, gold_fields = protocol(row), protocol(gold)
            errors = [field for field in PROTOCOL_FIELDS if pred_fields[field] is not None
                      and gold_fields[field] is not None and pred_fields[field] != gold_fields[field]]
            missing = [field for field in PROTOCOL_FIELDS if pred_fields[field] is None and gold_fields[field] is not None]
            keys = {actual.device_keys.get((publication, device)) for device in references(row.get("device_id"))}
            candidates[pred_id] = {"measurement": row, "conditions_missing": missing,
                                   "conditions_conflicting": errors, "device_keys": sorted(keys - {None})}
        expected_devices = {expected.device_keys.get((publication, device))
                            for device in references(gold.get("device_id"))} - {None}
        covered = {key for item in candidates.values() if not item["conditions_conflicting"]
                   for key in item["device_keys"]}
        for key, item in candidates.items():
            peers = [peer for other, peer in candidates.items() if other != key and not peer["conditions_conflicting"]]
            own_devices = set(item["device_keys"])
            if item["conditions_conflicting"]:
                category = "conflicting_conditions"
            elif any(own_devices < set(peer["device_keys"]) for peer in peers):
                category = "repeated_subset_of_conditions"
            elif any(own_devices == set(peer["device_keys"]) for peer in peers):
                category = "same_conditions_and_devices"
            elif peers and all(set(peer["device_keys"]) < own_devices for peer in peers):
                category = "broadest_device_coverage"
            elif peers:
                category = "partial_group_preserve_device_specific_evidence"
            else:
                category = "unique_protocol"
            item["group_role"] = category
        details.append({"publication_id": publication, "gold_id": gold_id, "gold": gold,
                        "candidates": candidates, "missing_devices": sorted(expected_devices - covered),
                        "extra_devices": sorted(covered - expected_devices)})
    return details


def count_accuracy(values):
    values = list(values)
    return {"correct": sum(values), "compared": len(values),
            "accuracy": sum(values) / len(values) if values else None}


def precision_recall_f1(true_positives, predicted, gold, *, determinate):
    if not determinate:
        return dict.fromkeys(("precision", "recall", "f1"))
    return {"precision": true_positives / predicted if predicted else None,
            "recall": true_positives / gold if gold else None,
            "f1": 2 * true_positives / (predicted + gold) if predicted + gold else None}


def entity_inventory(actual, expected):
    details = {}
    for entity, left, right in (
        ("Device", actual.device_keys, expected.device_keys),
        ("Material", actual.material_keys, expected.material_keys),
        ("Layer", {(row["publication_id"], row["layer_id"]):
                   (actual.resolve(row, "device_id"), number(row.get("layer_order")))
                   if actual.resolve(row, "device_id") and number(row.get("layer_order")) is not None else None
                   for row in actual.records.get("Layer", ())},
         {(row["publication_id"], row["layer_id"]):
          (expected.resolve(row, "device_id"), number(row.get("layer_order")))
          if expected.resolve(row, "device_id") and number(row.get("layer_order")) is not None else None
          for row in expected.records.get("Layer", ())}),
    ):
        edges = {(p, g): 2 for p, a in left.items() for g, b in right.items()
                 if p[0] == g[0] and a and a == b}
        pairs = one_to_one(edges)
        details[entity] = {"predicted": len(left), "gold": len(right), "aligned": len(pairs),
                           "pairs": [{"publication_id": p[0], "prediction_id": p[1], "gold_id": g[1]}
                                     for p, g in sorted(pairs.items())],
                           "unmatched_gold": [{"publication_id": g[0], "gold_id": g[1], "identity": b}
                                              for g, b in sorted(right.items()) if g not in pairs.values()]}
    return details


def score_solar(predictions, gold, grounding=(), documents=(), *, closed_gold=False):
    actual, expected = SolarIndex(predictions), SolarIndex(gold)
    evidence = SolarEvidence(documents)
    pred, ref = actual.index("Result", "result_id"), expected.index("Result", "result_id")
    by_result_id = defaultdict(list)
    for key in pred:
        by_result_id[key[1]].append(key)
    ground = {}
    for item in grounding:
        if item["entity"] != "Result":
            continue
        keys = by_result_id[item["record_id"]]
        if item.get("publication_id"):
            keys = [key for key in keys if key[0] == item["publication_id"]]
        if len(keys) == 1:
            ground[keys[0]] = item.get("_ground", {}).get("status")
    edges = {(p, g): rank for p, row in pred.items() for g, target in ref.items()
             if p[0] == g[0] and (rank := identity_rank(row, target, actual, expected, evidence))}
    # Fully equivalent rows sharing the same evidence can be grouped before
    # alignment. Stable IDs merely pick an archive representative.
    duplicates = {}
    representatives = defaultdict(list)
    for p, row in sorted(pred.items()):
        provenance = row.get("provenance") or {}
        source_ids = tuple(sorted(set(provenance.get("source_block_ids") or ())))
        normalized = result_quantity(row)
        if not source_ids or normalized is None or normalized[0] == "unit:unknown":
            continue
        signature = (p[0], source_ids, tuple(fields_for(row).values()), normalized,
                     tuple(row.get(field) for field in RELATIONS), row.get("duplicate_of"))
        representatives[signature].append(p)
    for group in representatives.values():
        for p in group[1:]:
            duplicates[p] = (group[0], "confirmed")
    pairs = one_to_one({(p, g): r for (p, g), r in edges.items() if p not in duplicates})
    paired = [paired_diagnostic(pred[p], ref[g], edges[p, g], actual, expected, ground.get(p, "not_checked"))
              for p, g in sorted(pairs.items())]
    ambiguous, unmatched = [], []
    used = set(pairs.values())
    for p, row in sorted(pred.items()):
        if p in pairs:
            continue
        candidates = [{"gold_id": g[1], "rank": rank, "already_paired": g in used, "reason": RANK_REASON[rank]}
                      for (key, g), rank in sorted(edges.items()) if key == p]
        item = {"prediction": row, "grounding": ground.get(p, "not_checked"), "candidates": candidates}
        repeated = [q for q in pairs if p[0] == q[0] and (
            any(candidate["gold_id"] == pairs[q][1] for candidate in candidates)
            or row.get("duplicate_of") == q[1]
        ) and repetition(row, pred[q], actual, evidence) == "confirmed"]
        target = p[0], row.get("duplicate_of")
        if target in pred and target != p and repetition(row, pred[target], actual, evidence) == "confirmed":
            repeated.append(target)
        repeated = set(repeated)
        possible = [q for q in pairs if p[0] == q[0] and repetition(row, pred[q], actual, evidence)]
        if p in duplicates or len(repeated) == 1:
            canonical = duplicates[p][0] if p in duplicates else next(iter(repeated))
            item.update(status="probable_duplicate", duplicate_confidence="confirmed",
                        duplicate_of=canonical[1], reason="same result scope and common evidence/locator or explicit link")
        elif len(possible) == 1 and not any(c["rank"] > 1 and not c["already_paired"] for c in candidates):
            item.update(status="probable_duplicate", duplicate_confidence="probable", duplicate_of=possible[0][1],
                        reason="compatible scope, but evidence or reported quantity differs")
        elif candidates:
            item.update(status="ambiguous", reason="no unique sufficiently supported one-to-one assignment")
            ambiguous.append(item)
            continue
        else:
            status = "extra" if item["grounding"] == "verified" else "ambiguous"
            item.update(status=status, reason="outside the annotated benchmark" if status == "extra"
                        else "no benchmark match and source not verified")
            if status == "ambiguous":
                ambiguous.append(item)
                continue
        unmatched.append(item)
    unmatched_gold = [{"gold": row, "annotated_extractable": token(row.get("extraction_status"))
                       not in {"presentnotextractable", "absent"},
                       "candidate_prediction_ids": sorted(p[1] for p, g in edges if g == key)}
                      for key, row in sorted(ref.items()) if key not in used]
    provenance = Counter(ground.get(p, "not_checked") for p in pred)
    statuses = Counter(item["status"] for item in paired + unmatched + ambiguous)
    extractable = [item for item in unmatched_gold if item["annotated_extractable"]]
    aligned_extractable = sum(token(ref[g].get("extraction_status")) not in {"presentnotextractable", "absent"}
                              for g in pairs.values())
    coverage = aligned_extractable + len(extractable)
    unambiguous_recall = (aligned_extractable / coverage
                          if coverage and not any(item["candidate_prediction_ids"] for item in extractable) else None)
    determinate = closed_gold and not ambiguous and not any(
        item.get("duplicate_confidence") == "probable" for item in unmatched
    )
    strict_matches = sum(item["strict"] for item in paired)
    strict_extractable = sum(item["strict"] and token(item["gold"].get("extraction_status"))
                             not in {"presentnotextractable", "absent"} for item in paired)
    metrics = {"result_detection": {"predicted": len(pred), "gold": len(ref), "aligned": len(pairs),
                                    "unmatched_extractable_gold": len(extractable),
                                    "unmatched_non_extractable_gold": sum(not item["annotated_extractable"] for item in unmatched_gold),
                                    "aligned_extractable_gold": aligned_extractable,
                                    "extractable_gold": coverage, "annotated_identity_recall": unambiguous_recall,
                                    **precision_recall_f1(aligned_extractable, len(pred), coverage,
                                                          determinate=determinate),
                                    "closed_gold": closed_gold,
                                    "corpus_scores_available": determinate},
               "field_accuracy": {field: count_accuracy(item["fields"][field] for item in paired if field in item["fields"])
                                  for field in RESULT_FIELDS + ("raw_representation", "normalized_representation")},
               "relation_accuracy": {field: count_accuracy(item["relations"][field] for item in paired if field in item["relations"])
                                     for field in RELATIONS},
               "numeric_accuracy": count_accuracy(item["numeric"] for item in paired if item["numeric"] is not None),
               "provenance": dict(provenance), "strict_matches": strict_matches,
               "end_to_end_strict": precision_recall_f1(
                   strict_extractable, len(pred), coverage,
                   determinate=determinate and provenance["not_checked"] == 0,
               ),
               "statuses": dict(statuses),
               "confirmed_duplicates": sum(item.get("duplicate_confidence") == "confirmed" for item in unmatched),
               "probable_duplicates": sum(item.get("duplicate_confidence") == "probable" for item in unmatched),
               "entities": entity_inventory(actual, expected)}
    return {"metrics": metrics, "matched_records": paired, "unmatched_gold": unmatched_gold,
            "unmatched_predictions": unmatched, "ambiguous_matches": ambiguous,
            "measurement_groups": measure_groups(actual, expected)}


RAG_LINKS = {
    "config_id": ("Configuration", ("rag_variant", "retrieval_method", "retriever_model", "embedding_model",
                                     "embedding_version", "chunking_method", "chunk_size", "chunk_overlap",
                                     "chunk_unit", "index_type", "vector_store", "top_k", "reranker_model",
                                     "generator_model", "generator_version", "prompt_strategy", "context_strategy")),
    "dataset_id": ("Dataset", ("dataset_name", "dataset_version", "language", "data_split", "scientific_domain")),
    "task_id": ("Task", ("task_type",)),
    "experiment_id": ("Experiment", ("evaluation_protocol", "baseline_name", "hardware", "sample_size")),
}
RAG_FIELDS = ("metric_name", "metric_group", "metric_variant", "metric_direction", "metric_k", "aggregation",
              "result_origin", "cited_publication_id", "source_page", "source_section", "source_table",
              "source_figure", "extraction_status", "sample_size", "baseline_value")


def rag_metric(value, context=None):
    from core.rules import resolved_metric_base
    value = re.sub(r"@\s*\d+\s*$", "", clean(value))
    return token(resolved_metric_base(value, "rag", context) or value)


def rag_fields(row, context=None):
    values = {field: token(row.get(field)) for field in RAG_FIELDS}
    evidence = row.get("provenance") or {}
    values["metric_name"] = rag_metric(row.get("metric_name"), context)
    cutoff = re.search(r"@\s*(\d+)\s*$", clean(row.get("metric_name")))
    values["metric_k"] = number(row.get("metric_k")) if clean(row.get("metric_k")) else (
        number(cutoff[1]) if cutoff else None
    )
    values["source_page"] = number(row.get("source_page") or evidence.get("source_page"))
    values["sample_size"] = number(row.get("sample_size"))
    values["baseline_value"] = quantity(row.get("baseline_value"), row.get("metric_unit") or row.get("raw_unit"))
    for field in ("source_table", "source_figure"):
        values[field] = locator(row.get(field) or evidence.get(field))
    return values


def rag_link(index, row, field):
    target = index.get((row["publication_id"], row.get(field)))
    fields = RAG_LINKS[field][1]
    return tuple(number(target.get(name)) if name in {"chunk_size", "chunk_overlap", "top_k", "sample_size"}
                 else " ".join(clean(target.get(name)).casefold().split()) or None
                 for name in fields) if target else ()


TOPIC_TABLE_METRICS = {
    "docs": "count", "documentcount": "count", "documentsintopiccluster": "count",
    "percent": "percent", "documentpercentage": "percent", "corpuspercentageintopiccluster": "percent",
}


def rag_topic_cells(documents):
    """Keep physical topic-cluster cells with an unambiguous printed table label."""
    cells = {}
    for document in documents:
        blocks = document["blocks"]
        captions = [block for block in blocks if block.get("kind") == "caption" and block.get("bbox")
                    and re.fullmatch(r"table\s+(?:[ivxlcdm]+|\d+)", clean(block.get("label")), re.I)]
        for block in blocks:
            entries = {(cell["row"], cell["col"]): cell for cell in block.get("cells", ())}
            values = {position: clean(cell.get("text_pdf") or cell.get("text")) for position, cell in entries.items()}
            if [values.get((0, index)) for index in range(2)] != ["#", "Label"]:
                continue
            label = block.get("label")
            if not label and block.get("bbox"):
                x0, y0, x1, _ = block["bbox"]
                nearby = [caption for caption in captions if caption["page"] == block["page"]
                          and not caption.get("caption_of") and 0 <= y0 - caption["bbox"][3] <= 36
                          and x0 <= (caption["bbox"][0] + caption["bbox"][2]) / 2 <= x1]
                label = nearby[0]["label"] if len(nearby) == 1 else None
            if not label:
                continue
            for (row, column), cell in entries.items():
                kind = TOPIC_TABLE_METRICS.get(token(values.get((0, column))))
                index, topic = values.get((row, 0), ""), token(values.get((row, 1)))
                if row and kind and index.isdecimal() and topic:
                    cells[document["publication_id"], cell["cell_id"]] = (
                        block["page"], locator(label), index, topic, kind,
                    )
    return cells


def rag_topic_key(row, fields):
    variant = re.fullmatch(r"cluster\s*(\d+)\s*:\s*(.+)", clean(row.get("metric_variant")), re.I)
    kind = TOPIC_TABLE_METRICS.get(fields["metric_name"])
    if variant and kind and fields["source_page"] and fields["source_table"]:
        return fields["source_page"], fields["source_table"], variant[1], token(variant[2]), kind
    return None


def score_rag(predictions, gold, grounding=(), documents=(), *, closed_gold=False):
    """RAG one-to-one scoring using experimental content, cutoff and source locators."""
    actual, expected = SolarIndex(predictions), SolarIndex(gold)
    pred, ref = actual.index("Result", "result_id"), expected.index("Result", "result_id")
    ground = {(item.get("publication_id"), item["record_id"]): item.get("_ground", {}).get("status")
              for item in grounding if item["entity"] == "Result"}
    id_counts = Counter(row["result_id"] for row in pred.values())
    left = {key: actual.index(entity, key) for key, (entity, _) in RAG_LINKS.items()}
    right = {key: expected.index(entity, key) for key, (entity, _) in RAG_LINKS.items()}
    def metric_context(row, links):
        task = links["task_id"].get((row["publication_id"], row.get("task_id")), {})
        return {**((row.get("provenance") or {}).get("validation") or {}),
                "task_type": task.get("task_type"), "metric_variant": row.get("metric_variant")}
    pred_fields = {key: rag_fields(row, metric_context(row, left)) for key, row in pred.items()}
    gold_fields = {key: rag_fields(row, metric_context(row, right)) for key, row in ref.items()}
    key_fields = ("metric_name", "result_origin", "metric_k")
    buckets, topic_buckets = defaultdict(list), defaultdict(list)
    topic_cells = rag_topic_cells(documents)
    for key, fields in gold_fields.items():
        buckets[(key[0], *(fields[field] for field in key_fields))].append(key)
        topic_key = rag_topic_key(ref[key], fields)
        if topic_key:
            topic_buckets[key[0], fields["result_origin"], fields["metric_k"], topic_key].append(key)
    left_context = {key: {field: rag_link(left[field], row, field) for field in RAG_LINKS}
                    for key, row in pred.items()}
    right_context = {key: {field: rag_link(right[field], row, field) for field in RAG_LINKS}
                     for key, row in ref.items()}
    edges, checks = {}, {}
    candidate_ids = defaultdict(list)
    for p, row in pred.items():
        a = pred_fields[p]
        if not a["metric_name"] or a["result_origin"] not in {"primary", "cited"}:
            continue
        source_ids = (row.get("provenance") or {}).get("source_block_ids", ())
        topic_candidates = {topic_cells[p[0], key] for key in source_ids if (p[0], key) in topic_cells}
        physical = ()
        if len(topic_candidates) == 1:
            topic_key = next(iter(topic_candidates))
            if TOPIC_TABLE_METRICS.get(a["metric_name"]) == topic_key[-1]:
                physical = topic_buckets[p[0], a["result_origin"], a["metric_k"], topic_key]
        for g in dict.fromkeys([*physical, *buckets[(p[0], *(a[field] for field in key_fields))]]):
            target = ref[g]
            b = gold_fields[g]
            if g not in physical and any(a[x] and b[x] and a[x] != b[x] for x in
                                        ("metric_variant", "metric_group", "aggregation", "cited_publication_id",
                                         "source_table", "source_figure")):
                continue
            relations, shared, conflicting = {}, 0, False
            for field in RAG_LINKS:
                x, y = left_context[p][field], right_context[g][field]
                if row.get(field) or target.get(field):
                    relations[field] = bool(x and x == y and any(x))
                if any(i is not None and j is not None and i != j for i, j in zip(x, y)):
                    conflicting = True
                shared += relations.get(field, False)
            if conflicting and g not in physical:
                continue
            same_locator = any(a[x] and a[x] == b[x] for x in ("source_table", "source_figure"))
            same_citation = a["result_origin"] == "cited" and a["cited_publication_id"] and (
                a["cited_publication_id"] == b["cited_publication_id"]
            )
            strong = same_citation or a["result_origin"] == "primary" and shared and (shared >= 2 or same_locator)
            candidate_ids[p].append(g[1])
            if strong or g in physical:
                edges[p, g] = 5 if g in physical else 3 + int(bool(same_locator))
                checks[p, g] = relations
    pairs = one_to_one(edges)
    matched, unmatched, ambiguous = [], [], []
    for p, row in sorted(pred.items()):
        status = ground.get(p, ground.get((None, p[1])) if id_counts[p[1]] == 1 else None) or "not_checked"
        item = {"prediction": row, "grounding": status}
        if p not in pairs:
            candidates = candidate_ids[p]
            item.update(status="ambiguous" if candidates else "unmatched", candidate_gold_ids=sorted(candidates))
            (ambiguous if candidates else unmatched).append(item)
            continue
        g = pairs[p]
        target = ref[g]
        a, b = pred_fields[p], gold_fields[g]
        fields = {field: a[field] == b[field] for field in RAG_FIELDS
                  if a[field] not in ("", None) or b[field] not in ("", None) or field == "metric_k"}
        relation = checks[p, g]
        if row.get("duplicate_of") or target.get("duplicate_of"):
            parent = p[0], row.get("duplicate_of")
            relation["duplicate_of"] = bool(row.get("duplicate_of") and target.get("duplicate_of")
                                            and pairs.get(parent) == (g[0], target["duplicate_of"]))
        x, y = result_quantity(row), result_quantity(target)
        numeric = None if x is None and y is None else x == y and y is not None and y[0] != "unit:unknown"
        strict = status == "verified" and all(fields.values()) and all(relation.values()) and numeric is not False
        item.update(gold=target, status="strict_match" if strict else "partial_match",
                    fields=fields, relations=relation, numeric=numeric, strict=strict,
                    reason=("aligned by printed topic-cluster row and metric column" if edges[p, g] == 5
                            else "aligned by RAG metric, cutoff and experimental context or citation"))
        matched.append(item)
    used = set(pairs.values())
    missing = [{"gold": row, "annotated_extractable": token(row.get("extraction_status")) not in
                {"absent", "presentnotextractable"}} for g, row in ref.items() if g not in used]
    counts = Counter(item["grounding"] for item in matched + unmatched + ambiguous)
    entities = {}
    for field, (entity, _) in RAG_LINKS.items():
        def identities(index):
            keys = Counter()
            for row in index.values():
                signature = rag_link(index, row, field)
                if any(signature):
                    keys[row["publication_id"], signature] += 1
            return keys

        candidate, reference = identities(left[field]), identities(right[field])
        aligned = sum(count == 1 and reference.get(key) == 1 for key, count in candidate.items())
        entities[entity] = {"predicted": len(left[field]), "gold": len(right[field]), "aligned": aligned,
                            "ambiguous_identities": sum(
                                candidate[key] > 1 or reference[key] > 1 for key in candidate.keys() & reference.keys()
                            )}
    metrics = {
        "result_detection": {"predicted": len(pred), "gold": len(ref), "aligned": len(pairs),
                             "unmatched_extractable_gold": sum(item["annotated_extractable"] for item in missing),
                             **precision_recall_f1(0, len(pred), len(ref), determinate=False)},
        "field_accuracy": {field: count_accuracy(item["fields"][field] for item in matched if field in item["fields"])
                           for field in RAG_FIELDS},
        "relation_accuracy": {field: count_accuracy(item["relations"][field] for item in matched
                                                    if field in item["relations"]) for field in RAG_LINKS},
        "numeric_accuracy": count_accuracy(item["numeric"] for item in matched if item["numeric"] is not None),
        "provenance": dict(counts), "strict_matches": sum(item["strict"] for item in matched),
        "entities": entities,
        "statuses": dict(Counter(item["status"] for item in matched + unmatched + ambiguous)),
    }
    return {"metrics": metrics, "matched_records": matched, "unmatched_gold": missing,
            "unmatched_predictions": unmatched, "ambiguous_matches": ambiguous}


def read_json(path):
    return json.loads(path.read_bytes())


def read_gold(directory, schema, publications):
    records = {}
    for name, entity in schema.entities.items():
        with (directory / entity.csv_file).open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            columns = entity.csv_fields()
            missing = set(columns.values()) - set(reader.fieldnames or ())
            if missing:
                raise ValueError(f"{entity.csv_file} is missing columns: {sorted(missing)}")
            records[name] = [{field: row[column] for field, column in columns.items()}
                             for row in reader if row["publication_id"] in publications]
    return records


def context_audit(document, historical, archive_dir, entities):
    """Compare the saved first passes with a conservative offline context preview."""
    from core.extract import Extractor, _Document

    preview = _Document(document)
    extractor = Extractor("solar")
    stages = {}
    for spec, _, prompt in extractor.stages[:2]:
        history = historical[spec.id]
        archive = read_json(archive_dir / Path(history["cache_file"]).name)
        budget = max(0, history["context_bytes"] - len(prompt.encode("utf-8")))
        blocks, ids, omitted = preview.context(spec, budget)
        old = set(history["chosen"])

        def rows(blocks):
            return [{"block_id": block["block_id"], "label": block.get("label"),
                     "row_labels": [{"cell_id": cell["cell_id"], "text": cell.get("text") or cell.get("text_pdf")}
                                    for cell in block.get("cells", ()) if cell["row"] and not cell["col"]],
                     "cell_count": len(block.get("cells", ()))}
                    for block in blocks if block["kind"] == "table"]

        stages[spec.id] = {
            "archived_response": history["cache_file"], "archived_entities": archive,
            "old_block_ids": sorted(old), "old_tables": rows(preview.blocks[key] for key in sorted(old)),
            "new_block_ids": [block["block_id"] for block in blocks], "new_tables": rows(blocks),
            "preview_budget_bytes": budget, "omitted_blocks": omitted,
        }
        for item in stages[spec.id]["new_tables"]:
            original = preview.blocks[item["block_id"]].get("cells", ())
            item["all_cells_included"] = all(cell["cell_id"] in ids for cell in original)
    missing = entities["Device"]["unmatched_gold"]
    for item in missing:
        key = tuple(item["identity"] or ())
        item["source_cells"] = [
            {"cell_id": cell["cell_id"], "table": table["block_id"], "text": cell["text"]}
            for table in stages["devices_layers"]["new_tables"] for cell in table["row_labels"]
            if key and label_key(cell["text"]) == key
        ]
    return stages


def save_report(output, result, audit, command):
    output.mkdir(parents=True, exist_ok=True)
    for name, data in {**result, "device_gap_analysis": audit}.items():
        (output / f"{name}.json").write_text(
            json.dumps(data, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8",
        )
    metrics = result["metrics"]
    detection = metrics["result_detection"]
    lines = [
        "# Офлайн-оценка Solar",
        "",
        f"Архив: {detection['predicted']} Result. Эталон: {detection['gold']}. "
        f"Однозначных пар: {detection['aligned']}. Полных совпадений: {metrics['strict_matches']}.",
        f"Без пары: {detection['unmatched_extractable_gold']} извлекаемых эталонных записей "
        f"и {detection['unmatched_non_extractable_gold']} записей со статусом absent/present_not_extractable.",
        f"Recall обнаружения на извлекаемой части эталона: {detection['annotated_identity_recall']}. "
        "Эта доля учитывает соответствие сущности, включая пары с ошибками полей или связей.",
        "",
        "Взаимоисключающие статусы извлечённых Result:",
        *(f"- {status}: {count}" for status, count in sorted(metrics["statuses"].items())),
        "",
        f"Подтверждённые дубли: {metrics['confirmed_duplicates']}. "
        f"Вероятные дубли без достаточного подтверждения: {metrics['probable_duplicates']}.",
        f"Grounder: {metrics['provenance']}.",
        "",
        "Точность на однозначных парах:",
        f"- Числа с единицами: {metrics['numeric_accuracy']['correct']}/{metrics['numeric_accuracy']['compared']}.",
        *(f"- Ссылка {field}: {count['correct']}/{count['compared']}."
          for field, count in metrics["relation_accuracy"].items()),
        "",
        "Strict требует совпадения содержательных полей, чисел, ссылок и исходных локаторов, "
        "а также статуса verified. Свободные примечания и дословное совпадение фрагментов исключены.",
        (f"Precision, recall и F1 для обнаружения: {detection['precision']}, {detection['recall']}, "
         f"{detection['f1']}." if detection["corpus_scores_available"] else
         "Precision, recall и F1 недоступны для всего набора без исчерпывающей разметки "
         "и разрешения неоднозначных результатов."),
        "Extra означает дополнительную подтверждённую запись за пределами разметки. "
        "Этот статус не доказывает ошибку извлечения.",
        "",
        "Покрытие сущностей:",
        *(f"- {entity}: {entry['predicted']} извлечено, {entry['aligned']}/{entry['gold']} сопоставлено."
          for entity, entry in metrics["entities"].items()),
    ]
    if audit.get("context"):
        lines += ["", "Архив первых проходов и новый контекст:",
                  *(f"- {stage}: таблицы прежде {[row['block_id'] for row in item['old_tables']]}, "
                    f"в офлайн-предпросмотре {[row['block_id'] for row in item['new_tables']]}."
                    for stage, item in audit["context"].items()),
                  "Предпросмотр проверяет доступность строк и исходных ID. Результат нового извлечения не измерялся.",
                  "Отсутствие полной таблицы объясняет пробел в подаче контекста. "
                  "Выбор отдельных вариантов в ответах нельзя объяснить только отбором таблиц, "
                  "поскольку часть вариантов также упоминалась в обычном тексте.",
                  "Варианты без Device в архиве:"]
        for missing in audit["entities"]["Device"]["unmatched_gold"]:
            cells = ", ".join(f"{row['cell_id']} ({row['text']})" for row in missing["source_cells"])
            lines.append(f"- {missing['gold_id']} — {cells or 'явная строка в предпросмотре не найдена'}.")
    if audit.get("legacy"):
        previous = audit["legacy"]
        lines += ["", f"Прежняя эвристика: {previous['statuses']}. Непарных эталонных записей было "
                  f"{previous['unmatched_gold']}. Статусы предсказаний и пропуски эталона относятся к разным наборам.",
                  "Прежний список отсутствующих устройств учитывал также повторы в тексте. "
                  "Новые показатели связей вычислены только для представителей однозначных пар."]
    lines += ["", "Measurement: сопоставление по протоколу и направлению. Сохранять настройки и исходные "
              "ссылки при объединении одинаковых условий, а параметры отдельных приборов хранить отдельно.",
              *(f"- {group['gold_id']}: {', '.join(group['candidates'])}. "
                f"Пропущено вариантов приборов: {len(group['missing_devices'])}."
                for group in result["measurement_groups"])]
    for group in result["measurement_groups"]:
        for key, entry in group["candidates"].items():
            missing = ", ".join(entry["conditions_missing"]) or "нет"
            lines.append(f"  - {key}: {entry['group_role']}. Незаданные эталонные условия: {missing}.")
    lines += ["", "Воспроизведение в PowerShell из корня репозитория", "", "```powershell", command, "```"]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=["solar", "rag"], default="solar")
    parser.add_argument("--gold-dir", type=Path, required=True)
    parser.add_argument("--records", type=Path, required=True, nargs="+")
    parser.add_argument("--grounding", type=Path, help="Separate grounding JSON for a single archive.")
    parser.add_argument("--parsed", type=Path, nargs="+", default=[])
    parser.add_argument("--publication", action="append", help="Include in the score even if no records were extracted.")
    parser.add_argument("--historical-context", type=Path)
    parser.add_argument("--archive-dir", type=Path)
    parser.add_argument("--legacy-comparison", type=Path)
    parser.add_argument("--legacy-unlinked", type=Path)
    parser.add_argument("--closed-gold", action="store_true",
                        help="Declare gold exhaustive to enable corpus precision/recall/F1 when there are no ambiguities.")
    parser.add_argument("--require-complete", action="store_true",
                        help="Require completed extraction reports for each selected publication.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.domain == "rag" and (args.closed_gold or args.historical_context or args.archive_dir
                                 or args.legacy_comparison or args.legacy_unlinked):
        parser.error("Historical Solar audits and closed-gold scores are unavailable for RAG")
    if bool(args.historical_context) != bool(args.archive_dir):
        parser.error("--historical-context and --archive-dir must be supplied together")
    documents = [read_json(path) for path in args.parsed]
    if args.historical_context and len(documents) != 1:
        parser.error("Context audit requires one parsed publication")
    raw_records = defaultdict(list)
    grounding = []
    archive_ids = set()
    run_metadata = {}
    if args.grounding and len(args.records) != 1:
        parser.error("Use embedded grounding when scoring multiple archives")
    for path in args.records:
        archive = read_json(path)
        if args.require_complete and (
            archive.get("incomplete") is not False or archive.get("decision", {}).get("in_scope") is None
            or "records" not in archive or "grounding" not in archive
        ):
            parser.error(f"{path}: need a completed extraction report with scope decision and grounding")
        rows_by_entity = archive.get("records", archive)
        ids = {row["publication_id"] for rows in rows_by_entity.values() for row in rows}
        if archive.get("publication_id"):
            ids.add(archive["publication_id"])
        if archive_ids & ids:
            parser.error(f"Repeated publication archive: {sorted(archive_ids & ids)}")
        archive_ids.update(ids)
        run_metadata.update({pid: {key: archive.get(key) for key in (
            "status", "incomplete", "model", "pdf_type", "requests_used", "passes",
        ) if key in archive} for pid in ids})
        for entity, rows in rows_by_entity.items():
            raw_records[entity].extend(rows)
        grounding.extend(archive.get("grounding", []))
    publications = set(args.publication or []) or archive_ids
    if args.require_complete and publications - archive_ids:
        parser.error(f"No extraction reports for: {sorted(publications - archive_ids)}")
    records = {entity: [row for row in rows if row["publication_id"] in publications]
               for entity, rows in raw_records.items()}
    schema = load_schema(args.domain)
    gold = read_gold(args.gold_dir, schema, publications)
    annotated = {row["publication_id"] for row in gold[schema.publication_entity]}
    if not publications or publications - annotated:
        parser.error(f"No official gold for the requested publications: {sorted(publications - annotated)}")
    if args.grounding:
        grounding = read_json(args.grounding)
    scorer = {"solar": score_solar, "rag": score_rag}[args.domain]
    result = scorer(records, gold, grounding, documents, closed_gold=args.closed_gold)
    parsed_types = {doc["publication_id"]: "scan_or_mixed" if doc.get("ocr_pages") else
                    "tables" if any(b["kind"] == "table" for b in doc["blocks"]) else "text"
                    for doc in documents}

    def profile(ids, output):
        matched = output["matched_records"]
        value_fields = ("raw_value", "metric_value", "normalized_value")
        return {
            "publications": sorted(ids), "metrics": output["metrics"],
            "result_pass_not_started": sorted(pid for pid in ids
                                              if run_metadata.get(pid, {}).get("passes", {}).get("results")
                                              == "not_started"),
            "null_agreement_on_pairs": count_accuracy(
                any(clean(item["prediction"].get(field)) for field in value_fields)
                == any(clean(item["gold"].get(field)) for field in value_fields)
                for item in matched
            ),
        }

    def evaluate(ids):
        actual = {name: [row for row in items if row["publication_id"] in ids] for name, items in records.items()}
        expected = {name: [row for row in items if row["publication_id"] in ids] for name, items in gold.items()}
        return scorer(actual, expected, [item for item in grounding if item.get("publication_id") in ids
                                        or len(publications) == 1],
                      [doc for doc in documents if doc["publication_id"] in ids], closed_gold=args.closed_gold)

    pdf_types = defaultdict(set)
    for pid in sorted(publications):
        kind = parsed_types.get(pid) or run_metadata.get(pid, {}).get("pdf_type") or "unknown"
        pdf_types[kind].add(pid)
    result["profiles"] = {"overall": profile(publications, result), "by_publication": {
        pid: {**profile({pid}, evaluate({pid})), **run_metadata.get(pid, {})} for pid in sorted(publications)
    }, "by_pdf_type": {kind: profile(ids, evaluate(ids)) for kind, ids in sorted(pdf_types.items())}}
    if args.domain == "rag":
        args.output.mkdir(parents=True, exist_ok=True)
        for name, value in result.items():
            (args.output / f"{name}.json").write_text(
                json.dumps(value, ensure_ascii=False, default=str, indent=2) + "\n", encoding="utf-8",
            )
        print(json.dumps(result["metrics"], ensure_ascii=False))
        return
    audit = {"entities": result["metrics"]["entities"], "measurement_groups": result["measurement_groups"]}
    if args.historical_context:
        audit["context"] = context_audit(documents[0], read_json(args.historical_context), args.archive_dir,
                                         audit["entities"])
    if args.legacy_comparison:
        previous = read_json(args.legacy_comparison)
        audit["legacy"] = {"statuses": dict(Counter(item["status"] for item in previous["details"])),
                           "unmatched_gold": len(previous["unmatched_gold_ids"])}
    if args.legacy_unlinked:
        audit["previous_device_links"] = read_json(args.legacy_unlinked)
    command = "python -m eval.score_extraction " + " ".join(
        "'" + value.replace("'", "''") + "'" if not value.startswith("--") else value for value in sys.argv[1:]
    )
    save_report(args.output, result, audit, command)


if __name__ == "__main__":
    main()
