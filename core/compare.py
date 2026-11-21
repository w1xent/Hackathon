"""Explicit comparison decisions; unknown context never counts as a match."""
import math
from decimal import Decimal, InvalidOperation
import pint
from core.contracts import missing
from core.normalize import normalize_record, normalize_illumination, UNITS, unit_name
from core.rules import canonical_metric, context, effective_k, load_rules, metric_spec


def context_reasons(left, right, required, optional=()):
    a, b = context(left), context(right)
    reasons = []
    for field in [*required, *optional]:
        av, bv = a.get(field), b.get(field)
        if field in optional and missing(av) and missing(bv):
            continue
        if missing(av) or missing(bv):
            reasons.append({"field": field, "reason": "missing_context", "left": av, "right": bv})
        elif av != bv:
            reasons.append({"field": field, "reason": "different_context", "left": av, "right": bv})
    return reasons


def compare_records(left: dict, right: dict, domain: str) -> dict:
    """Comparison of result values, not a duplicate detector or significance test."""
    a, b = normalize_record(left, domain), normalize_record(right, domain)
    config = load_rules(domain)["comparison"]
    reasons = context_reasons(a, b, config["required"], config.get("optional_match", []))
    illumination = None
    if domain == "solar":
        reasons = [r for r in reasons if r["field"] not in {"light_intensity", "intensity_unit"}]
        illumination = {side: normalize_illumination(row) for side, row in (("left", a), ("right", b))}
        for side, value in illumination.items():
            if value["status"] != "normalized":
                fields = value["missing_fields"] or ["intensity_unit" if value["reason"] == "unsupported_intensity_unit" else "light_intensity"]
                reasons.extend({"field": field, "reason": value["reason"], "side": side,
                                "raw": value["raw"]} for field in fields)
            elif value["normalized"]["value"] != 100:
                reasons.append({"field": "light_intensity", "reason": "outside_comparison_protocol", "side": side,
                                "raw": value["raw"], "normalized": value["normalized"]})
        av, bv = illumination["left"], illumination["right"]
        if av["status"] == bv["status"] == "normalized" and av["normalized"] != bv["normalized"]:
            reasons.append({"field": "light_intensity", "reason": "different_context",
                            "left": av["normalized"], "right": bv["normalized"]})
    if canonical_metric(a, domain) != canonical_metric(b, domain):
        reasons.append({"field": "metric", "reason": "different_metric"})
    for label, row in [("left", a), ("right", b)]:
        if row["normalization_status"] != "normalized":
            reasons.append({"field": label, "reason": row["normalization_status"], "message": row["normalization_note"]})
        spec = metric_spec(row, domain)
        bounds = spec.get("bounds") if spec else None
        value = row["normalized"]["value"]
        if bounds and value is not None and not bounds[0] <= value <= bounds[1]:
            reasons.append({"field": label, "reason": "outside_scale"})
    if a["normalized"]["unit"] != b["normalized"]["unit"]:
        reasons.append({"field": "unit", "reason": "incompatible_units"})
    if domain == "rag":
        if missing(a.get("publication_id")) or missing(b.get("publication_id")) or a["publication_id"] != b["publication_id"]:
            reasons.append({"field": "publication_id", "reason": "publication_scoped_identifiers",
                            "message": "ID задачи, набора и протокола локальны публикации; межстатейное сравнение требует отдельного разрешения идентичности."})
        ak, bk = effective_k(a), effective_k(b)
        if "@" in str(a["metric"]) or "@" in str(b["metric"]) or ak is not None or bk is not None:
            if ak is None or bk is None:
                reasons.append({"field": "k", "reason": "missing_context"})
            elif ak != bk:
                reasons.append({"field": "k", "reason": "different_context", "left": ak, "right": bk})
            elif not valid_k(a) or not valid_k(b):
                reasons.append({"field": "k", "reason": "invalid_k"})
    else:
        # The case requires AM1.5G at 100 mW/cm². No area tolerance was supplied:
        # exact areas in converted units are a conservative sufficient criterion.
        for label, row in [("left", a), ("right", b)]:
            c = context(row)
            if not missing(c.get("spectrum")) and c["spectrum"] != "AM1.5G":
                reasons.append({"field": "spectrum", "reason": "outside_comparison_protocol", "side": label})
        try:
            ac, bc = context(a), context(b)
            area_a = UNITS.Quantity(Decimal(str(ac["active_area"])), unit_name(ac["area_unit"])).to("cm^2").magnitude
            area_b = UNITS.Quantity(Decimal(str(bc["active_area"])), unit_name(bc["area_unit"])).to("cm^2").magnitude
            if not math.isfinite(area_a) or not math.isfinite(area_b):
                reasons.append({"field": "active_area", "reason": "invalid_area"})
            elif area_a == area_b and area_a > 0:
                reasons = [r for r in reasons if r["field"] not in {"active_area", "area_unit"}]
            elif area_a <= 0 or area_b <= 0:
                reasons.append({"field": "active_area", "reason": "invalid_area"})
        except (KeyError, TypeError, ValueError, InvalidOperation, pint.PintError) as exc:
            # A malformed area never makes a comparison pass.
            if not any(r["field"] in {"active_area", "area_unit"} for r in reasons):
                reasons.append({"field": "active_area", "reason": "invalid_area", "message": str(exc)})
    return {"comparable": not reasons, "reasons": reasons,
            **({"illumination": illumination} if illumination is not None else {}),
            "record_ids": [a.get("record_id"), b.get("record_id")],
            "note": "Разные эксперименты сохраняются раздельно; сопоставимость не означает тождественность."}


def valid_k(record):
    from core.rules import metric_parts
    k = effective_k(record)
    _, suffix = metric_parts(record)
    if isinstance(k, bool) or not isinstance(k, int):
        return False
    if suffix is not None and k != suffix:
        return False
    return k > 0 or (k == 0 and context(record).get("no_retrieval_ablation") is True)
