"""Solar computations on already normalized, context-matched records."""
from decimal import Decimal
from core.issues import make_issue
from core.rules import load_rules


def check_pce(records: list[dict], *, measurement_power: float | None = None) -> dict | None:
    """Use normalized input records and, if needed, the measurement power in mW/cm².

    PCE(%) = Voc(V) * Jsc(mA/cm²) * FF(%) / Pin(mW/cm²).
    Relative residual uses calculated PCE as reference, documented explicitly.
    """
    rows = {r["canonical_metric"]: r for r in records}
    v = {name: Decimal(str(r["normalized"]["value"])) for name, r in rows.items()}
    if measurement_power is not None:
        v["Pin"] = Decimal(str(measurement_power))
    if v["Pin"] <= 0 or v["Voc"] <= 0 or v["Jsc"] <= 0 or v["FF"] <= 0:
        return make_issue("solar", "solar.pce_consistency", records,
                          "Проверка не выполнена: нулевые или отрицательные входы формулы (Voc, Jsc, FF, Pin).",
                          status="not_evaluable", details={"reason": "nonpositive_input"})
    expected = v["Voc"] * v["Jsc"] * v["FF"] / v["Pin"]
    residual = abs(v["PCE"] - expected) / expected
    tolerance = Decimal(str(load_rules("solar")["checks"]["solar.pce_consistency"]["relative_tolerance"]))
    if residual > tolerance:
        details = {"expected_pce": float(expected), "relative_residual": float(residual),
                   "relative_tolerance": float(tolerance), "denominator": "calculated_pce"}
        if measurement_power is not None:
            details["measurement_power_mw_cm2"] = measurement_power
        return make_issue("solar", "solar.pce_consistency", records,
                          f"PCE={v['PCE']}%, расчёт={expected}%; относительное расхождение {float(residual):.2%} превышает 3%.",
                          details=details)
    return None


def check_champion_mean(champion, mean, related_records=None, *, details=None):
    """champion and mean are normalized PCE values (%) or records; equality passes."""
    records = related_records
    if isinstance(champion, dict):
        records = related_records if related_records is not None else [champion, mean]
        champion, mean = champion["normalized"]["value"], mean["normalized"]["value"]
    if champion < mean:
        return make_issue("solar", "solar.champion_mean", records,
                          f"PCE champion {champion:g} % ниже mean {mean:g} % для одного прибора при сопоставимых условиях.",
                          details={"champion": champion, "mean": mean, **(details or {})})
    return None
