"""Solar computations on already normalized, context-matched records."""
from decimal import Decimal
from core.issues import make_issue
from core.rules import load_rules


def check_pce(records: list[dict]) -> dict | None:
    """Exactly one record for each required metric; selection is caller's job.

    PCE(%) = Voc(V) * Jsc(mA/cm²) * FF(%) / Pin(mW/cm²).
    Relative residual uses calculated PCE as reference, documented explicitly.
    """
    rows = {r["canonical_metric"]: r for r in records}
    v = {name: Decimal(str(r["normalized"]["value"])) for name, r in rows.items()}
    if v["Pin"] <= 0 or v["Voc"] <= 0 or v["Jsc"] <= 0 or v["FF"] <= 0:
        return make_issue("solar", "solar.pce_consistency", records,
                          "Расчёт не выполнен: для относительной проверки нужны положительные Voc, Jsc, FF и Pin.", status="not_evaluable")
    expected = v["Voc"] * v["Jsc"] * v["FF"] / v["Pin"]
    residual = abs(v["PCE"] - expected) / expected
    tolerance = Decimal(str(load_rules("solar")["checks"]["solar.pce_consistency"]["relative_tolerance"]))
    if residual > tolerance:
        return make_issue("solar", "solar.pce_consistency", records,
                          f"PCE={v['PCE']}%, расчёт={expected}%; относительное расхождение {float(residual):.2%} превышает 3%.",
                          details={"expected_pce": float(expected), "relative_residual": float(residual), "relative_tolerance": float(tolerance), "denominator": "calculated_pce"})
    return None


def check_champion_mean(champion, mean, related_records=None):
    if champion["normalized"]["value"] < mean["normalized"]["value"]:
        return make_issue("solar", "solar.champion_mean", related_records if related_records is not None else [champion, mean],
                          "PCE champion ниже mean в одной партии при одинаковых условиях.")
    return None
