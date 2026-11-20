"""Rule runner: never deletes data; not_evaluable is distinct from a violation."""
from collections import defaultdict
from itertools import combinations
import json
from core.contracts import missing
from core.compare import valid_k
from core.issues import make_issue
from core.normalize import normalize_record, normalize_records
from core.rules import canonical_metric, context, effective_k, load_rules, metric_spec
from domains.solar.validators import check_champion_mean, check_pce


def _groups(records, keys, domain, rule, issues):
    groups = defaultdict(list)
    for record in records:
        absent = [key for key in keys if missing(context(record).get(key))]
        if absent:
            issues.append(make_issue(domain, rule, [record],
                                     "Проверка невозможна: отсутствует контекст " + ", ".join(absent),
                                     status="not_evaluable", details={"missing_context": absent}))
            continue
        key = json.dumps([record["publication_id"], *[context(record)[k] for k in keys]], sort_keys=True)
        groups[key].append(record)
    return groups.values()


def _ready(rows):
    return all(r["normalization_status"] == "normalized" for r in rows)


def _values(rows):
    return {(r["normalized"]["value"], r["normalized"]["unit"]) for r in rows}


def validate_records(records: list[dict], domain: str) -> dict:
    rules = load_rules(domain)
    normalized = normalize_records(records, domain)
    seen = set()
    for record in normalized:
        for field in ("publication_id", "record_id", "metric"):
            if not isinstance(record.get(field), str) or not record[field].strip():
                raise ValueError(f"Each record requires a nonempty string {field}")
        if record.get("domain", domain) != domain:
            raise ValueError("Record domain does not match requested domain")
        key = (record["publication_id"], record["record_id"])
        if key in seen:
            raise ValueError(f"Duplicate identity: {key}")
        seen.add(key)
        record["canonical_metric"] = canonical_metric(record, domain)
    issues = []
    for row in normalized:
        status = row["normalization_status"]
        if status != "normalized":
            issues.append(make_issue(domain, "normalization." + status, [row], row["normalization_note"],
                                     status="violation" if status == "invalid" else "not_evaluable"))
            continue
        spec = metric_spec(row, domain)
        bounds = spec.get("bounds")
        if bounds and not bounds[0] <= row["normalized"]["value"] <= bounds[1]:
            issues.append(make_issue(domain, f"{domain}.scale", [row],
                                     f"{row['metric']}: значение вне шкалы [{bounds[0]}, {bounds[1]}] {spec['unit']}.",
                                     details={"bounds": bounds, "value": row["normalized"]["value"]}))
    if domain == "solar":
        _solar(normalized, rules, issues)
    else:
        _rag(normalized, rules, issues)
    _contradictions(normalized, domain, rules, issues)
    # Stable order/IDs make repeated pipeline runs safe for upserts.
    unique = {issue["issue_id"]: issue for issue in issues}
    return {"domain": domain, "records": normalized, "issues": sorted(unique.values(), key=lambda i: i["issue_id"])}


def _solar(records, rules, issues):
    rule = "solar.pce_consistency"
    cfg = rules["checks"][rule]
    rows = [r for r in records if r["canonical_metric"] in cfg["inputs"]]
    for group in _groups(rows, cfg["group_by"], "solar", rule, issues):
        by_metric = defaultdict(list)
        for row in group:
            by_metric[row["canonical_metric"]].append(row)
        absent = sorted(set(cfg["inputs"]) - by_metric.keys())
        conflicts = [m for m, rs in by_metric.items() if len(_values(rs)) > 1]
        inconsistent_context = [key for key in ("spectrum", "light_intensity", "intensity_unit", "temperature", "certified", "measurement_type")
                                if len({json.dumps(context(r).get(key), sort_keys=True) for r in group
                                        if not missing(context(r).get(key))}) > 1]
        conflicts.extend("context." + key for key in inconsistent_context)
        measurement_power = None
        if "Pin" in absent:
            for row in group:
                ctx = context(row)
                if missing(ctx.get("light_intensity")) or missing(ctx.get("intensity_unit")):
                    continue
                pin = normalize_record({"metric": "Pin", "raw_value": ctx["light_intensity"],
                                        "raw_unit": ctx["intensity_unit"]}, "solar")
                measurement_power = pin["normalized_value"]
                if measurement_power is not None:
                    absent.remove("Pin")
                break
        if absent or conflicts or not _ready(group):
            issues.append(make_issue("solar", rule, group,
                                     "PCE не проверен: отсутствуют входы, есть противоречивые значения или неприведённые единицы.",
                                     status="not_evaluable", details={"missing_inputs": absent, "conflicting_inputs": conflicts}))
        elif any(not 0 <= r["normalized"]["value"] <= 100 for r in group if r["canonical_metric"] in {"PCE", "FF"}):
            issues.append(make_issue("solar", rule, group, "PCE не проверен: FF/PCE вне допустимой шкалы.", status="not_evaluable"))
        else:
            issue = check_pce(group, measurement_power=measurement_power)
            if issue:
                issues.append(issue)
    rule = "solar.champion_mean"
    rows = [r for r in records if r["canonical_metric"] == "PCE" and context(r).get("statistic") in {"champion", "mean"}]
    for group in _groups(rows, rules["checks"][rule]["group_by"], "solar", rule, issues):
        champions = [r for r in group if context(r)["statistic"] == "champion"]
        means = [r for r in group if context(r)["statistic"] == "mean"]
        if not champions or not means or not _ready(group) or any(not 0 <= r["normalized"]["value"] <= 100 for r in group) or len(_values(champions)) > 1 or len(_values(means)) > 1:
            issues.append(make_issue("solar", rule, group, "Нужны однозначные champion и mean одной партии с известными шкалами.", status="not_evaluable"))
        else:
            issue = check_champion_mean(champions[0], means[0], group)
            if issue:
                issues.append(issue)


def _rag(records, rules, issues):
    for row in records:
        if "@" in row["metric"] or effective_k(row) is not None:
            if not valid_k(row):
                issues.append(make_issue("rag", "rag.k", [row],
                                         "Требуется целое k>0, согласованное с суффиксом @k; k=0 допустим только при no_retrieval_ablation=true."))
    rule = "rag.recall_monotonicity"
    rows = [r for r in records if r["canonical_metric"] == "Recall" and ("@" in r["metric"] or effective_k(r) is not None)]
    for group in _groups(rows, rules["checks"][rule]["group_by"], "rag", rule, issues):
        usable = [r for r in group if valid_k(r) and _ready([r]) and 0 <= r["normalized"]["value"] <= 1]
        if len(usable) != len(group):
            issues.append(make_issue("rag", rule, group, "Не все значения Recall имеют известную допустимую шкалу и k.", status="not_evaluable"))
        if len({effective_k(r) for r in usable}) < 2:
            issues.append(make_issue("rag", rule, group, "Нужны как минимум два разных k для одного протокола и конфигурации.", status="not_evaluable"))
        for a, b in combinations(sorted(usable, key=effective_k), 2):
            if effective_k(a) < effective_k(b) and a["normalized"]["value"] > b["normalized"]["value"]:
                issues.append(make_issue("rag", rule, [a, b],
                                         f"Recall@{effective_k(a)} > Recall@{effective_k(b)} при одинаковых внутренних условиях."))
    rule = "rag.chunk_overlap"
    rows = [r for r in records if r["canonical_metric"] in {"chunk_size", "chunk_overlap"}]
    for group in _groups(rows, rules["checks"][rule]["group_by"], "rag", rule, issues):
        sizes = [r for r in group if r["canonical_metric"] == "chunk_size"]
        overlaps = [r for r in group if r["canonical_metric"] == "chunk_overlap"]
        if not sizes or not overlaps or not _ready(group) or len(_values(sizes)) != 1 or len(_values(overlaps)) != 1:
            issues.append(make_issue("rag", rule, group, "Нужны однозначные chunk_size и chunk_overlap с известными единицами.", status="not_evaluable"))
            continue
        size, overlap = sizes[0], overlaps[0]
        unit = size["normalized"]["unit"]
        if unit != overlap["normalized"]["unit"] or (unit == "token" and (missing(context(size).get("tokenizer")) or context(size).get("tokenizer") != context(overlap).get("tokenizer"))):
            issues.append(make_issue("rag", rule, group, "Единицы длины или токенизаторы неизвестны/различаются; токены не переводятся в слова.", status="not_evaluable"))
        elif not 0 <= overlap["normalized"]["value"] < size["normalized"]["value"]:
            issues.append(make_issue("rag", rule, group, "Требуется 0 ≤ chunk_overlap < chunk_size."))


def _contradictions(records, domain, rules, issues):
    # Missing context is already reported by relevant checks, not a contradiction.
    keys = rules["comparison"]["contradiction_context"]
    complete = [r for r in records if _ready([r]) and all(not missing(context(r).get(k)) for k in keys)]
    for group in _groups(complete, keys, domain, "contradiction", []):
        by_metric = defaultdict(list)
        for r in group:
            by_metric[(r["canonical_metric"], str(effective_k(r)))].append(r)
        for rows in by_metric.values():
            if len(_values(rows)) > 1:
                issues.append(make_issue(domain, "contradiction", rows,
                                         "Для одной метрики и одного контекста приведены разные значения; все записи и источники сохранены. Допуск округления не задан."))
