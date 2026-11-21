"""Rule runner: never deletes data; not_evaluable is distinct from a violation."""
from collections import defaultdict
from itertools import combinations
import json
from core.contracts import missing
from core.compare import valid_k
from core.issues import make_issue
from core.normalize import normalize_records, normalize_illumination
from core.rules import canonical_metric, context, effective_k, load_rules, metric_spec
from domains.solar.validators import check_champion_mean, check_pce


def _groups(records, keys, domain, rule, issues, partition=()):
    groups = defaultdict(list)
    for record in records:
        absent = [key for key in keys if missing(context(record).get(key))]
        if absent:
            issues.append(make_issue(domain, rule, [record],
                                     "Проверка невозможна: отсутствует контекст " + ", ".join(absent),
                                     status="not_evaluable", details={"reason": "missing_context",
                                                                     "missing_context": absent}))
            continue
        key = json.dumps([record["publication_id"], *[context(record)[k] for k in keys],
                          *[context(record).get(k) for k in partition]], sort_keys=True)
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
    _classify(normalized, issues)
    # Stable order/IDs make repeated pipeline runs safe for upserts.
    unique = {issue["issue_id"]: issue for issue in issues}
    return {"domain": domain, "records": normalized, "issues": sorted(unique.values(), key=lambda i: i["issue_id"])}


REASONS = {
    "missing_context": "нет прибора или измерения для связи значений",
    "missing_value": "отсутствует значение",
    "missing_measurement_kind": "не указан тип значения (champion/mean), а у прибора есть значения с типом",
    "ambiguous_match": "нет однозначного сопоставления значений",
    "incompatible_units": "несовместимые или неизвестные единицы/шкала",
    "conflicting_source_data": "противоречивые условия измерения в исходных данных",
    "incomparable_conditions": "известные условия измерения различаются",
    "nonpositive_input": "нулевые или отрицательные входы формулы",
}
CONDITIONS = ("spectrum", "light_intensity", "intensity_unit", "temperature", "certified", "measurement_type")


def not_evaluable(rule, rows, reason, message="", **details):
    """not_evaluable always names one concrete reason; it is never counted as a pass."""
    text = f"Проверка не выполнена: {REASONS[reason]}." + (f" {message}" if message else "")
    return make_issue("solar", rule, rows, text, status="not_evaluable", details={"reason": reason, **details})


def _value(row):
    return row["normalized"]["value"], row["normalized"]["unit"]


def _known(row, key):
    value = context(row).get(key)
    return None if missing(value) else value


def _solar(records, rules, issues):
    _pce_consistency(records, rules, issues)
    _champion_mean(records, rules, issues)


def _pce_consistency(records, rules, issues):
    rule = "solar.pce_consistency"
    cfg = rules["checks"][rule]
    rows = [r for r in records if r["canonical_metric"] in cfg["inputs"] and _known(r, "result_origin") != "cited"]
    groups, kinds = defaultdict(list), defaultdict(set)
    for row in rows:
        absent = [key for key in cfg["required_context"] if _known(row, key) is None]
        if absent:
            issues.append(not_evaluable(rule, [row], "missing_context", "Не указаны: " + ", ".join(absent) + ".",
                                        missing_context=absent))
            continue
        base = json.dumps([row["publication_id"], *[_known(row, k) for k in cfg["required_context"]],
                           *[_known(row, k) for k in cfg["group_by"] if k != "statistic"]],
                          sort_keys=True, default=str)
        statistic = _known(row, "statistic")
        groups[base, statistic].append(row)
        kinds[base].add(statistic)
    for (base, statistic), group in groups.items():
        by_metric = defaultdict(list)
        for row in group:
            by_metric[row["canonical_metric"]].append(row)
        inconsistent = sorted({key for a, b in combinations(group, 2)
                               for key in _condition_conflicts(a, b, CONDITIONS)})
        if inconsistent:
            issues.append(not_evaluable(rule, group, "conflicting_source_data",
                                        "Различаются: " + ", ".join(inconsistent) + ".",
                                        conflicting_context=inconsistent))
            continue
        pending = {r["record_id"]: r["normalization_status"] for r in group if r["normalization_status"] != "normalized"}
        if pending:
            issues.append(not_evaluable(rule, group, "incompatible_units",
                                        "Не приведены: " + ", ".join(f"{k} ({v})" for k, v in sorted(pending.items())) + ".",
                                        normalization=pending))
            continue
        if any(not 0 <= r["normalized"]["value"] <= 100 for r in group if r["canonical_metric"] in {"PCE", "FF"}):
            issues.append(not_evaluable(rule, group, "incompatible_units", "FF или PCE вне шкалы 0–100 %."))
            continue
        measurement_power = None
        illumination = [dict(record_id=r["record_id"], **normalize_illumination(r)) for r in group]
        if "Pin" not in by_metric:
            measurement_power = next((v["normalized"]["value"] for v in illumination
                                      if v["status"] == "normalized"), None)
        absent = sorted(set(cfg["inputs"]) - by_metric.keys() - ({"Pin"} if measurement_power is not None else set()))
        if absent:
            reason = "missing_measurement_kind" if statistic is None and len(kinds[base]) > 1 else "missing_value"
            issues.append(not_evaluable(rule, group, reason, "Нет: " + ", ".join(absent) + ".", missing_inputs=absent,
                                        **({"illumination": illumination} if "Pin" in absent else {})))
            continue
        values = {metric: sorted(_values(rs)) for metric, rs in by_metric.items()}
        varying = sorted(metric for metric, vs in values.items() if len(vs) > 1)
        if len(varying) > 1:
            issues.append(not_evaluable(rule, group, "ambiguous_match",
                                        "Несколько разных значений у " + ", ".join(varying) + ": комбинацию выбрать нельзя.",
                                        conflicting_inputs=varying))
            continue
        if varying:
            # Одно противоречивое значение (например, два champion PCE): каждое проверяется с
            # однозначными остальными входами; само противоречие сообщает правило contradiction.
            metric = varying[0]
            fixed = [r for r in group if r["canonical_metric"] != metric]
            combos = [fixed + [r for r in by_metric[metric] if _value(r) == value] for value in values[metric]]
        else:
            combos = [group]
        for combo in combos:
            issue = check_pce(combo, measurement_power=measurement_power)
            if issue:
                if varying:
                    issue["details"]["conflicting_input"] = varying[0]
                issues.append(issue)


def _intensity(row):
    """Light intensity in mW/cm² when its unit is known, else the raw pair (compared as is)."""
    value, unit = _known(row, "light_intensity"), _known(row, "intensity_unit")
    if value is None:
        return None
    if unit is None:
        return ("raw", str(value))
    illumination = normalize_illumination(row)
    power = illumination["normalized"]["value"] if illumination["status"] == "normalized" else None
    return ("mW/cm^2", power) if power is not None else ("raw", str(value), str(unit))


def _condition_conflicts(left, right, keys):
    """Conditions known on both sides that differ; light intensity is compared physically."""
    differ = [k for k in keys if k not in {"light_intensity", "intensity_unit"}
              and _known(left, k) is not None and _known(right, k) is not None and _known(left, k) != _known(right, k)]
    if "light_intensity" in keys:
        if _known(left, "intensity_unit") is None or _known(right, "intensity_unit") is None:
            # Preserve domain-rule partial-context behavior. Strict UI comparison
            # separately requires both units; an absent unit is not a known conflict.
            a, b = _known(left, "light_intensity"), _known(right, "light_intensity")
        else:
            a, b = _intensity(left), _intensity(right)
        if a is not None and b is not None and a != b:
            differ.append("light_intensity")
    return differ


def _comparable(left, right, keys):
    differ = _condition_conflicts(left, right, keys)
    unknown = [k for k in keys if (_known(left, k) is None) != (_known(right, k) is None)]
    return not differ, differ, unknown


def _champion_mean(records, rules, issues):
    rule = "solar.champion_mean"
    cfg = rules["checks"][rule]
    rows = [r for r in records if r["canonical_metric"] in cfg["inputs"] and _known(r, "result_origin") != "cited"
            and _known(r, "statistic") in {"champion", "mean"}]
    by_metric = defaultdict(list)
    for row in rows:
        by_metric[row["publication_id"], row["canonical_metric"]].append(row)
    partitions = defaultdict(list)
    for group in by_metric.values():
        champions = [r for r in group if _known(r, "statistic") == "champion"]
        means = [r for r in group if _known(r, "statistic") == "mean"]
        if not champions or not means:
            continue  # правило не применимо: нет пары champion/mean
        for row in champions + means:
            if all(_known(row, key) is None for key in cfg["anchor"]):
                issues.append(not_evaluable(rule, [row], "ambiguous_match", "Нет прибора или партии для пары champion/mean."))
        for champion in champions:
            for mean in means:
                # Пара связана общим прибором, иначе общей партией; batch_id не обязателен.
                link = next(((key, _known(champion, key)) for key in cfg["anchor"]
                             if _known(champion, key) is not None and _known(champion, key) == _known(mean, key)), None)
                if link:
                    partitions[json.dumps([champion["publication_id"], champion["canonical_metric"], *link],
                                          default=str)].append((champion, mean))
    for key, linked in partitions.items():
        anchor = json.loads(key)[2:]
        champions = list({id(c): c for c, _ in linked}.values())
        means = list({id(m): m for _, m in linked}.values())
        group = champions + means
        pending = {r["record_id"]: r["normalization_status"] for r in group if r["normalization_status"] != "normalized"}
        if pending or any(not 0 <= r["normalized"]["value"] <= 100 for r in group):
            issues.append(not_evaluable(rule, group, "incompatible_units", normalization=pending))
            continue
        pairs, unknown, differ = [], set(), set()
        for champion, mean in linked:
            ok, different, unverified = _comparable(champion, mean, cfg["comparable_context"])
            differ.update(different)
            if ok:
                pairs.append((champion, mean))
                unknown.update(unverified)
        if not pairs:
            issues.append(not_evaluable(rule, group, "incomparable_conditions",
                                        "Различаются: " + ", ".join(sorted(differ)) + ".",
                                        conflicting_context=sorted(differ)))
            continue
        champion_values = {_value(c) for c, _ in pairs}
        mean_values = {_value(m) for _, m in pairs}
        distinct = sorted({(_value(c), _value(m)) for c, m in pairs})
        details = {"anchor": anchor, "unverified_context": sorted(unknown)}
        if len(champion_values) > 1 and len(mean_values) > 1:
            verdicts = {c[0] < m[0] for c, m in distinct}
            if verdicts == {True, False}:
                issues.append(not_evaluable(rule, group, "ambiguous_match",
                                            "Несколько champion и несколько mean: пару выбрать нельзя.",
                                            candidates=[[c[0], m[0]] for c, m in distinct], **details))
                continue
        # Один из агрегатов однозначен: каждая пара определена (каждый champion против
        # единственного mean и наоборот); при нескольких с обеих сторон — только единый вердикт.
        for champion_value, mean_value in distinct:
            related = list({r["record_id"]: r for c, m in pairs
                            if _value(c) == champion_value and _value(m) == mean_value
                            for r in (c, m)}.values())
            issue = check_champion_mean(champion_value[0], mean_value[0], related, details=details)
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
    for group in _groups(rows, rules["checks"][rule]["group_by"], "rag", rule, issues, partition=("statistic",)):
        usable = [r for r in group if valid_k(r) and _ready([r]) and 0 <= r["normalized"]["value"] <= 1]
        if len(usable) != len(group):
            issues.append(make_issue("rag", rule, group, "Не все значения Recall имеют известную допустимую шкалу и k.",
                                     status="not_evaluable", details={"reason": "invalid_recall_inputs",
                                                                     "invalid_records": [r["record_id"] for r in group
                                                                                         if r not in usable]}))
        if len({effective_k(r) for r in usable}) < 2:
            issues.append(make_issue("rag", rule, group, "Нужны как минимум два разных k для одного протокола и конфигурации.",
                                     status="not_evaluable", details={"reason": "insufficient_cutoffs"}))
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
            issues.append(make_issue("rag", rule, group, "Нужны однозначные chunk_size и chunk_overlap с известными единицами.",
                                     status="not_evaluable", details={"reason": "missing_or_ambiguous_chunk_sizes"}))
            continue
        size, overlap = sizes[0], overlaps[0]
        unit = size["normalized"]["unit"]
        if unit != overlap["normalized"]["unit"] or (unit == "token" and (missing(context(size).get("tokenizer")) or context(size).get("tokenizer") != context(overlap).get("tokenizer"))):
            issues.append(make_issue("rag", rule, group, "Единицы длины или токенизаторы неизвестны/различаются; токены не переводятся в слова.",
                                     status="not_evaluable", details={"reason": "incompatible_chunk_units_or_tokenizers"}))
        elif not 0 <= overlap["normalized"]["value"] < size["normalized"]["value"]:
            issues.append(make_issue("rag", rule, group, "Требуется 0 ≤ chunk_overlap < chunk_size."))


def _grounding(record):
    sources = [*(record.get("sources") or []), *([record["source"]] if record.get("source") else [])]
    statuses = {source.get("grounding_status") for source in sources}
    if statuses & {"verified", "confirmed"}:
        return "verified"
    # visual_only: место на рисунке найдено, а число не подтверждено (checker_ok относится к подписи).
    return "visual_only" if "visual_only" in statuses else "unconfirmed"


def _classify(records, issues):
    """Separate value errors, normalization errors, matching problems and incomplete sources.

    Added after the issue ID is computed, so IDs stay stable; no record is removed."""
    by_id = {r["record_id"]: r for r in records}
    for issue in issues:
        rule, reason = issue["rule_id"], issue["details"].get("reason")
        if rule.startswith("normalization."):
            category = "normalization"
        elif issue["status"] == "not_evaluable":
            category = "normalization" if reason == "incompatible_units" else "matching"
        else:
            category = "value"
        confirmation = {rid: _grounding(by_id[rid]) for rid in issue["record_ids"] if rid in by_id}
        incomplete = sorted(rid for rid, status in confirmation.items() if status != "verified")
        issue["details"] = {**issue["details"], "category": category,
                            "source_confirmation": "complete" if not incomplete else "incomplete",
                            **({"unconfirmed_sources": {rid: confirmation[rid] for rid in incomplete}} if incomplete else {})}


def _contradictions(records, domain, rules, issues):
    # Missing context is already reported by relevant checks, not a contradiction.
    keys = rules["comparison"]["contradiction_context"]
    complete = [r for r in records if _ready([r]) and all(not missing(context(r).get(k)) for k in keys)]
    groups = [list(group) for group in _groups(complete, keys, domain, "contradiction", [],
                                                   partition=("statistic",) if domain == "rag" else ())]
    # Повтор без части контекста (например, PCE из аннотации без measurement_id) присоединяется
    # к контексту прибора, только если для той же метрики и того же типа значения он единственный.
    anchors = [k for k in rules["comparison"].get("contradiction_anchor", []) if k in keys]
    inferred, unverified = set(), {}
    complete_ids = {id(r) for r in complete}
    if anchors:
        conditions = rules["comparison"].get("contradiction_conditions", [])
        for row in records:
            ctx = context(row)
            if (id(row) in complete_ids or not _ready([row]) or ctx.get("result_origin") == "cited"
                    or any(missing(ctx.get(k)) for k in anchors)):
                continue
            same_metric = lambda r: (r["canonical_metric"] == row["canonical_metric"]
                                     and str(effective_k(r)) == str(effective_k(row)))
            fits = [group for group in groups
                    if group[0]["publication_id"] == row["publication_id"]
                    and all(context(group[0]).get(k) == ctx.get(k) for k in keys if not missing(ctx.get(k)))
                    and any(same_metric(r) for r in group)]
            # Известное различие условий (после приведения единиц) запрещает присоединение;
            # неизвестное условие не считается совпавшим и перечисляется в details.
            conflicts = [sorted({c for r in group for c in _condition_conflicts(row, r, conditions)}) for group in fits]
            compatible = [group for group, differ in zip(fits, conflicts) if not differ]
            if len(compatible) == 1:
                compatible[0].append(row)
                inferred.add(row["record_id"])
                unverified[row["record_id"]] = sorted(
                    k for k in conditions if _known(row, k) is None and any(_known(r, k) is not None for r in compatible[0]))
                continue
            differing = [r for group in fits for r in group if same_metric(r) and _value(r) != _value(row)]
            if not differing:
                continue
            if not compatible:
                issues.append(not_evaluable("contradiction", [row, *differing], "incomparable_conditions",
                                            "Различаются: " + ", ".join(sorted({c for d in conflicts for c in d})) + ".",
                                            conflicting_context=sorted({c for d in conflicts for c in d})))
            else:
                issues.append(not_evaluable("contradiction", [row, *differing], "ambiguous_match",
                                            "Несколько подходящих измерений прибора: контекст не восстанавливается."))
    for group in groups:
        by_metric = defaultdict(list)
        for r in group:
            by_metric[(r["canonical_metric"], str(effective_k(r)))].append(r)
        for candidates in by_metric.values():
            conditions = rules["comparison"].get("contradiction_conditions", [])
            split = domain == "solar" and any(_condition_conflicts(a, b, conditions) for a, b in combinations(candidates, 2))
            batches = [list(pair) for pair in combinations(candidates, 2)] if split else [candidates]
            for rows in batches:
                if len(_values(rows)) <= 1:
                    continue
                conflicts = _condition_conflicts(*rows, conditions) if split else []
                if conflicts:
                    issues.append(not_evaluable("contradiction", rows, "incomparable_conditions",
                                                conflicting_context=conflicts))
                    continue
                partial = sorted(r["record_id"] for r in rows if r["record_id"] in inferred)
                details = {"context_inferred": partial,
                           "unverified_context": sorted({k for rid in partial for k in unverified.get(rid, [])})} if partial else None
                issues.append(make_issue(domain, "contradiction", rows,
                                         "Для одной метрики и одного контекста приведены разные значения; все записи и источники сохранены. Допуск округления не задан."
                                         + (" Контекст части записей восстановлен по единственному совместимому измерению прибора." if partial else ""),
                                         details=details))
