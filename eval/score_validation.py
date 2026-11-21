"""Evaluate labeled cases, matching rule AND exact publication/record identities.

Synthetic smoke evaluation is not a dev_gold score. JSON input supports real
manually verified cases without guessing mappings from organizer issue names.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from core.validate import validate_records


def solar_fixture():
    ctx = dict(device_id="device-1", measurement_id="measurement-1", scan_direction="reverse",
               statistic="champion", batch_id="batch-1", spectrum="AM1.5G", light_intensity=100, intensity_unit="mW/cm^2",
               certified=False, measurement_type="JV")
    rows = []
    for metric, value, unit in [("Voc", 1, "V"), ("Jsc", 20, "mA/cm^2"), ("FF", 75, "%"),
                                 ("Pin", 100, "mW/cm^2"), ("PCE", 15, "%")]:
        rows.append(dict(publication_id="SYNTH-SOLAR", record_id=metric, metric=metric,
                         raw=dict(value=value, unit=unit), context=deepcopy(ctx)))
    mean = deepcopy(rows[-1])
    mean.update(record_id="mean")
    mean["raw"]["value"] = 14
    mean["context"].update(statistic="mean", device_id="batch-average", measurement_id="mean-measurement")
    # Companion mean inputs avoid labeling an incomplete formula as a clean check.
    for metric, value in [("Voc", 1), ("Jsc", 20), ("FF", 70), ("Pin", 100)]:
        row = deepcopy(next(r for r in rows if r["metric"] == metric))
        row["record_id"] = "mean-" + metric
        row["raw"]["value"] = value
        row["context"] = deepcopy(mean["context"])
        rows.append(row)
    return rows + [mean]


def rag_fixture():
    ctx = dict(task_id="task-1", dataset_id="dataset-1", dataset_version="1", dataset_split="test",
               protocol_id="protocol-1", metric_variant="document_recall", metric_direction="higher",
               configuration_id="configuration-1", experiment_id="experiment-1", query_set_id="queries-1",
               relevance_definition="binary", tokenizer="tokenizer-v1")
    return [dict(publication_id="SYNTH-RAG", record_id=metric, metric=metric,
                 raw=dict(value=value, unit=unit), context=deepcopy(ctx))
            for metric, value, unit in [("Recall@5", 0.5, "fraction"), ("Recall@10", 0.7, "fraction"),
                                        ("chunk_size", 256, "token"), ("chunk_overlap", 32, "token")]]


def synthetic_cases():
    solar, rag = solar_fixture(), rag_fixture()
    bad_solar, bad_rag, bad_chunk = deepcopy(solar), deepcopy(rag), deepcopy(rag)
    next(r for r in bad_solar if r["record_id"] == "Jsc")["raw"]["value"] = 30
    bad_rag[0]["raw"]["value"] = 0.8
    bad_chunk[-1]["raw"]["value"] = 256
    def expected(rule, pub, ids):
        return [{"rule_id": rule, "publication_id": pub, "record_ids": ids}]
    cases = [
        dict(name="clean-solar", domain="solar", records=solar, expected=[]),
        dict(name="changed-Jsc", domain="solar", records=bad_solar,
             expected=expected("solar.pce_consistency", "SYNTH-SOLAR", ["Voc", "Jsc", "FF", "Pin", "PCE"])),
        dict(name="clean-rag", domain="rag", records=rag, expected=[]),
        dict(name="decreasing-recall", domain="rag", records=bad_rag,
             expected=expected("rag.recall_monotonicity", "SYNTH-RAG", ["Recall@5", "Recall@10"])),
        dict(name="overlapping-chunks", domain="rag", records=bad_chunk,
             expected=expected("rag.chunk_overlap", "SYNTH-RAG", ["chunk_size", "chunk_overlap"])),
    ]

    for case in cases:
        case["case_kind"] = "synthetic_injection" if case["expected"] else "synthetic_clean"
    return cases


def _signature(issue):
    return (issue["rule_id"], issue["publication_id"], tuple(sorted(issue["record_ids"])))


def _counts(tp=0, fp=0, fn=0, not_evaluable=0, clean_cases=0, clean_cases_with_false_positives=0):
    return dict(tp=tp, fp=fp, fn=fn, not_evaluable=not_evaluable,
                precision=tp / (tp + fp) if tp + fp else None,
                recall=tp / (tp + fn) if tp + fn else None,
                f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
                clean_cases=clean_cases, clean_cases_with_false_positives=clean_cases_with_false_positives,
                clean_case_false_positive_rate=clean_cases_with_false_positives / clean_cases if clean_cases else None)


def _sum_counts(rows):
    names = ("tp", "fp", "fn", "not_evaluable", "clean_cases", "clean_cases_with_false_positives")
    return _counts(**{name: sum(row[name] for row in rows) for name in names})


def score_cases(cases):
    """Exact identity scoring. A skipped expected violation remains a false negative.

    Optional scored_rules limits the explicitly reviewed scope; it never limits
    validator execution. case_kind separates reviewed PDF evidence and injections.
    """
    details, per_rule, kinds, kind_rules = [], {}, {}, {}
    for case in cases:
        report = validate_records(case["records"], case["domain"])
        scope = case.get("scored_rules")
        issues = [i for i in report["issues"] if scope is None or i["rule_id"] in scope]
        expected = {_signature(i) for i in case["expected"]}
        if scope is not None and any(key[0] not in scope for key in expected):
            raise ValueError("Expected rule is outside scored_rules")
        predicted = {_signature(i): i for i in issues if i["status"] == "violation"}
        skipped = [i for i in issues if i["status"] == "not_evaluable"]
        hit, extra, missed = expected & predicted.keys(), predicted.keys() - expected, expected - predicted.keys()
        false_negatives = []
        for rule, pub, ids in sorted(missed):
            candidates = [i for i in skipped if i["rule_id"] == rule and i["publication_id"] == pub
                          and set(i["record_ids"]) & set(ids)]
            false_negatives.append(dict(rule_id=rule, publication_id=pub, record_ids=list(ids),
                                        reason="not_evaluable" if candidates else "no_matching_violation",
                                        diagnostics=candidates))
        counts = _counts(len(hit), len(extra), len(missed), len(skipped), int(not expected),
                         int(not expected and bool(extra)))
        kind = case.get("case_kind", "unspecified")
        details.append(dict(name=case["name"], domain=case["domain"], case_kind=kind,
                            **counts, review=case.get("review"),
                            false_positives=[predicted[key] for key in sorted(extra)],
                            false_negatives=false_negatives, not_evaluable_details=skipped))
        kinds.setdefault(kind, []).append(counts)
        rules = set(scope or ()) | {key[0] for key in expected | predicted.keys()} | {i["rule_id"] for i in skipped}
        for rule in sorted(rules):
            expected_rule = {key for key in expected if key[0] == rule}
            rule_counts = _counts(sum(key[0] == rule for key in hit), sum(key[0] == rule for key in extra),
                                  sum(key[0] == rule for key in missed), sum(i["rule_id"] == rule for i in skipped),
                                  int(not expected_rule), int(not expected_rule and any(key[0] == rule for key in extra)))
            per_rule.setdefault((case["domain"], rule), []).append(rule_counts)
            kind_rules.setdefault((kind, case["domain"], rule), []).append(rule_counts)
    return {**_sum_counts(details), "cases": details,
            "per_rule": [dict(domain=domain, rule_id=rule, **_sum_counts(rows))
                         for (domain, rule), rows in sorted(per_rule.items())],
            "by_case_kind": {kind: {**_sum_counts(rows),
                "per_rule": [dict(domain=domain, rule_id=rule, **_sum_counts(counts))
                             for (group, domain, rule), counts in sorted(kind_rules.items()) if group == kind]}
                             for kind, rows in sorted(kinds.items())}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, help="JSON array of labeled cases")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cases = json.loads(args.cases.read_text(encoding="utf-8")) if args.cases else synthetic_cases()
    result = {"dataset": str(args.cases) if args.cases else "synthetic_smoke_not_dev_gold", **score_cases(cases)}
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
