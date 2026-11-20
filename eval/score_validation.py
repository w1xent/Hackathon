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
               statistic="champion", batch_id="batch-1", spectrum="AM1.5G", light_intensity=100,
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
    return [
        dict(name="clean-solar", domain="solar", records=solar, expected=[]),
        dict(name="changed-Jsc", domain="solar", records=bad_solar,
             expected=expected("solar.pce_consistency", "SYNTH-SOLAR", ["Voc", "Jsc", "FF", "Pin", "PCE"])),
        dict(name="clean-rag", domain="rag", records=rag, expected=[]),
        dict(name="decreasing-recall", domain="rag", records=bad_rag,
             expected=expected("rag.recall_monotonicity", "SYNTH-RAG", ["Recall@5", "Recall@10"])),
        dict(name="overlapping-chunks", domain="rag", records=bad_chunk,
             expected=expected("rag.chunk_overlap", "SYNTH-RAG", ["chunk_size", "chunk_overlap"])),
    ]


def _signature(issue):
    return (issue["rule_id"], issue["publication_id"], tuple(sorted(issue["record_ids"])))


def score_cases(cases):
    tp = fp = fn = clean = clean_fp = 0
    details = []
    for case in cases:
        report = validate_records(case["records"], case["domain"])
        predicted = {_signature(i) for i in report["issues"] if i["status"] == "violation"}
        expected = {_signature(i) for i in case["expected"]}
        hit, extra, missed = len(predicted & expected), len(predicted - expected), len(expected - predicted)
        tp += hit
        fp += extra
        fn += missed
        if not expected:
            clean += 1
            clean_fp += bool(extra)
        details.append(dict(name=case["name"], tp=hit, fp=extra, fn=missed,
                            not_evaluable=sum(i["status"] == "not_evaluable" for i in report["issues"])))
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    return dict(tp=tp, fp=fp, fn=fn, precision=precision, recall=recall,
                f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
                clean_cases=clean, clean_cases_with_false_positives=clean_fp,
                clean_case_false_positive_rate=clean_fp / clean if clean else None, cases=details)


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
