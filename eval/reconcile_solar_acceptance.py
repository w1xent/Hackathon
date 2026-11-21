"""Replay the accepted Solar archives with explicit, PDF-backed corrections."""

import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from unicodedata import normalize

from core.extract import ExtractionResult, Extractor, _Document, _atomic_write
from core.solar_records import make_table_record, table_record_value
from eval.score_extraction import metric, number


REPORT = Path("data/reports/role3/solar/priority_handoff/acceptance")
MEASUREMENT_B4_TABLE = "measurement_5d4d8ff0202499830a8db1c1"
MEASUREMENT_B4_FIGURE = "measurement_c6afc351ceaa56a513575439"


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    _atomic_write(path, json.dumps(data, ensure_ascii=False, indent=2, default=str) + "\n")


def by_id(rows, key):
    return {row[key]: row for row in rows}


def fold(text):
    return " ".join(normalize("NFKC", text or "").casefold().split())


def require(document, source, *needles):
    block = document.sources[source]
    if not all(any(fold(needle) in fold(block.get(field)) for field in ("text", "text_pdf")) for needle in needles):
        raise ValueError(f"Required wording unavailable in {source}: {needles}")


def edit(row, field, value, audit, evidence, reason):
    previous = row.get(field)
    if previous != value:
        record_id = next(row[key] for key in ("result_id", "layer_id", "measurement_id", "device_id", "material_id")
                         if row.get(key))
        audit.append({"record_id": record_id, "field": field, "old": previous, "new": value,
                      "source_ids": evidence, "reason": reason})
        row[field] = value


def reconcile_d001(records, archived, document, audit):
    devices = by_id(records["Device"], "device_id")
    archived_devices = by_id(archived["Device"], "device_id")
    materials = by_id(records["Material"], "material_id")
    # Match the precise sample labels. The other Device candidates stay separate.
    device_map = {"D001_DEV001": "D001_DEV001", "D001_DEV002": "device_b739d9be9a86336c4ea886fa",
                  "D001_DEV003": "device_288036c04aa3ef315fa2c3c0"}
    material_map = {}
    sources = {"D001_DEV001": ["p5_t1_r1c0", "p4_c2"], "D001_DEV002": ["p5_t1_r4c0", "p4_c2"],
               "D001_DEV003": ["p3_x1", "p4_c2"]}
    require(document, "p5_t1_r1c0", "Pristine")
    require(document, "p5_t1_r4c0", "0.01 M SrCl2")
    require(document, "p3_x1", "The concentration of NiCl2 is 0.01 M")
    require(document, "p4_c2", "0.01 M NiCl2")
    for old_id, new_id in device_map.items():
        prior, current = archived_devices[old_id], devices[new_id]
        if fold(prior.get("device_label")) != fold(current.get("device_label")):
            raise ValueError(f"D001 device evidence no longer agrees: {old_id}, {new_id}")
        if prior.get("architecture") and current.get("architecture") and prior["architecture"] != current["architecture"]:
            raise ValueError(f"Conflicting D001 architecture for {old_id}, {new_id}")
        old_material, new_material = prior["absorber_material_id"], current["absorber_material_id"]
        if material_map.get(old_material, new_material) != new_material:
            raise ValueError(f"Conflicting D001 material for {old_material}")
        material_map[old_material] = new_material
        audit.append({"device_alias": [old_id, new_id], "material_alias": [old_material, new_material],
                      "source_ids": sources[old_id]})
    old_materials = by_id(archived["Material"], "material_id")
    for old_id, new_id in material_map.items():
        if fold(old_materials[old_id].get("formula_normalized")) != fold(materials[new_id].get("formula_normalized")):
            raise ValueError(f"Conflicting D001 formula for {old_id}, {new_id}")

    records.update(Measurement=archived["Measurement"], Result=archived["Result"])
    for row in records["Measurement"]:
        if row.get("device_id"):
            ids = row["device_id"]
            edit(row, "device_id", [device_map[key] for key in ids], audit,
                 list(dict.fromkeys(source for key in ids for source in sources[key])), "Rebind exact archived sample labels")
    for row in records["Result"]:
        if row.get("device_id"):
            old_id = row["device_id"]
            edit(row, "device_id", device_map[old_id], audit, sources[old_id], "Rebind exact archived sample label")
        if row.get("material_id"):
            old_id = row["material_id"]
            edit(row, "material_id", material_map[old_id], audit,
                 [source for key, evidence in sources.items()
                  if archived_devices[key]["absorber_material_id"] == old_id for source in evidence],
                 "Rebind the absorber of the same archived sample")

    table = document.blocks["p5_t1"]
    labels = {cell["row"]: cell for cell in table["cells"] if cell["col"] == 0 and cell["row"]}
    primary = {5: "device_d2d2bc7e4c54051f02c9e7d1", 4: device_map["D001_DEV002"],
               3: "device_09543785894e2b0a4d50662c", 2: "device_a6355c8580c2742d6aa5fd43", 1: device_map["D001_DEV001"]}
    measurement = by_id(records["Measurement"], "measurement_id")["D001_MEAS001"]
    require(document, "p3_x3", "All J–V characteristics were measured under simulated AM 1.5G illumination with a reverse scan rate")
    require(document, "p5_c1", "different SrCl2 dopant concentrations under simulated AM 1.5G")
    for i, device_id in primary.items():
        label = labels[i]
        if fold(label.get("text_pdf") or label.get("text")) not in fold(devices[device_id].get("device_label")):
            raise ValueError(f"D001 Table 1 label disagrees with registry for row {i}")
    label_ids = [cell["cell_id"] for cell in labels.values()]
    edit(measurement, "device_id", [*measurement["device_id"], *(primary[i] for i in (2, 3, 5))], audit,
         [*label_ids, "p5_c1", "p3_x3"], "Table 1 samples use the stated J–V measurement")
    measurement["provenance"]["source_block_ids"] = list(dict.fromkeys(
        [*measurement["provenance"]["source_block_ids"], *label_ids]
    ))
    for row in records["Result"]:
        pr = row["provenance"]
        ids = pr["source_block_ids"]
        cells = [document.sources[key] for key in ids if document.sources[key].get("parent") == "p5_t1"]
        idx = cells[0]["row"] if len(cells) == 1 and cells[0]["col"] else None
        if not idx and ids == ["p3_x3"] and not row.get("device_id") and metric(row.get("metric_name")) == "voc":
            options = [i for i in (2, 3, 5) if any(
                fold(labels[i].get("text_pdf")) in fold(item) for item in pr["context"]
            )]
            if len(options) == 1:
                idx = options[0]
        if idx in primary and row.get("result_origin") == "primary":
            target = primary[idx]
            evidence = [*ids, labels[idx]["cell_id"], "p3_x3", "p5_c1"]
            if row.get("device_id") not in (None, target):
                raise ValueError(f"Conflicting D001 result variant for {row['result_id']}")
            for field, value in (("device_id", target), ("material_id", devices[target]["absorber_material_id"]),
                                 ("measurement_id", "D001_MEAS001")):
                edit(row, field, value, audit, evidence, "Explicit Table 1 sample and J–V method")
        elif not row.get("device_id") and row.get("material_id") == material_map["M002"] and ids == ["p2_x1"]:
            edit(row, "material_id", None, audit, ids, "Passage does not identify the concentration")

    ni_old, ni_new = "D001_DEV003", device_map["D001_DEV003"]
    stack = ["p3_x3", "p2_x3", "p4_c2"]
    require(document, "p3_x3", "FTO/compact-TiO2 (c-TiO2)/CsPbI2Br/P3HT/Au")
    require(document, "p2_x3", "Ag was thermally evaporated")
    for layer in archived["Layer"]:
        if layer.get("device_id") == ni_old and layer.get("layer_function") in {"front_contact", "ETL", "HTL"}:
            edit(layer, "device_id", ni_new, audit, stack, "Restore archived layer consistent with the reported stack")
            records["Layer"].append(layer)
    audit.append({"device_id": ni_new, "withheld": "back_contact", "source_ids": stack,
                  "reason": "Fabrication reports Ag while the J–V discussion reports Au"})


def add_record_result(rows, original, document, audit):
    evidence = table_record_value(original, document)
    if not evidence:
        raise ValueError("Expected an existing primary mean and an explicit record caption")
    value, source, caption = evidence
    original_id = original["result_id"]
    record = make_table_record(original, value)
    key = record["result_id"]
    if any(row["result_id"] == key for row in rows):
        raise ValueError(f"Repeated derived result ID: {key}")
    rows.append(record)
    audit.append({"record_id": key, "derived_from": original_id, "source_ids": [source, caption],
                  "reason": "Explicit Table 4 record, separate from the average"})


def reconcile_d021(records, document, audit):
    device = by_id(records["Device"], "device_id")
    measurements = by_id(records["Measurement"], "measurement_id")
    figure = measurements[MEASUREMENT_B4_FIGURE]
    table = measurements[MEASUREMENT_B4_TABLE]
    require(document, "p12_x1", "PCE = 5.25%", "VOC = 343", "JSC = 31.4", "FF = 0.49 (red line)")
    require(document, "p13_c1", "J-V curve", "B4 structure (red curve)")
    require(document, "p11_x1", "B4, with PCE = 3.85%")
    require(document, "p11_x1", "The B4 cell demonstrates an absolute increase in efficiency of approximately 1.5%",
            "Figure 10 compares the J-V curves")
    ids = [key for key in table["device_id"] if fold(device[key]["device_label"]) == "b4"]
    if len(figure["device_id"]) != 1 or fold(device[figure["device_id"][0]]["device_label"]) != "b4" or len(ids) != 1:
        raise ValueError("D021 B4 figure or Table 4 target is ambiguous")
    figure_device, table_device = figure["device_id"][0], ids[0]
    audit.append({"same_sample_label": [table_device, figure_device], "source_ids": ["p13_t1_r5c0", "p13_c1"],
                  "reason": "B4 appears in different measurement scopes; keep Figure 10 and Table 4 separate"})
    for row in tuple(records["Result"]):
        sources = row["provenance"]["source_block_ids"]
        if row["result_id"] == "result_054461e7efec2bd7fe49aa48":
            require(document, "p2_x2", "10.57% demonstrated up to now [9]")
            if row.get("result_origin") != "cited" or row.get("material_id") != "material_dff469d0887affe2a0a96":
                raise ValueError("D021 cited observation changed")
            edit(row, "material_id", None, audit, ["p2_x2"], "The literature value has no local material identity")
        if row["result_id"] == "result_af4a9b351356f0dfa1e0fca0":
            if (row.get("measurement_id") != MEASUREMENT_B4_FIGURE or "p11_x1" not in sources
                    or fold(device.get(row.get("device_id"), {}).get("device_label")) != "b4"):
                raise ValueError("D021 Figure 10 efficiency increase changed")
            edit(row, "device_id", figure_device, audit, ["p11_x1", "p13_c1"],
                 "Absolute increase attributed to B4 after the contact treatment in Figure 10")
        if ("p12_x1" in sources and row.get("result_origin") == "primary" and row.get("aggregation") == "champion"
                and fold(device.get(row.get("device_id"), {}).get("device_label")).startswith("b4")
                and (metric(row["metric_name"]), number(row["raw_value"], raw=True)) in
                {("pce", number("5.25")), ("voc", number("343")), ("jsc", number("31.4")), ("ff", number("0.49"))}):
            for field, value in (("device_id", figure_device), ("measurement_id", MEASUREMENT_B4_FIGURE)):
                edit(row, field, value, audit, ["p12_x1", "p13_c1"], "Red B4 J–V curve in Figure 10")
        if "p11_x1" in sources and row.get("result_origin") == "primary" and metric(row.get("metric_name")) == "pce":
            if number(row.get("raw_value"), raw=True) == number("3.85") and fold(
                device.get(row.get("device_id"), {}).get("device_label")
            ) == "b4":
                for field, value in (("device_id", table_device), ("measurement_id", MEASUREMENT_B4_TABLE)):
                    edit(row, field, value, audit, ["p11_x1", "p13_t1_r5c4", "p12_c2"], "B4 record of Table 4 quoted in prose")
        if set(sources) & {"p13_t1_r5c3", "p13_t1_r5c4"} and row.get("aggregation") == "mean" and row.get("device_id") == table_device:
            add_record_result(records["Result"], row, document, audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=REPORT)
    parser.add_argument("--output", type=Path, default=REPORT / "offline-reconciled")
    args = parser.parse_args()
    extractor = Extractor("solar")
    for publication, input_file in (("D001", args.report_dir / "D001.json"),
                                    ("D021", args.report_dir / "completed" / "D021.json")):
        parsed = read(Path(f"data/parsed/solar/dev/{publication}.json"))
        document = _Document(parsed)
        archive = read(input_file)
        if archive.get("publication_id") != publication or parsed.get("publication_id") != publication:
            raise ValueError(f"Mismatched publication inputs for {publication}")
        if archive.get("pdf_sha256") and archive["pdf_sha256"] != parsed["sha256"]:
            raise ValueError(f"PDF changed for {publication}")
        source_paths = [input_file]
        audit = []
        records = archive["records"]
        if publication == "D001":
            old = Path("data/reports/role3/solar/D001/chunked/records.json")
            source_paths.append(old)
            reconcile_d001(records, read(old), document, audit)
        else:
            reconcile_d021(records, document, audit)
        validated = extractor.models.validate_records(records)
        result = ExtractionResult("solar", publication, "partial", records=validated)
        extractor._finish(result)
        if not result.links_valid:
            raise ValueError(f"Reconciled links failed scope validation: {result.diagnostics}")
        extractor._ground(parsed, document, result)
        captures = [{"entity": entity, "record_id": key, "publication_id": publication, **data}
                    for (entity, key), data in result.grounding.items()]
        missing = {name: sum(row.get(name) is None for row in records["Result"] if row.get("result_origin") == "primary")
                   for name in ("device_id", "measurement_id", "material_id")}
        write(args.output / f"{publication}.json", {
            "publication_id": publication, "domain": "solar", "status": "partial", "incomplete": True,
            "mode": "offline_reconciled", "production_export_eligible": False, "links_valid": True, "requests_used": 0,
            "original_passes": archive["passes"], "missing_primary_links": missing,
            "inputs": {str(path): sha256(path.read_bytes()).hexdigest() for path in source_paths},
            "pdf_sha256": parsed["sha256"], "audit": audit, "diagnostics": [asdict(item) for item in result.diagnostics],
            "records": {name: [row.model_dump(mode="json", exclude_unset=True) for row in rows]
                        for name, rows in result.records.items()},
            "grounding": captures,
        })
        print(publication, {key: len(rows) for key, rows in records.items()}, missing,
              dict(Counter(item["_ground"]["status"] for item in captures if item["entity"] == "Result")))


if __name__ == "__main__":
    main()
