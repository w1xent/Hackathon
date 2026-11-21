"""Small synthetic corpora for trying the interface without a model or dataset."""

from pathlib import Path

import pymupdf

from app.data_access import Corpus
from core.contracts import Article, ArticleResult, Decision, Document, Issue, Page, Record, Review, Source
from core.store import Store


def make_example_pdf(path: Path, title: str, lines: list[str]) -> tuple[Page, list[Source]]:
    sources = []
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=595, height=842)
        page.insert_text((45, 63), "SciExtract | synthetic demonstration", fontsize=11)
        page.insert_text((45, 107), title, fontsize=20)
        page.insert_text((45, 146), "Example results", fontsize=14)
        for index, line in enumerate(lines):
            top = 183 + index * 27
            page.insert_text((45, top), line, fontsize=12)
            fragment, _, value = line.rpartition(": ")
            quote_box = tuple(page.search_for(line)[0])
            match = page.search_for(value, clip=pymupdf.Rect(44, top - 20, 550, top + 8))
            value_boxes = (tuple(match[-1]),) if match and fragment else ()
            sources.append(Source(1, line, bboxes=(quote_box,), method="native", status="needs_review",
                                  bbox_exact=True, value_bboxes=value_boxes, bbox_precision="word"))
        metadata = Page(1, page.rect.width, page.rect.height)
        pdf.save(path)
    return metadata, sources


def values(metric, value, unit, **fields):
    return {"metric_name": metric, "raw_value": str(value), "raw_unit": unit, "metric_value": value,
            "metric_unit": unit, "normalized_value": value, "normalized_unit": unit,
            "extraction_status": "extracted", "normalization_status": "normalized",
            "result_origin": "primary", **fields}


def seed_demo(root: Path) -> dict[str, Corpus]:
    db = root / "demo.sqlite"
    corpora = {}
    with Store(db) as store:
        for domain, name, lines, build in (
            ("solar", "Thin-film solar cells", ["Target device PCE: 22.4",
             "Control device PCE: 20.1", "Open-circuit voltage: 1.12"], solar_demo),
            ("rag", "Retrieval benchmark", ["Baseline Recall@3: 0.80",
             "Reranked Recall@3: 0.84", "Baseline Recall@6: 0.89"], rag_demo),
        ):
            folder = root / domain
            folder.mkdir()
            path = folder / "D001.pdf"
            page, sources = make_example_pdf(path, name, lines)
            document = Document(Article(domain, path), (page,), ())
            result = ArticleResult(document, Decision(True, bibliography={"title": name, "year": 2026}),
                                   build(sources))
            store.replace_article(result, "demo-1", "demo")
            corpora[domain] = Corpus(db, folder)
    return corpora


def solar_demo(sources: list[Source]) -> Review:
    material = {"material_name_raw": "FAPbI3", "material_class": "perovskite"}
    device = {"device_type": "single_junction", "architecture": "p-i-n", "absorber_material_id": "M1",
              "active_area": 0.1, "area_unit": "cm^2", "area_definition": "mask"}
    measurement = {"measurement_type": "JV", "spectrum": "AM1.5G", "light_intensity": 100,
                   "intensity_unit": "mW/cm^2", "scan_direction": "reverse", "certified": False}
    context = {**material, **device, **measurement, "statistic": "champion"}
    records = [
        Record("materials", "M1", material),
        Record("devices", "DEV1", device),
        Record("devices", "DEV2", device),
        Record("measurements", "JV1", {**measurement, "device_id": "DEV1"}),
        Record("measurements", "JV2", {**measurement, "device_id": "DEV2"}),
    ]
    for index, (metric, number, unit, device_id, measurement_id) in enumerate(
        (("PCE", 22.4, "%", "DEV1", "JV1"), ("PCE", 20.1, "%", "DEV2", "JV2"),
         ("Voc", 1.12, "V", "DEV1", "JV1"))
    ):
        fields = values(metric, number, unit, device_id=device_id, measurement_id=measurement_id,
                        material_id="M1", aggregation="champion", validation_context=context)
        records.append(Record("results", f"S{index + 1}", fields, (sources[index],)))
    issue = Issue("I1", "solar.pce_consistency", "Для проверки PCE в примере не заданы Jsc и FF.",
                  record_ids=("S1", "S3"), status="not_evaluable",
                  details={"missing_inputs": ["Jsc", "FF"]})
    return Review(tuple(records), (issue,))


def rag_demo(sources: list[Source]) -> Review:
    dataset = {"dataset_name": "Demo QA", "dataset_version": "1", "data_split": "test"}
    experiment = {"evaluation_protocol": "demo-protocol", "sample_size": 30}
    context = {**dataset, **experiment, "metric_variant": "standard", "metric_direction": "higher_is_better",
               "task_id": "T1", "dataset_id": "DS1"}
    records = [
        Record("datasets", "DS1", dataset),
        Record("tasks", "T1", {"task_type": "QA"}),
        Record("configurations", "C1", {"rag_variant": "Baseline", "top_k": 6}),
        Record("configurations", "C2", {"rag_variant": "Reranked", "top_k": 6}),
        Record("experiments", "E1", experiment),
    ]
    for index, (number, k, config) in enumerate(((0.80, 3, "C1"), (0.84, 3, "C2"), (0.89, 6, "C1"))):
        fields = values("Recall", number, "fraction", metric_k=k, metric_variant="standard",
                        metric_direction="higher_is_better", experiment_id="E1", config_id=config,
                        dataset_id="DS1", task_id="T1", validation_context=context)
        fields.update(normalized_unit="dimensionless", metric_unit="dimensionless")
        records.append(Record("results", f"R{index + 1}", fields, (sources[index],)))
    return Review(tuple(records))
