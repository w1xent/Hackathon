"""Adapter for case names and a small JSON-compatible role-4 contract."""
from copy import deepcopy

ALIASES = {
    "configuration_id": "config_id", "protocol_id": "evaluation_protocol",
    "dataset_split": "data_split", "k": "metric_k", "statistic": "aggregation",
}
CONTEXT_FIELDS = {
    "device_id", "measurement_id", "material_id", "batch_id", "scan_direction",
    "spectrum", "light_intensity", "temperature", "active_area", "area_unit",
    "area_definition", "certified", "measurement_type", "measurement_method",
    "architecture", "material_class", "device_type", "statistic", "task_id",
    "dataset_id", "dataset_version", "dataset_split", "protocol_id", "metric_variant",
    "metric_direction", "configuration_id", "experiment_id", "query_set_id",
    "relevance_definition", "evaluation_method", "k", "no_retrieval_ablation",
    "tokenizer", "illumination", "sample_size", "result_origin", "stability_protocol",
}


def adapt_record(record: dict) -> dict:
    """No entity joins or inferred conditions: callers must resolve foreign keys."""
    out = deepcopy(record)
    out.setdefault("record_id", out.get("result_id"))
    out.setdefault("metric", out.get("metric_name"))
    if "raw" not in out:
        out["raw"] = {
            "value": out.get("raw_value", out.get("metric_value", out.get("value"))),
            "unit": out.get("raw_unit", out.get("metric_unit", out.get("unit"))),
        }
    ctx = out.setdefault("context", {})
    if ctx is None:
        ctx = out["context"] = {}
    for key in CONTEXT_FIELDS:
        alias = ALIASES.get(key, key)
        if key not in ctx:
            if key in out:
                ctx[key] = deepcopy(out[key])
            elif alias in out:
                ctx[key] = deepcopy(out[alias])
            elif alias in ctx:
                ctx[key] = deepcopy(ctx[alias])
    provenance = out.get("provenance") or {}
    if "source" not in out and "sources" not in out and isinstance(provenance, dict) and provenance.get("source_page"):
        source = {key: deepcopy(value) for key, value in provenance.items() if key != "context"}
        for key in ("source_fragment", "source_table", "source_figure", "source_section"):
            if not source.get(key) and out.get(key):
                source[key] = deepcopy(out[key])
        if source.get("grounding_status") == "verified":
            source["original_grounding_status"] = "verified"
            source["grounding_status"] = "confirmed"
        out["source"] = source
    if "source" not in out and "sources" not in out and "source_page" in out:
        out["source"] = {key: deepcopy(out[key]) for key in (
            "source_page", "source_fragment", "source_section", "source_table", "source_figure",
            "grounding_status", "block_id", "bbox") if key in out}
    return out


def missing(value):
    return value is None or value == ""
