"""Versioned CSV headers from the two participant templates."""

HEADERS = {
    "solar": {
        "publications": (
            "publication_id", "title", "year", "DOI", "authors", "in_scope", "exclusion_reason",
        ),
        "materials": (
            "publication_id", "material_id", "material_name_raw", "formula_normalized",
            "material_class", "dimensionality", "additives", "bandgap_value", "bandgap_unit",
            "bandgap_method", "note",
        ),
        "devices": (
            "publication_id", "device_id", "absorber_material_id", "device_label", "device_role",
            "device_type", "architecture", "substrate_type", "active_area", "area_unit",
            "area_definition", "encapsulation", "note",
        ),
        "layers": (
            "publication_id", "layer_id", "device_id", "layer_order", "layer_function",
            "layer_material", "layer_thickness", "thickness_unit", "deposition_method",
            "annealing_temperature", "annealing_time", "atmosphere", "note",
        ),
        "measurements": (
            "publication_id", "measurement_id", "device_id", "measurement_type", "spectrum",
            "light_intensity", "intensity_unit", "scan_direction", "scan_rate", "mask_used",
            "certified", "certification_lab", "temperature", "stability_protocol",
            "stress_conditions", "note",
        ),
        "results": (
            "publication_id", "result_id", "device_id", "measurement_id", "material_id",
            "metric_name", "metric_value", "metric_unit", "aggregation", "spread_value",
            "n_devices", "time_point", "time_unit", "raw_value", "raw_unit", "normalized_value",
            "normalized_unit", "result_origin", "cited_publication_id", "source_page",
            "source_section", "source_table", "source_figure", "source_fragment",
            "extraction_status", "duplicate_of", "note",
        ),
        "issues": (
            "publication_id", "issue_id", "record_ids", "check_name", "description",
            "source_page", "source_fragment",
        ),
    },
    "rag": {
        "publications": (
            "publication_id", "title", "year", "DOI", "authors", "in_scope", "exclusion_reason",
        ),
        "configurations": (
            "publication_id", "config_id", "rag_variant", "retrieval_method", "retriever_model",
            "embedding_model", "embedding_version", "chunking_method", "chunk_size",
            "chunk_overlap", "chunk_unit", "index_type", "vector_store", "top_k",
            "reranker_model", "generator_model", "generator_version", "prompt_strategy",
            "context_strategy", "note",
        ),
        "datasets": (
            "publication_id", "dataset_id", "dataset_name", "dataset_version", "language",
            "data_split", "scientific_domain", "note",
        ),
        "tasks": (
            "publication_id", "task_id", "task_type", "note",
        ),
        "experiments": (
            "publication_id", "experiment_id", "evaluation_protocol", "baseline_name", "hardware",
            "latency_ms", "tokens_per_query", "sample_size", "note",
        ),
        "results": (
            "publication_id", "result_id", "experiment_id", "config_id", "dataset_id", "task_id",
            "metric_group", "metric_name", "metric_variant", "metric_direction", "metric_k",
            "metric_value", "metric_unit", "baseline_value", "aggregation", "sample_size",
            "raw_value", "raw_unit", "normalized_value", "normalized_unit", "result_origin",
            "cited_publication_id", "source_page", "source_section", "source_table",
            "source_figure", "source_fragment", "extraction_status", "duplicate_of", "note",
        ),
        "issues": (
            "publication_id", "issue_id", "record_ids", "check_name", "description",
            "source_page", "source_fragment",
        ),
    },
}

# (field, target table, accepts a semicolon-separated list)
REFERENCES = {
    "solar": {
        "devices": (("absorber_material_id", "materials", False),),
        "layers": (("device_id", "devices", False),),
        "measurements": (("device_id", "devices", True),),
        "results": (
            ("device_id", "devices", False),
            ("measurement_id", "measurements", False),
            ("material_id", "materials", False),
            ("duplicate_of", "results", False),
        ),
    },
    "rag": {
        "results": (
            ("experiment_id", "experiments", False),
            ("config_id", "configurations", False),
            ("dataset_id", "datasets", False),
            ("task_id", "tasks", False),
            ("duplicate_of", "results", False),
        ),
    },
}


def key_column(domain: str, table: str) -> str:
    if table == "publications":
        return "publication_id"
    return HEADERS[domain][table][1]
