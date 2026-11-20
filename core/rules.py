"""Read domain configuration without depending on extraction or storage models."""
from functools import lru_cache
from importlib.resources import files
import re
import yaml


@lru_cache(maxsize=2)
def load_rules(domain: str) -> dict:
    if domain not in {"solar", "rag"}:
        raise ValueError(f"Unknown domain: {domain}")
    return yaml.safe_load(files(f"domains.{domain}").joinpath("rules.yaml").read_text(encoding="utf-8"))


def metric_parts(record: dict) -> tuple[str, int | None]:
    """Parse an explicitly numeric suffix, never infer a missing cutoff."""
    metric = str(record.get("metric", "")).strip()
    match = re.fullmatch(r"(.+?)@(\d+|k)", metric, re.IGNORECASE)
    if match:
        return match[1], int(match[2]) if match[2].isdigit() else None
    return metric, None


def metric_spec(record: dict, domain: str) -> dict | None:
    name, _ = metric_parts(record)
    for canonical, spec in load_rules(domain)["fields"].items():
        if name.casefold() in {canonical.casefold(), *(str(a).casefold() for a in spec.get("aliases", []))}:
            return dict(spec, name=canonical)
    return None


def canonical_metric(record: dict, domain: str) -> str:
    spec = metric_spec(record, domain)
    return spec["name"] if spec else metric_parts(record)[0]


def context(record: dict) -> dict:
    return record.get("context") or {}


def effective_k(record: dict):
    explicit = context(record).get("k")
    _, suffix = metric_parts(record)
    return explicit if explicit is not None else suffix
