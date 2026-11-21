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


def metric_key(name: str) -> str:
    """Spelling-insensitive key: VOC, V_oc and V oc are one name; letters are never dropped."""
    return re.sub(r"[\s_\-]+", "", str(name)).casefold()


@lru_cache(maxsize=2)
def vocabulary(domain: str) -> dict[str, str]:
    """Spelling key -> canonical metric name from rules.yaml (canonical names follow the organizers)."""
    names = {}
    for canonical, spec in load_rules(domain)["fields"].items():
        for alias in (canonical, *spec.get("aliases", [])):
            key = metric_key(alias)
            if names.setdefault(key, canonical) != canonical:
                raise ValueError(f"{domain}: alias {alias!r} names both {names[key]} and {canonical}")
    return names


def metric_spec(record: dict, domain: str) -> dict | None:
    name, _ = metric_parts(record)
    canonical = vocabulary(domain).get(metric_key(name))
    if canonical is None:
        return None
    return dict(load_rules(domain)["fields"][canonical], name=canonical)


def canonical_metric_name(name: str | None, domain: str) -> str | None:
    """Canonical spelling of a known metric; unknown names are returned unchanged, never guessed."""
    if not isinstance(name, str) or not name.strip():
        return name
    base, k = metric_parts({"metric": name})
    canonical = vocabulary(domain).get(metric_key(base))
    if canonical is None:
        return name
    return canonical if k is None and "@" not in name else f"{canonical}@{name.rsplit('@', 1)[1]}"


def canonical_metric(record: dict, domain: str) -> str:
    spec = metric_spec(record, domain)
    return spec["name"] if spec else metric_parts(record)[0]


def context(record: dict) -> dict:
    return record.get("context") or {}


def effective_k(record: dict):
    explicit = context(record).get("k")
    _, suffix = metric_parts(record)
    return explicit if explicit is not None else suffix
