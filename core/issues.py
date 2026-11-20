"""JSON issues carry only explicitly verified source references."""
from copy import deepcopy
import hashlib
import json
from core.rules import load_rules


def make_issue(domain, rule_id, records, message, *, status="violation", details=None):
    ids = sorted({r["record_id"] for r in records})
    publications = sorted({r["publication_id"] for r in records})
    sources = []
    for record in records:
        candidates = record.get("sources", [])
        if record.get("source"):
            candidates = [*candidates, record["source"]]
        for source in candidates:
            if source.get("grounding_status") not in {"verified", "confirmed"}:
                continue
            page = source.get("source_page")
            if isinstance(page, bool) or not isinstance(page, int) or page < 1:
                continue
            entry = {**deepcopy(source), "record_id": record["record_id"], "publication_id": record["publication_id"]}
            if entry not in sources:
                sources.append(entry)
    config = load_rules(domain).get("checks", {}).get(rule_id, {})
    payload = [domain, rule_id, publications, ids, status, details or {}]
    issue_id = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:20]
    return {"issue_id": issue_id, "domain": domain, "publication_id": publications[0] if len(publications) == 1 else None,
            "rule_id": rule_id, "check_name": rule_id,
            "severity": config.get("severity", "warning") if status == "violation" else "info",
            "status": status, "message": message, "description": message,
            "record_ids": ids, "sources": sources, "details": details or {},
            "rule_source": config.get("source", "docs/role4.md: контракт нормализации и сопоставимости")}
