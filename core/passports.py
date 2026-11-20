"""Generate field passports from domain YAML; optionally include role-3 schema."""
import argparse
from pathlib import Path
import yaml
from core.rules import load_rules


def _cell(value):
    if isinstance(value, list):
        value = ", ".join(map(str, value))
    return str(value if value is not None else "явно заданная единица").replace("|", "\\|").replace("\n", " ")


def generate_passport(domain: str, schema: dict | None = None) -> str:
    rules = load_rules(domain)
    lines = [f"# Паспорт полей: {domain}", "", "Источник: domains/" + domain + "/rules.yaml. Генерируется автоматически.", "",
             "| Поле | Тип | Назначение | Приведённая единица / шкала | Нужно для | Контекст сравнения |",
             "|---|---|---|---|---|---|"]
    fields = {name: dict(spec) for name, spec in rules["fields"].items()}
    if schema is not None:
        if not isinstance(schema, dict) or not isinstance(schema.get("fields"), dict):
            raise ValueError("Optional schema must have a top-level fields mapping")
        for name, spec in schema["fields"].items():
            if not isinstance(spec, dict):
                raise ValueError(f"Field {name} must be a mapping")
            fields[name] = {**fields.get(name, {}), **spec}
    for name, spec in fields.items():
        lines.append("| " + " | ".join(_cell(x) for x in [name, spec.get("type", "number | null"), spec.get("purpose", spec.get("description", "Назначение не описано в схеме")),
                     spec.get("unit"), spec.get("required_for", []), spec.get("comparison_context", [])]) + " |")
        if spec.get("require_scale_evidence"):
            lines.append(f"| {name}: подтверждение шкалы | text/header | Исходная единица либо scale + scale_evidence; иначе ambiguous | {spec.get('scale')} | нормализация | источник записи |")
    lines += ["", "## Контекст обязательных проверок", ""]
    for name, spec in rules["checks"].items():
        lines.append(f"- `{name}`: поля {', '.join(spec.get('inputs', [])) or 'см. назначение полей'}; контекст {', '.join(spec.get('group_by', [])) or 'одна запись'}. Источник: {spec.get('source', 'план')}.")
    lines += ["", "Для сопоставления обязательны: " + ", ".join(rules["comparison"]["required"]) + ".",
              "", "Идентификаторы сущностей разрешает вызывающий код; неизвестные значения остаются null. Составной ключ записи: (domain, publication_id, record_id)."]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=["solar", "rag"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--schema", type=Path, help="Optional YAML with a top-level fields mapping; field metadata is merged into the passport")
    args = parser.parse_args()
    schema = yaml.safe_load(args.schema.read_text(encoding="utf-8")) if args.schema else None
    args.output.write_text(generate_passport(args.domain, schema), encoding="utf-8")


if __name__ == "__main__":
    main()
