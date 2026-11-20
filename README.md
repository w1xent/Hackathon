кейс от ЮФУ ВИНИТИ РАН


## Роль 4: нормализация, правила и оценка

Реализация подготовлена в `role4-validation` поверх исходного коммита `d5db331`,
в котором был только README. Это модуль роли 4, не весь PDF/LLM-пайплайн команды.

Python 3.11+:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pytest -q
python -m eval.score_validation --output docs/validation_score.json
python -m core.passports solar --output docs/fields_solar.md
python -m core.passports rag --output docs/fields_rag.md
```

```python
from core.normalize import normalize_record
from core.validate import validate_records
from core.compare import compare_records

record = {
    "publication_id": "D001", "result_id": "r1", "metric_name": "FF",
    "metric_value": 0.78, "metric_unit": "fraction",
}
normalized = normalize_record(record, "solar")  # FF = 78%, raw остаётся 0.78
report = validate_records([record], "solar")     # недостающие входы → not_evaluable
```

- [Контракты, интеграция, ограничения и происхождение правил](docs/role4.md)
- [Паспорт Solar](docs/fields_solar.md), [паспорт RAG](docs/fields_rag.md)
- [Синтетический отчёт оценки](docs/validation_score.json)

Датасеты, PDF, виртуальное окружение и секреты в репозиторий не включаются.

### Выход Extractor роли 3

Для JSON с таблицами `Measurement` и `Result`:

```bash
python -m core.bundle records.json --output normalized.json
python -m eval.score_normalization --records records.json --matched matched_records.json --output retest.json
```

`normalized.json` сохраняет исходные измерения и все упоминания результатов,
добавляет логические протоколы, канонические результаты и кандидатов на повторы.
Эталон используется только оценщиком, не нормализатором. Подробности и ограничения
реального прогона D001 описаны в `docs/role4.md`.
