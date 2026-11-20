# Стык роли 2 с ядром, извлечением и интерфейсом

Роль 2 выдаёт для каждой записи результат привязки (`_ground`). Чтобы метаданные не терялись,
ядро, модель извлечения и интерфейс принимают **один формат источника** —
`core.batch.source_payload(_ground, record)`, схема `docs/schemas/source_payload.schema.json`.

Это `core.contracts.Source` (page, fragment, block_id, bboxes, section, table, figure, method, status,
detail) плюс поля роли 2:

| Поле | Зачем |
|---|---|
| `status` | `verified` \| `visual_only` \| `needs_review` — `visual_only` обязателен (решение тимлида по графикам) |
| `checker_ok` | засчитает ли цитату официальный чекер (`null` — не определено) |
| `engine` | чем найдена цитата: слой PDF, RapidOCR, Tesseract |
| `bbox_source`, `bbox_precision` | откуда координаты и их точность: `word` \| `line` \| `cell` \| `approximate` |
| `bbox_exact` | `false` — координат нет или они приблизительные: **не показывать как точную подсветку** |
| `value_bboxes` | подсветка самого числа (отдельно от цитаты) |
| `region` | рамка таблицы/ячейки/рисунка (для `visual_only` — рамка графика) |
| `reasons` | причины `needs_review`/`visual_only` |
| `fragment_source` | `record` — цитата из записи; `suggested` — подобрана ролью 2 |

## Что поменять (предложение, файлы принадлежат ролям 1 и 3)

**Роль 1 — `core/contracts.py`, `Source`:**

```python
status: Literal["pending", "verified", "visual_only", "needs_review"] = "pending"
checker_ok: bool | None = None
engine: str | None = None
bbox_source: str | None = None
bbox_precision: Literal["word", "line", "cell", "approximate"] | None = None
bbox_exact: bool = False
value_bboxes: tuple[Box, ...] = ()
region: Box | None = None
reasons: tuple[str, ...] = ()
fragment_source: Literal["record", "suggested"] = "record"
```

**Роль 1 — SQLite (`core/store.py`).** Таблица `sources` хранит источник JSON-полем `payload`, поэтому
миграция не нужна — достаточно класть туда `source_payload(...)` целиком. Для фильтров интерфейса
(«только точная подсветка», «не засчитает чекер») можно добавить вычисляемые колонки или индексы по
`json_extract(payload, '$.status')`, `$.checker_ok`, `$.bbox_exact`.

**Роль 3 — `core/models.py`, `Provenance`:**

```python
grounding_status: Literal["verified", "visual_only", "needs_review"] | None = None
```

и, если Provenance хранит привязку, — те же поля `checker_ok`, `bbox_precision`, `bbox_exact`.
По контракту модель возвращает страницу, значение и `source_block_ids`, цитату подбирает роль 2.

**Роль 5 — интерфейс.** Подсветку рисовать по `bboxes` (цитата) и `value_bboxes` (число), рамку — по `region`.
Если `bbox_exact = false` — пунктир и подпись «приблизительное место», для `visual_only` — рамка рисунка и
«значение с графика, проверьте визуально». Цвет статуса — по `status`, отметка «чекер не засчитает» — по
`checker_ok = false`. Примеры — `docs/examples/highlight_examples.json`.

## Проверка на выходе конвейера

```bash
python -m core.batch records.jsonl grounded.jsonl --domain rag --set dev         # привязка
python -m eval.checker_agreement <папка CSV> --domain rag --set dev --ocr \
       --gold data/packs/rag/dev_gold --out mismatches.csv                       # сверка и полнота
```

`checker_agreement` выводит долю `verified`/`visual_only`/`needs_review`, прохождение официального чекера,
**ложные verified** и полноту по всем ожидаемым значениям эталона — отдельно по категориям источников
(текстовые PDF, сканы, таблицы, объединённые ячейки, повторяющиеся числа, графики).
**Официальный чекер RAG запускать с `--ocr` и установленным Tesseract** — без OCR все цитаты на сканах
остаются неподтверждёнными (это не ошибка привязки).
