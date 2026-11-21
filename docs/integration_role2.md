# Стык роли 2 с ядром, извлечением и интерфейсом

Роль 2 выдаёт для каждой записи результат привязки (`_ground`). Чтобы метаданные не терялись,
ядро, модель извлечения и интерфейс принимают **один формат источника** —
`core.batch.source_payload(_ground, record)`, схема `docs/schemas/source_payload.schema.json`.

Это `core.contracts.Source` (page, fragment, block_id, bboxes, section, table, figure, method, status,
detail) плюс поля роли 2:

| Поле | Зачем |
|---|---|
| `status` | `verified` \| `visual_only` \| `needs_review` — `visual_only` обязателен (решение тимлида по графикам) |
| `checker_ok` | засчитает ли цитату официальный чекер (`null` — не определено; на скане `verified` только при `true`) |
| `rapidocr_found`, `tesseract_found` | только для сканов, раздельно: нашёл ли цитату наш OCR и нашёл ли Tesseract, которым проверяет чекер |
| `engine` | чем найдена цитата: слой PDF, RapidOCR, Tesseract |
| `bbox_source`, `bbox_precision` | откуда координаты и их точность: `word` \| `line` \| `cell` \| `approximate` |
| `bbox_exact` | `false` — координат нет или они приблизительные: **не показывать как точную подсветку** |
| `value_bboxes` | подсветка самого числа (отдельно от цитаты) |
| `region` | рамка таблицы/ячейки/рисунка (для `visual_only` — рамка графика) |
| `reasons` | причины `needs_review`/`visual_only` |
| `fragment_source` | `record` — цитата из записи; `suggested` — подобрана ролью 2 |

## Передача источника между этапами

Модель возвращает значение и `source_block_ids`. Роль 2 подбирает цитату по этим меткам.
Если число найдено за пределами всех переданных блоков, запись получает `needs_review`
с причиной `value_outside_source_blocks`.

`core.adapter` преобразует результат `source_payload(...)` в `core.contracts.Source` и проверяет
координаты в пределах физической страницы PDF. SQLite сохраняет поля источника в `sources.payload`.
Выгрузка берёт цитату из источника со статусом `verified`. Роль 4 сохраняет исходное и приведённое
значения, а в замечания включает только подтверждённые источники.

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

## visual_only и рамка рисунка

`visual_only`, подпись и рамка рисунка сохраняются в `Source`, SQLite и карточке. В штатной выгрузке RAG
только результаты с источником `verified` попадают в `results.csv`. Результаты `visual_only` перечисляются
в отчёте экспорта. В выгрузке Solar подпись рисунка попадает в `source_fragment`, если `checker_ok = true`.
Воспроизведение `dev_gold` сохраняет эталонные строки и подписи организаторов.

## Значения с графиков (core.charts) — что нужно от ролей 1 и 3

Роль 2 читает значения с изображений рисунков и кладёт их в `chart_values` блока рисунка
(`docs/pdf_contract.md`, раздел «Значения, прочитанные с изображения рисунка»). По умолчанию выключено
(`VINITI_CHARTS=off`): разбор, запросы извлечения и их кэш не меняются. Чтобы значения дошли до
результатов, нужны три небольшие правки в чужих зонах:

**Роль 1 — `core/adapter.py`, `build()`:** вызвать чтение после разбора и учесть режим в версии прогона
(только когда он не `off`, чтобы прежние прогоны оставались сопоставимыми):

```python
from core.charts import enrich as read_charts, mode_from_env
charts = mode_from_env()
if charts != "off":
    versions.update(json.dumps(["charts", charts]).encode())
...
def parse(article):
    parsed = parse_cached(...)
    ...
    read_charts(parsed, article.path, domain=domain, mode=charts)
    return _document(article, parsed)
```

То же для бенчмарка — `eval/run_extraction.py`, сразу после загрузки `docs`:
`for doc in docs: read_charts(doc, domain=args.domain)`.

**Роль 3 — `core/extract.py`, `_Document.context()`:** рисунок с `chart_values` считать свидетельством для
этапа с `Result` и передавать значения модели в данных блока:

```python
captioned_figure = captioned_figure or bool(block.get("chart_values") and "Result" in spec.entities)
...
if block.get("chart_values") and "Result" in spec.entities:
    payload["chart_values"] = [{k: v for k, v in item.items() if v is not None}
                               for item in block["chart_values"]]
```

**Роль 3 — промпты `domains/*/prompts/results.md`:** одно правило, например: «`chart_values` у рисунка —
значения, прочитанные с изображения. Их можно записывать как результаты: `source_figure` = метка рисунка,
`source_block_ids` = ID рисунка, `raw_value` как в `value`; если `printed` = false, добавьте к `raw_value`
префикс `~`. Такие значения подтверждаются только как `visual_only`».

Привязка к источнику уже готова: результат с `source_figure` получает `visual_only` с рамкой рисунка, цитата
в CSV — проверенная подпись рисунка. При включении в существующих статьях меняется вход этапа `results` для
частей с рисунками — эти части будут запрошены заново (платно), остальные возьмутся из кэша.

Порядок запуска: заполнить кэш графиков (`python -m core.charts <pdf_dir> --domain <d> --set <s> --mode on`),
затем конвейер с `VINITI_CHARTS=cache` — чтение графиков не повторяется.
