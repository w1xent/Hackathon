# Контракт: PDF, блоки и привязка к источнику (роль 2)

## Общие соглашения

- **Страницы** нумеруются с 1, номер — это страница файла PDF, а не печатная нумерация журнала.
- **Координаты** — PDF points, начало в **левом верхнем** углу страницы (как в PyMuPDF).
  Прямоугольник: `{page, x0, y0, x1, y1}`. Размер страницы — в `pages[].width/height` разбора.
- **Ключ статьи** — `(domain, publication_id)`, где `publication_id` — имя PDF без расширения.

## Разбор: `data/parsed/<domain>/<set>/<publication_id>.json`

```bash
python -m core.parse data/packs/rag/dev --domain rag --set dev        # весь набор, с кэшем
python -m core.parse data/packs/rag/dev --domain rag --set dev --only D002 --force
```

| Поле | Что внутри |
|---|---|
| `sha256`, `parser_version` | ключ кэша; при смене PDF или версии разбор повторяется |
| `pages[]` | `page, width, height, has_text, ocr` |
| `pages_without_text` | страницы без текстового слоя (на них включается OCR) |
| `blocks[]` | блоки в порядке чтения (см. ниже) |
| `ocr_pages` | OCR-строки с координатами для страниц без текста |

Блок: `block_id, kind, page, bbox[x0,y0,x1,y1], text, text_pdf, source (pdf|ocr), regions[]`.

- `text` — текст Docling (удобно для LLM), `text_pdf` — слова PyMuPDF внутри bbox.
  **Дословные цитаты брать из `text_pdf`**: по нему проверяет скрипт организаторов.
- Таблица (`t`): `label` («Table 3»), `caption_ids`, `n_rows`, `n_cols`, `markdown`,
  `flags` (`table_partial`, `cell_without_bbox`, `no_header`, `table_empty`), `cells[]`.
- Ячейка: `cell_id, row, col, row_span, col_span, header, row_header, text, text_pdf, bbox`.
- Подпись (`c`): `label`, `caption_of` — к какой таблице/рисунку относится.

#### Связи, которые достраиваются без Docling (`core.parse.link_structure`, `text_version` ≥ 6)

Docling связывает подпись с таблицей или рисунком не всегда: например, IEEE-подпись «TABLE I» стоит над
таблицей отдельным блоком. Связи достраиваются детерминированно, `block_id` и `kind` не меняются:

| Поле | У кого | Что значит |
|---|---|---|
| `caption_ids` | таблица, рисунок | подписи; первая — сама подпись, далее строка-заголовок таблицы («LABELS FOR TOPIC CLUSTERS») |
| `caption_link` | таблица, рисунок | `docling` — связь дал Docling; `layout` — подпись без связи привязана по геометрии: тот же тип метки, перекрытие по горизонтали, зазор ≤ 30 pt; `tesseract` — на странице-скане подпись не распознал RapidOCR и она восстановлена по словам Tesseract (см. ниже) |
| `caption_review` | таблица на скане | подпись не восстановлена: `tesseract_unavailable`, `caption_not_found` или `caption_ambiguous: …` (кандидаты ближе 8 pt друг к другу по зазору) — нужна проверка |
| `origin: "tesseract"` | подпись | блок подписи создан по Tesseract: `text` и `text_pdf` дословно как у Tesseract (им чекер `--ocr` проверяет цитаты на сканах; возможны ошибки OCR вроде «Fable 2.»), `label` нормализована («Table 2»), `block_id` — следующий свободный номер подписи на странице. Пример: `docs/examples/d021_tables.json` |
| `title_ids` | таблица | какие из `caption_ids` — строка-заголовок между подписью и таблицей (у неё `caption_of`, `kind` прежний) |
| `label` | подпись, таблица, рисунок | метка ищется сначала по `text_pdf`, потом по `text`: в `text` Docling к подписи могут прилипать подписи осей («Questions Correct … Fig. 7.») |
| `mention_ids` | таблица, рисунок | до трёх абзацев со ссылкой на метку («Figure 6», «Table I»; «Table II» и «Table 11» не считаются), сначала с той же страницы. Здесь лежат числа, напечатанные в тексте, а не на рисунке (D016: счётчики 29/99/65 к Fig. 6 — в `p6_x2`) |
| `chart_numbers` | рисунок | числа слоя PDF внутри рамки рисунка (без подписи) с `bbox`; `axis: true` — подпись шкалы (≥3 числа ровным столбиком или строкой с равным шагом), не значение |
| `flags: ["regridded_from_pdf"]`, `docling_n_cols` | таблица | Docling склеил столбцы и заполнил ячейки текстом, которого нет в видимом слое PDF (скрытый текстовый слой, Solar D021 «Table 4»): сетка перестроена по словам слоя PDF — столбцы по просветам, строки Docling. `cell_id` той же схемы, `text` = `text_pdf` |
| `flags: ["cell_text_mismatch"]` | таблица | то же, но надёжную сетку восстановить не удалось (Solar D012 `p12_t2`, P056): `text` Docling у ячеек не совпадает со слоем PDF — читать `text_pdf`, значения из такой таблицы проверять вручную |
| `flags: ["chart_unstructured"]` | рисунок | на рисунке есть числа, но их связь со столбцом, группой и легендой не восстановлена. **Значения с такого рисунка требуют ручной проверки**: статус привязки — `visual_only`, не `verified` |

#### Значения, прочитанные с изображения рисунка (`core.charts`, по включению)

`core.charts.enrich(parsed, pdf, domain=...)` добавляет рисункам с меткой (кроме значков и схем без чисел)
поле `chart_values` — значения, прочитанные моделью со зрением (KIE, `input_image`) с выреза рисунка вместе
с подписью:

```json
"chart_values": [{"panel": null, "series": "SLIC RAG", "x": "Topic Questions", "metric": "% Correct",
                  "value": "92.00", "unit": "%", "printed": true}]
```

- `printed: true` — число напечатано на рисунке и переписано как есть; `false` — оценено по осям
  (в эталоне такие пишутся с `~`).
- Режим — `VINITI_CHARTS` или аргумент `mode`: `off` (по умолчанию, поле не появляется), `cache` (только
  прочитанное ранее, без запросов), `on` (недостающее читается через KIE, платно ≈0,05–1,6 кредита на рисунок).
  Кэш — `data/cache/charts/<домен>/<хеш выреза, промпта и модели>.json`; сбой чтения не кэшируется.
- Для RAG читаются все значения; для Solar — только параметры прибора (PCE, Voc, Jsc, FF, стабилизированный
  и сохранённый КПД) из легенд и подписей, без точек кривых.
- Значения с графиков **никогда не `verified`**: привязка к источнику даёт им `visual_only`, цитата в CSV —
  подпись рисунка.
- Заполнить кэш для набора: `python -m core.charts data/packs/rag/dev --domain rag --set dev --mode on`.
- Пилот на 13 рисунках dev: 161 из 179 эталонных значений (RAG 93%, Solar 73%).

Адаптер читает значения графиков, Extractor передаёт `chart_values` в запрос этапа `Result` и добавляет
инструкции в промпт.

### Формат источника в ядре и интерфейсе

Ядро, извлечение и интерфейс принимают один формат источника — `core.batch.source_payload(_ground, record)`,
схема `docs/schemas/source_payload.schema.json`. Это `core.contracts.Source` (page, fragment, block_id,
bboxes, section, table, figure, method, status, detail) плюс поля роли 2:

| Поле | Зачем |
|---|---|
| `status` | `verified` \| `visual_only` \| `needs_review`; `visual_only` — значение прочитано с рисунка |
| `checker_ok` | засчитает ли цитату официальный чекер (`null` — не определено; на скане `verified` только при `true`) |
| `rapidocr_found`, `tesseract_found` | только для сканов: нашёл ли цитату наш OCR и Tesseract, которым проверяет чекер |
| `engine` | чем найдена цитата: слой PDF, RapidOCR, Tesseract |
| `bbox_source`, `bbox_precision` | откуда координаты и их точность: `word` \| `line` \| `cell` \| `approximate` |
| `bbox_exact` | `false` — координат нет или они приблизительные; не показывать как точную подсветку |
| `value_bboxes` | подсветка самого числа (отдельно от цитаты) |
| `region` | рамка таблицы, ячейки или рисунка (для `visual_only` — рамка графика) |
| `reasons` | причины `needs_review` и `visual_only` |
| `fragment_source` | `record` — цитата из записи; `suggested` — подобрана `core.quote` |

Модель возвращает значение и `source_block_ids`; цитата подбирается по этим меткам. Если число найдено за
пределами переданных блоков, запись получает `needs_review` с причиной `value_outside_source_blocks`.
`core.adapter` преобразует payload в `core.contracts.Source` и проверяет координаты в пределах физической
страницы. SQLite хранит поля источника в `sources.payload`. Выгрузка берёт цитату из источника со статусом
`verified`. Для `visual_only` в штатном RAG-экспорте результат не попадает в `results.csv`, а перечисляется
в отчёте экспорта; в Solar подпись рисунка попадает в `source_fragment`, если `checker_ok = true`.
Подсветка в интерфейсе: по `bboxes` (цитата) и `value_bboxes` (число), рамка — по `region`; при
`bbox_exact = false` — пунктир и «приблизительное место». Примеры — `docs/examples/highlight_examples.json`.

### Идентификаторы

`p{страница}_{тип}{номер}`: номер — порядок чтения внутри страницы и типа.
Типы: `x` текст, `h` заголовок, `c` подпись, `t` таблица, `f` рисунок, `m` формула, `n` колонтитул, `o` прочее.
Ячейка: `p6_t1_r3c2` (строка и столбец с 0). Повторный разбор того же PDF той же версией даёт те же ID
(тест `tests/test_parse.py::test_reparse_keeps_block_ids`).

Поиск: `core.parse.find_block(parsed, "p6_t1_r4c1")`, `core.parse.find_labeled(parsed, 6, "Table 1", "t")`.

## Привязка: `core.ground.ground()`

```python
from core.ground import PdfDoc, ground
from core.parse import load_parsed, ocr_pages_of, find_block
from core.pdftext import Rect

parsed = load_parsed("rag", "dev", "D001")
doc = PdfDoc("data/packs/rag/dev/D001.pdf", ocr_pages_of(parsed))
cell = find_block(parsed, "p6_t1_r4c1")
res = ground(doc, page=6, fragment="Table 1:", raw_value=".204", kind="table",
             hint=Rect(6, *cell["bbox"]))
res.to_dict()
```

Вход от роли 3: `page`, `fragment` (дословно), `raw_value` (как напечатано), `kind` (`text|table|figure`),
`hint` — bbox блока или ячейки из `source_block_ids` (сильно уменьшает неоднозначность).

Выход:

| Поле | Значение |
|---|---|
| `status` | `verified`, `visual_only` (найдено только место — рисунок; значение с графика автоматически не подтверждается) или `needs_review` (причины в `reasons`). Запись никогда не удаляется |
| `mode` | `text`, `table`, `ocr`, `visual` (график/скан — нужна визуальная проверка), `none` |
| `reasons[]` | причины `needs_review`, список в `core.ground.REASONS` |
| `rects[]` | подсветка фрагмента, по прямоугольнику на строку |
| `value_rects[]` | подсветка самого числа |
| `value_where` | `fragment`, `block` (в ячейке/таблице из `hint`), `page` |
| `value_match` | `literal` или `numeric` (`8.8` и напечатанное `8.80`) |
| `found_pages` | при `wrong_page`: где фрагмент найден; заявленная страница не исправляется |
| `region` | область блока из `hint` (для графика — рамка рисунка) |
| `bbox_source` | откуда координаты: `pdf_words`, `pdf_search`, `rapidocr_lines`, `tesseract_words`, `table_cell`, `approximate` |
| `bbox_precision` | точность координат: `word`, `line`, `cell`, `approximate`. Подтверждение цитаты и точность координат — разные вещи: `verified` с `approximate` допустим, но приблизительные координаты никогда не выдаются за точные |

`verified` ставится, только если фрагмент найден на заявленной странице, место однозначно, координаты есть,
число есть во фрагменте или в переданном блоке **и цитату найдёт `tools/check_submission.py`** (`checker_ok`).
Значения с графиков автоматически не подтверждаются.

Нормализация цитаты — буквальная копия `norm()` из проверяющего скрипта (NFKC, мягкий перенос, перенос через
дефис на границе строк, пробелы). Совпадение проверяет `tests/test_checker_parity.py`: на всех страницах dev
и на каждой цитате эталона наш `checker_ok` совпадает с решением чекера. На OCR-страницах координаты и
основной текст дают RapidOCR; если установлен Tesseract (`docs/setup_pdf.md`), цитата дополнительно
сверяется с его текстом теми же параметрами, что у чекера `--ocr` (`checker_ok`, причина `tesseract_mismatch`).
**Правило для сканов (обязательное):** `verified`/`visual_only` на странице без текстового слоя — только при
`checker_ok = true`, то есть при положительном ответе Tesseract. Отклонил — `needs_review` (`tesseract_mismatch`);
Tesseract недоступен или без результата — `needs_review` (`checker_unverified`), `checker_ok = null`. Проверка
выполняется на выходе `ground()` для любого пути привязки (текст, таблица, рисунок, локатор). Поля `rapidocr_found`
(наш OCR нашёл цитату) и `tesseract_found` (Tesseract нашёл) — раздельные показатели, на текстовых PDF `null`.
Если RapidOCR цитату не распознал, а Tesseract (как чекер) нашёл, запись подтверждается по
Tesseract (`engine = tesseract`), координаты — прямоугольники слов Tesseract (`bbox_precision = word`); если и в
словах Tesseract последовательности нет — приблизительные по похожему месту (`bbox_precision = approximate`).
Проверено на эталоне RAG: наши неподтверждённые цитаты на сканах (101) совпадают с ненайденными чекером `--ocr`.

### Сверка с чекером по каждой записи

```bash
python -m eval.checker_agreement <папка с CSV> --domain rag --set dev --ocr --out mismatches.csv
```

Для каждой цитаты сравнивает наш статус и `checker_ok` с решением официального скрипта. Флаг `--gold <dev_gold>` добавляет
**полноту по всем ожидаемым значениям эталона**: каждое ожидаемое значение сопоставляется с записью выхода
(та же статья и число, предпочтительно та же страница); записи без страницы/цитаты — `no_source`, значения,
которых в выходе нет, — `missing`. Знаменатель — 653 (Solar dev) и 37 569 (RAG dev), а не число найденных цитат. Главная метрика —
**ложные verified** (verified, а чекер цитату не находит); на эталонах обоих комплектов их 0, расхождений
`checker_ok` с чекером — 0 из 38 001 цитаты. Код возврата 1, если есть ложные verified.

### Два комплекта — два проверяющих скрипта

`PdfDoc(path, ocr_pages, checker=...)` — профиль скрипта организаторов, по которому считается `checker_ok`:

| Профиль | Комплект | Как скрипт ищет цитату |
|---|---|---|
| `nfkc` | RAG | pypdf **или** PyMuPDF; NFKC, пробелы, перенос через дефис |
| `alnum` | Solar | **только pypdf**; нижний регистр, остаются только `a-z 0-9 . %`; цитаты, начинающиеся с `Table`/`Supplementary`, не проверяются |

Поэтому в Solar цитату для `source_fragment` надёжнее брать так, чтобы она была и в тексте pypdf
(наш `checker_ok=False` означает: скрипт её не найдёт, например «mA/cm 2» с отделённым индексом в D003).

**Локатор таблицы (Solar).** Шаблон Solar разрешает вместо цитаты писать `Table 2, строка [24]`,
`Table 3, столбец 40Ge` или `Table 2, столбец PCE(AVG), Spiro-OMeTAD` (`core.ground.parse_locator`).
Если передан блок таблицы из разбора (`ground(..., table=find_labeled(parsed, page, "Table 2", "t"))`),
строка и столбец ищутся по тексту ячеек Docling, число — в ячейке на их пересечении
(`value_where = "cell"`, `block_id` = ID ячейки). Пустые ячейки под текстовой меткой наследуют её
(Docling не всегда объединяет ячейку «Spiro-OMeTAD» на строки Forward/Reverse). Без блока таблицы —
поиск по геометрии строки в области `hint` (`value_where = "row"`). `Supplementary …` → `supplementary_reference`.

Решение «засчитает ли чекер Solar» считается буквальной копией его `norm()` (`core.textnorm.alnum_checker_norm`,
без NFKC: «R²» → «r»), поэтому «R2 of 0.88» при напечатанном «R² of 0.88» получает `checker_mismatch`.
Поиск фрагмента: сначала буквально после нормализации, при неудаче — в мягкой форме (как у Solar-скрипта),
чтобы найти место для подсветки; засчитает ли его скрипт, всё равно показывает `checker_ok`.

### Номер в метке подписи — не значение

Число ищется во фрагменте **после** метки подписи (`Figure 6:`, `Fig. 3a`, `Table 2.`, `F I G U R E 5`):
`Figure 6:` при значении `6` не подтверждается (для рисунка — `visual_only`), а измерение, написанное в подписи
после метки (`Figure 2: … PCE of 21.3%`), подтверждается. Подбор цитаты номер из метки не использует.

### Число не во фрагменте

- **Сразу за цитатой** («highest PCE of» + «17.06%» в том же блоке текста) — `value_where = "adjacent"`, подтверждается.
- **В таблице несколько раз** — передайте `context` (метрика, датасет, вариант системы, метка прибора):
  выбирается ячейка, у которой подписи строки и заголовки столбца совпали минимум с двумя
  подписями контекста (`value_where = "cell"`, `block_id` = ячейка). Иначе `ambiguous_value`.

## Подбор цитаты: `core.quote.suggest_fragment`

```python
from core.quote import suggest_fragment
s = suggest_fragment(doc, page=6, raw_value=".204", hint=Rect(6, *cell["bbox"]))
# {"status": "ok", "fragment": "RA-CoT .204", "rects": [...], "value_rects": [...], "unique": True, "checker_ok": True}
```

Строит цитату **из слов самого PDF**: самый короткий фрагмент вокруг числа с содержательным словом,
однозначный на странице и засчитываемый проверяющим скриптом комплекта. На эталонах dev:
статус `ok` у 94–99 % значений, `not_checker_safe` — 0 %. **Рекомендация роли 3:** не просить модель
цитировать дословно, а брать цитату отсюда (модель указывает страницу, значение и `source_block_ids`).

## Пакетная привязка (точка подключения конвейера): `core.batch`

```bash
python -m core.batch records.jsonl out.jsonl --domain solar --set test
```

Вход — JSONL записей (поля как в `results.csv` + необязательные `source_block_ids`, `context`).
Выход — те же записи + `_ground`; если цитаты не было, она подбирается и запись привязывается по ней
(`_ground.fragment_source = "suggested"`, `_ground.fragment`), исходные поля записи не меняются.
Область ищется так: `source_block_ids` (блок или ячейка) → метка таблицы/рисунка на странице.
В Python: `Grounder(domain, set).ground_record(rec)`.

Профиль проверяющего скрипта берётся из `domains/<домен>/pack.json` (`"checker": "nfkc" | "alnum"`).

### Для интерфейса (роль 5)

Готовые примеры всех видов подсветки — `docs/examples/highlight_examples.json`
(`python -m eval.make_ui_examples`): текст, ячейка, локатор Solar, график, скан, повёрнутая страница,
`needs_review`. У каждого есть `annotations` в формате streamlit-pdf-viewer (оранжевый — фрагмент,
красный — число, синий — область блока). Координаты повёрнутых страниц — в системе отображаемой страницы.

`core.ground.to_viewer(rect)` → `{page, x, y, width, height}` для `streamlit-pdf-viewer`.
Примеры: текст — D009 стр. 8 «+9.5 F1»; ячейка таблицы — D001 стр. 6 `p6_t1_r4c1` (.204);
график — D003 стр. 6 «Figure 6:» (`mode=visual`, `region` = рамка рисунка); скан — D002.

### Для замечаний (роль 4)

Ссылка на источник: `{publication_id, page, block_id, rects}` из результата `ground`.

## Эталон: `python -m eval.convert_gold --pack data/packs/rag --set dev --domain rag`

Пишет в `data/gold/<domain>/<set>/`: по JSONL на таблицу (поля как в CSV, пустое → `null`,
плюс `_key` и `_ground` — результат привязки), `articles.json` (страницы, sha256, сканы),
`report.md` и `problems.csv` (строки, которые не сопоставились, с причиной).

## Библиография: `core.bibliography.extract(pdf, parsed)`

Возвращает `doi`, `title`, `year`, `authors` и происхождение каждого поля (`*_source`); для пустых полей —
причина в `missing_reasons`.

| Поле | Источники по убыванию надёжности (`*_source`) |
|---|---|
| `doi` | `xmp` → `metadata` → `text` (первые страницы) / `ocr` (скан); `crossref_title` — только с `--online` |
| `title` | `metadata` (служебные строки вида «cm4c02530 1..10», «fenrg-2021-692059 1..7», слитный текст без пробелов отбрасываются) → `layout` (самый крупный кегль первой страницы) → `tesseract_layout` (скан: крупная строка Tesseract и её продолжение до строки авторов) → `docling` (блок `title`, без баннеров «RESEARCH ARTICLE \| …») |
| `year` | `published_line` → `xmp_publication_date` → `citation_line` → `doi` → `arxiv_stamp` (отметка arXiv на полях, у сканов — по Tesseract) → `arxiv_id` → `page1_max` |
| `authors` | `xmp` / `metadata` (порядок — как на первой странице, если фамилии совпадают) → `page1` (строки под заголовком до аффилиаций; имена в одном ряду — слева направо, перенос имени склеивается, значки аффилиаций OCR — граница имени) |

Формат авторов по домену разбора: Solar — «Фамилия И.О.» (`Shi Y.; Saidi W.A.; Del Canale E.`), RAG — полные
имена. `missing_reasons`: `doi_not_found_in_metadata_or_text`, `no_title_in_metadata_layout_or_ocr`,
`no_year_on_page1`, `no_author_lines_under_title`, `scan_without_tesseract`.
