# Установка и запуск: разбор PDF и привязка к источнику (роль 2)

## Окружение

Проверено: **Python 3.13.5**, Windows 11, CPU (без GPU). Точные версии — `constraints.txt`.

```bash
python -m venv <путь>/viniti-venv          # лучше вне папки, синхронизируемой облаком: torch весит ~1 ГБ
<путь>/viniti-venv/Scripts/activate        # Linux/macOS: source <путь>/viniti-venv/bin/activate
pip install -e ".[dev]" -c constraints.txt
```

**Модели Docling и RapidOCR** скачиваются с Hugging Face при первом запуске разбора (~0,5 ГБ) и дальше
берутся из кэша. Каталог кэша задаётся `HF_HOME` (по умолчанию — домашний каталог). После первой
загрузки конвейер работает полностью локально; чтобы это гарантировать, задайте `HF_HUB_OFFLINE=1`.

Сетевые обращения в коде роли 2 есть только у `core.bibliography --online` (Crossref) — это
необязательный режим, по умолчанию выключен.

### Tesseract: необязателен для запуска, обязателен для подтверждения цитат на сканах

**Конвейер работает и без Tesseract**: разбор, OCR сканов (RapidOCR через Docling), привязка, экспорт.
Но официальный чекер RAG проверяет цитаты на сканах **именно Tesseract** (`check_submission.py --ocr`:
300 dpi, `-l eng --psm 3`), поэтому:

- на странице-скане статус `verified` (и `visual_only`) ставится **только при положительном ответе
  Tesseract** (`tesseract_found = true`, `checker_ok = true`);
- Tesseract отклонил цитату — `needs_review`, причина `tesseract_mismatch`;
- **Tesseract не установлен или не дал результата — `needs_review`, причина `checker_unverified`**:
  отсутствие проверки не считается её прохождением. Без Tesseract доля `verified` на сканах падает почти до
  нуля — это ожидаемо и честно: подтвердить такие цитаты по правилам чекера нечем.

Что нашёл наш OCR и что подтвердил Tesseract, хранится раздельно: `rapidocr_found` и `tesseract_found`.
На текстовых PDF Tesseract не участвует (оба поля `null`). Проверено: Tesseract 5.4.0 (UB-Mannheim) — на 1 046 цитатах
сканов эталона RAG решение совпадает с чекером `--ocr` в 100 % случаев; без Tesseract до исправления было
31 ложное verified на сканах, после — 0.

```powershell
winget install -e --id UB-Mannheim.TesseractOCR      # Windows; Linux: apt install tesseract-ocr
```

Путь находится автоматически (PATH или `C:\Program Files\Tesseract-OCR\tesseract.exe`), иначе задайте
`TESSERACT_CMD`. Распознанный текст кэшируется в `data/cache/tesseract/`.

## Данные

Комплекты участников распаковываются в `data/packs/<домен>/` (каталог в `.gitignore`):

```
data/packs/rag/{dev,dev_gold,test,tools,submission_template,CHECKLIST.txt}
data/packs/solar/{dev,dev_gold,test,tools,submission_template}
```

Настройки комплекта — `domains/<домен>/pack.json` (профиль проверяющего скрипта).

## Команды

| Что | Команда | Результат |
|---|---|---|
| Разбор PDF (с кэшем) | `python -m core.parse data/packs/solar/test --domain solar --set test` | `data/parsed/solar/test/*.json` |
| Импорт эталона | `python -m eval.convert_gold --pack data/packs/rag --set dev --domain rag` | `data/gold/rag/dev/` + `report.md` |
| Привязка записей конвейера | `python -m core.batch in.jsonl out.jsonl --domain rag --set dev` | записи + `_ground` |
| Качество извлечения по эталону (найдено значений, точность, причины пропусков, сравнение с прошлым прогоном) | `python -m eval.quality_report --domain rag --db data/runs/x.sqlite --baseline-archives <архивы прошлого прогона>` | таблица по статьям, `--json` — полный отчёт |
| Значения с графиков (платно, KIE) | `python -m core.charts data/packs/rag/dev --domain rag --set dev --mode on` | кэш `data/cache/charts/`; в конвейере — `VINITI_CHARTS=cache` |
| Сверка с официальным чекером по записям | `python -m eval.checker_agreement <папка CSV> --domain rag --set dev --ocr --gold data/packs/rag/dev_gold` | ложные verified, полнота по эталону, разбивка по категориям источников |
| Оценка подбора цитат | `python -m eval.eval_quotes --domain solar` | таблица в консоли |
| Библиография | `python -m core.bibliography data/packs/solar/dev --domain solar --gold data/packs/solar/dev_gold/publications.csv` | сверка с эталоном |
| Примеры подсветки для UI | `python -m eval.make_ui_examples` | `docs/examples/highlight_examples.json` |
| Тесты (быстрые) | `pytest -m "not docling"` | ~1,5 мин |
| Все тесты | `pytest` | ~2 мин, включая повторный разбор Docling |

Тесты, которым нужны PDF или кэш разбора, пропускаются, если данных нет.

### Боевой прогон через KIE (рекомендуемый режим)

Лучший режим включён по умолчанию: `cli.py`, запущенный как программа (вручную, скриптом или из интерфейса), задаёт недостающие переменные из `core/defaults.py` (таблица ниже). Любую можно переопределить в окружении; `VINITI_DEFAULTS=off` — все флаги выключены, как раньше.

```bash
VINITI_PYTHON=D:/Projects/viniti-venv/Scripts/python.exe scripts/run_round.sh final2 solar:D021 rag:D002
```

Статьи идут параллельно (`MAXJ`, по умолчанию 4), у каждой своя БД и отчёт в `data/runs/<имя>/`; `run_info.txt` —
время, коммит и режим. По умолчанию — режим «C» из финала (`docs/verification/summary_2026-11-22.md`: 89 % найденного,
≈ 10 мин на статью):

| Переменная | По умолчанию | Что делает |
|---|---|---|
| `VINITI_PART_WORKERS` | 4 | части одного этапа отправляются модели одновременно (1 — по очереди) |
| `KIE_NO_THINK_STAGES` | `publication_materials,publication_datasets_tasks,configurations` | этапы без рассуждений модели (пусто — рассуждения везде) |
| `VINITI_RECALL` | 1 | результаты из непокрытых ячеек таблиц и проход добора пропущенных чисел |
| `VINITI_TOLERANT` | 1 | сбой части или этапа не останавливает статью |
| `VINITI_CHARTS` | on | чтение значений с графиков (кэш `data/cache/charts/`) |
| `VINITI_PRESUME_SCOPE` | 1 | статья, отправленная фильтром на ручную проверку только из-за признаков `presumed` (Solar: «изготовлен прибор», «однопереходный»), принимается с явной причиной; без этого на dev Solar 10 из 19 статей в теме не попадали в выгрузку |
| `VINITI_CHART_COMPLETE` | 1 | второй проход «дочитать» для плотных рисунков RAG (≥ 20 значений) |
| `MAXJ`, `SET`, `REVIEWS` | 4, dev, — | процессов одновременно; набор; JSON ручных решений об отборе (`cli --reviews`) |

Итог по эталону: `python -m eval.quality_report --domain solar --db data/runs/<имя>/solar_D021.sqlite`.

**Порядок для нового набора:** `core.parse` → (для dev) `eval.convert_gold` → `core.batch` на записях роли 3.

Время разбора на CPU: ~1 с/стр. для текстовых PDF, ~6 с/стр. со сканами (OCR). Solar test (90 PDF,
1000 стр.) — ~15 мин.

### Режим OCR и кэш разбора

`--ocr auto` (по умолчанию) распознаёт страницы без текстового слоя **и** с подозрительным слоем
(`pages[].text_quality.status`): `garbled` — более 10 % испорченных символов (U+FFFD, управляющие, частная зона
Unicode); `image_little_text` — картинка на большей части страницы при менее чем 200 символах текста.
`--ocr on` — все страницы, `--ocr off` — ни одной. Кэш годен, только если совпадает режим OCR (`ocr_mode`) и все
страницы, которым сейчас нужен OCR, в нём распознаны; иначе PDF разбирается заново (смена режима не берёт старый
результат). На страницах с текстовым слоем основой остаётся слой PDF; OCR-слова — запасной путь привязки.

Повторный разбор и пакетная привязка используют кэш только при совпадении SHA‑256 с текущим PDF.
Если файл изменился во время разбора, попытка завершается ошибкой без записи нового кэша.
При воспроизведении `dev_gold` без подходящего кэша используется упрощённая проверка по тексту текущего PDF.

### Официальный чекер RAG — только с OCR

Без `--ocr` чекер RAG не читает страницы-сканы, и **все** цитаты на них остаются неподтверждёнными — это не
ошибка привязки. Для сравнимых цифр запускайте `check_submission.py … --ocr --tesseract "<путь к tesseract>"`
или `eval.checker_agreement … --ocr` (Tesseract — см. выше). Стык с ядром и интерфейсом — `docs/pdf_contract.md`.

## Python API

```python
from core.batch import Grounder
gr = Grounder("rag", "dev")                     # пути по умолчанию: data/packs, data/parsed
rec = gr.ground_record({"publication_id": "D001", "source_page": 6, "raw_value": ".204",
                        "source_block_ids": "p6_t1_r4c1", "source_fragment": ""})
rec["_ground"]["status"], rec["_ground"]["fragment"], rec["_ground"]["rects"]
```

Контракт форматов — `docs/pdf_contract.md`.
