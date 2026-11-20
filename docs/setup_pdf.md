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

### Tesseract (необязательно, для проверки цитат на сканах RAG)

Основное распознавание сканов — RapidOCR через Docling. Tesseract используется как дополнительная
проверка: тем же способом, что `tools/check_submission.py --ocr` (300 dpi, `-l eng --psm 3`).
Без него на страницах-сканах `checker_ok = None`. Проверено: Tesseract 5.4.0 (UB-Mannheim), на 1 046 цитатах сканов эталона RAG решение совпадает с чекером `--ocr` в 100 % случаев.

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
| Сверка с официальным чекером по записям | `python -m eval.checker_agreement <папка CSV> --domain rag --set dev --ocr --gold data/packs/rag/dev_gold` | ложные verified, полнота по эталону, разбивка по категориям источников |
| Оценка подбора цитат | `python -m eval.eval_quotes --domain solar` | таблица в консоли |
| Библиография | `python -m core.bibliography data/packs/solar/dev --domain solar --gold data/packs/solar/dev_gold/publications.csv` | сверка с эталоном |
| Примеры подсветки для UI | `python -m eval.make_ui_examples` | `docs/examples/highlight_examples.json` |
| Тесты (быстрые) | `pytest -m "not docling"` | ~1,5 мин |
| Все тесты | `pytest` | ~2 мин, включая повторный разбор Docling |

Тесты, которым нужны PDF или кэш разбора, пропускаются, если данных нет.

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

### Официальный чекер RAG — только с OCR

Без `--ocr` чекер RAG не читает страницы-сканы, и **все** цитаты на них остаются неподтверждёнными — это не
ошибка привязки. Для сравнимых цифр запускайте `check_submission.py … --ocr --tesseract "<путь к tesseract>"`
или `eval.checker_agreement … --ocr` (Tesseract — см. выше). Стык с ядром и интерфейсом — `docs/integration_role2.md`.

## Python API

```python
from core.batch import Grounder
gr = Grounder("rag", "dev")                     # пути по умолчанию: data/packs, data/parsed
rec = gr.ground_record({"publication_id": "D001", "source_page": 6, "raw_value": ".204",
                        "source_block_ids": "p6_t1_r4c1", "source_fragment": ""})
rec["_ground"]["status"], rec["_ground"]["fragment"], rec["_ground"]["rects"]
```

Контракт форматов — `docs/pdf_contract.md`.
