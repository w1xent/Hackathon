# Интеграция ролей 2–4 — проверка ветки `integration` (2026-11-21)

## Ветки и SHA

| Ветка | SHA | Содержимое |
|---|---|---|
| `main` | `ebb6b7c` | база |
| `main-maksim` | `746c7f7` | роль 2: происхождение цитат, экспорт visual_only, подтверждение OCR |
| `fix-review-remark` | `5e0b240` (поверх `9d50722`) | роли 3–4 + исправления пяти ошибок аудита |
| **`integration`** | **`5dbfab2`** | `main` + `main-maksim` (PR #12, `252ad9c`) + `fix-review-remark` (PR #14) |

Конфликтов и маркеров слияния нет. PR в `main` не открыт.

## Окружение и команды

Windows 11, Python 3.13 (`D:\Projects\viniti-venv`), `HF_HOME=D:/Projects/hf-cache`.

```powershell
python -m pytest -q -rs
```

Проверка из сохранённых ответов (новых запросов к LLM нет: транспорт клиента заменён заглушкой,
промах кэша — ошибка; кэш записан с `LLM_MAX_TOKENS=5500`):

```powershell
$env:LLM_MAX_TOKENS="5500"; python -m eval.replay_offline solar data/packs/solar/dev --pdf D001 --cache-dir data/cache/llm/solar-dev --db data/runs/fix/integ-D001.sqlite --output data/out/integ-D001
```

```powershell
$env:LLM_MAX_TOKENS="5500"; python -m eval.replay_offline solar data/synthetic/solar --pdf S001 --pdf S002 --cache-dir data/cache/llm/synthetic --db data/runs/fix/integ-synth.sqlite --output data/out/integ-synth
```

```powershell
$env:LLM_MAX_TOKENS="5500"; python -m eval.replay_offline solar data/synthetic/solar_pce --pdf S003 --cache-dir data/cache/llm/synthetic --db data/runs/fix/integ-synthpce.sqlite --output data/out/integ-synthpce
```

Официальный чекер: `python tools/check_submission.py <папка CSV> <папка PDF>` из `data/packs/solar`.

**Новое извлечение LLM не выполнялось.** Все результаты ниже — повторная обработка сохранённых
ответов модели текущим кодом (grounding, постобработка, нормализация, валидация, SQLite, CSV).

## pytest

**590 passed, 4 skipped, 0 failed** (3 мин 52 с).

| Пропущенный тест | Причина |
|---|---|
| `test_role3_extract.py:260` | проверка RAG-схемы, которой нет в репозитории |
| `test_role3_extract.py:333`, `:337` | проверки на кэше dev включаются вручную |
| `test_role3_kie_smoke.py:10` | реальный вызов KIE расходует кредиты |

## Исправления пяти ошибок аудита

| № | Ошибка | Исправление | Регрессия |
|---|---|---|---|
| 1.1 | Перенос слоёв без доказательства | Слой переносится, только если каждый его источник явно относится к группе приборов («all devices», «each cell»); архитектура/тип/подложка — дополнительная проверка; переносится лишь подтверждённое, provenance — групповая фраза; иначе слой не создаётся, причина сохраняется | `tests/test_audit_fixes.py`, через `Extractor` и схему |
| 1.2 | Удаление результата со связью через измерение | Результаты не удаляются; `device_id` берётся из измерения, только если оно связано ровно с одним прибором; иначе пометка; причины постобработки сохраняются в SQLite как замечания `postprocess.*` (not_evaluable, в CSV не выгружаются) | полный путь Extractor → адаптер → SQLite → карточка → CSV |
| 1.3 | `21` совпадало с `21.5` при поиске ссылки | Сравнивается целое число (`21` ≠ `21.5`, `210`, `1.21e5`); цифры внутри метки не учитываются; эквивалент `21` = `21.0` только явным разбором | `cited_reference` + refine |
| 2.1 | Ложное противоречие при разной освещённости | Запись без измерения присоединяется, только если ни одно известное условие не расходится (освещённость — после приведения к mW/cm²); иначе not_evaluable `incomparable_conditions` / `ambiguous_match`; неизвестные условия — в `unverified_context` | 5 тестов, сценарий «21.5 / 22.2» сохраняется |
| 2.2 | `about 21.5%` → invalid | Словесный префикс отделяется пробелом (`join_approx`), признак приближённости сохраняется; работает без `core/refine.py` | 11 вариантов префиксов, `±`, единица в поле |

## Проверки п. 3.5 ТЗ

| Проверка | Где |
|---|---|
| LLM не передал цитату к рисунку | `test_core_integration.py::test_model_marks_wrong_block_and_figure_without_confirming_values` |
| LLM передал вымышленную цитату | `test_fragment_provenance.py` (роль 2) |
| Число подтверждено настоящим текстом | D001: значения с рисунков получили цитаты из текста (например, «VOC are 1,266, 1,278,») |
| Подтверждена только подпись рисунка | `test_visual_only_export.py`, `test_review_scenarios.py`; D001: 9 записей `visual_only` с подписью «FIGURE 5» |
| На скане нет подтверждения OCR | `test_ocr_divergence.py`, `test_ocr_fields_store.py` (роль 2) |
| Результат связан с прибором через измерение | `test_audit_fixes.py` |
| Похожие приборы без доказанной общей технологии | `test_audit_fixes.py` |
| Значения при разных условиях | `test_audit_fixes.py` |
| Приближённое значение и разброс | `test_audit_fixes.py`, `test_spread_normalization.py` |

## Офлайн-перепрогоны и чекер

| Набор | Чекер: ошибки / предупреждения / цитаты найдены | Нарушения |
|---|---|---|
| D001 | 0 / 0 / 59 из 59 | champion 13.66 % < mean 14.66 % (= эталонное I5); normalization.invalid для «about one time larger» |
| S001 | 0 / 1 / 31 из 31 (вместе с S002) | нет; предупреждение — `close to 24 mA/cm2` без прибора, сохранён по п. 1.2 с причиной `postprocess.unanchored_candidate` |
| S002 | см. S001 | PCE 25.0 vs 17.3; PCE 18.0 vs 17.3 (3.9 %); champion 18.0 < mean 19.0; противоречия 25.0/18.0 и 21.5/22.2 |
| S003 | 0 / 0 / 9 из 9 | PCE 25.0 vs 22.17 |

Источники D001: 49 verified, 9 visual_only, 10 needs_review. Подпись рисунка выгружается только
при `visual_only` и `checker_ok=true` (контракт роли 2), число ею не подтверждается.

## Слои D001 — пересчёт

**10 из 30** сопоставлено с эталоном (раньше 25 из 30 — за счёт необоснованного переноса).
Все 10 слоёв модель связала напрямую с двумя приборами (pristine и 0.001 M SrCl2) по разделу
методики (блоки p2_x3, p2_x5, p3_x3). Явного указания «для всех приборов» в статье нет, поэтому
на остальные пять приборов слои не перенесены; причина `postprocess.shared_stack_unconfirmed`
сохранена в SQLite для каждого. Сопоставление результатов не изменилось: 33/33 чисел.

## Требует согласования

- Адаптер сохраняет причины постобработки как замечания `postprocess.*` (п. 1.2) — с тимлидом и ролью 2.
- `device_id` подставляется из измерения при единственном приборе (п. 1.2).
- Все ветки синхронизированы с `origin`; `integration` = `origin/integration` = `5dbfab2`.
- GitHub Actions для `integration` не проверялись; отсутствие CI не означает готовности.
