# Solar dev после офлайн-проверки

Команды выполняются из корня проекта в PowerShell. Для офлайн-подготовки нужны официальный Solar-пакет, локальный Docling и зависимости проекта.

```powershell
python -m core.parse data/packs/solar/dev --domain solar --set dev
python -m eval.preflight_solar
python -m eval.refresh_solar_d001 --max-requests 0
```

Предпросмотр записывает размеры запросов, пропущенные блоки, списки частей и результаты фильтра в `data/reports/role3/solar/final_preflight`. План для статей без прежних записей рассчитан с пустым `prior`. Реальный состав предыдущих проходов может изменить число частей.

## D001

Офлайн-режим воспроизводит сохранённый GPT 6 Astra и проверяет связи и источники. Режим обновления запрашивает только этапы Publication/Material и Device/Layer. Каждый этап может разделиться на части. Укажите утверждённый общий бюджет из актуального предпросмотра. Старые ID подаются как подсказки только для тех же сущностей. Measurement и Result восстанавливаются из архива при совпадении идентифицирующих полей. При смене ID или его смысла сценарий сохраняет новые данные и останавливается для проверки связей.

`main` повысил версию текстового слоя до 5. Для этого эксперимента нужен сохранённый JSON D001 с версией 4, на которой получен архив. Храните его отдельно от обновляемого кэша парсера.

```powershell
$env:KIE_MODEL = 'gpt-6-astra'
python -m eval.refresh_solar_d001 --run --max-requests 4 --parsed data/reports/role3/solar/final_preflight/D001-paid-parse.json --output data/reports/role3/solar/final_preflight/D001-refresh.json
```

## D021

В первом прогоне запланируйте общий бюджет из офлайн-отчёта. При большем количестве частей повторите ту же команду только после проверки журнала. Та же конфигурация модели, лимитов и каталога кэша позволит использовать завершённые этапы.

```powershell
$preflight = Get-Content data/reports/role3/solar/final_preflight/solar_dev.json -Raw | ConvertFrom-Json
$budget = $preflight.articles.D021.estimated_requests
python -m eval.run_extraction --domain solar --parsed data/parsed/solar/dev/D021.json --provider kie --model gpt-6-astra --max-requests $budget --max-output-tokens 5500 --pass-max-tokens publication_materials=6144 --pass-max-tokens devices_layers=12288 --cache-dir data/cache/extract/solar-dev --output data/reports/dev/solar
```

При сверке ищите отдельные записи PCE 5,25% и 3,85%, их тип агрегации и связь с вариантом прибора. В таблице 4 часть ячеек захватывает соседнюю колонку. Сохраняйте статус источника, который вернул Grounder.

## Пакет Solar dev

Положительный бюджет разрешает платные запросы. Ноль восстанавливает кэш, записи `needs_review` требуют ручного решения. Ниже команда с безопасным исходным бюджетом.

```powershell
$preflight = Get-Content data/reports/role3/solar/final_preflight/solar_dev.json -Raw | ConvertFrom-Json
$parsed = @($preflight.statuses.included | ForEach-Object { "data/parsed/solar/dev/$_.json" })
$budget = 0
python -m eval.run_extraction --domain solar --parsed @parsed --provider kie --model gpt-6-astra --max-requests $budget --max-output-tokens 5500 --pass-max-tokens publication_materials=6144 --pass-max-tokens devices_layers=12288 --cache-dir data/cache/extract/solar-dev --output data/reports/dev/solar
```

Оценщик читает эталон после извлечения. Для сопоставления нескольких статей передайте список их JSON в `--records`. Для оценки архивного D001 используйте отчёт `D001-replay.json`. Показатель строгого совпадения учитывает связи, поля и подтверждение источника.
