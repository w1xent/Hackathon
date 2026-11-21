# Настройка kie.ai для извлечения данных

Запускайте команды из корня проекта. Нужен Python 3.11 или новее. Если команда `python` недоступна, используйте команду вашего интерпретатора, например `py -3.11`.

## Установка и ключ

```powershell
python -m pip install 'openai>=2,<3' 'python-dotenv>=1,<2' 'pydantic>=2.9,<3' 'PyYAML>=6,<7'
if (-not (Test-Path -LiteralPath .env)) { Copy-Item -LiteralPath .env.example -Destination .env }
notepad .env
```

Создайте ключ в панели kie.ai и вставьте его в `KIE_API_KEY=` в локальном `.env`. Git игнорирует этот файл. Если переменная уже задана в PowerShell, она имеет приоритет над `.env`. Клиент перечитывает настройки при каждом `create_client("kie")`. [Панель API-ключей](https://kie.ai/api-key) · [Начало работы с KIE](https://docs.kie.ai/getting-started)

## Проверка ключа и выбор модели

Команда обращается к списку моделей без запроса на генерацию. Она выводит только ID моделей.

```powershell
$kieKey = python -c 'import os; from dotenv import dotenv_values; print(os.getenv("KIE_API_KEY", dotenv_values(".env", interpolate=False, encoding="utf-8-sig").get("KIE_API_KEY") or ""))'
if (-not $kieKey) { throw 'Заполните KIE_API_KEY в .env' }
try {
    $catalog = Invoke-RestMethod -Method Get -Uri 'https://api.kie.ai/openai/v1/models' -Headers @{ Authorization = "Bearer $kieKey" }
    if ($catalog.error -or ($catalog.code -and $catalog.code -ne 200)) { throw 'KIE отклонил запрос списка моделей' }
    if ($catalog.models) { $catalog.models | Select-Object -ExpandProperty slug }
    else { $catalog.data | Select-Object -ExpandProperty id }
} finally {
    Remove-Variable kieKey
}
```

Используйте документированный ID и маршрут модели. Каталог для агентов может не включать модели Market со статусом chat only. Для проверки доступности такой модели понадобится явный smoke-тест на синтетическом тексте. [Каталог Responses](https://docs.kie.ai/ai-agent/codex-cli#list-available-models) · [Документация DeepSeek V4.1 Flash](https://docs.kie.ai/market/deepseek-v4-1-flash)

| `KIE_API_MODE` | `KIE_BASE_URL` | Пример из документации |
|---|---|---|
| `responses` | `https://api.kie.ai/openai/v1` | `deepseek-v4-1-flash` |
| `responses` | `https://api.kie.ai/codex/v1` | `gpt-6-astra`, `gpt-6-1-sol` |
| `chat_completions` | `https://api.kie.ai/gpt-5-2/v1` | GPT 5.2, маршрут привязан к модели |
| `chat_completions` | `https://api.kie.ai/gemini-3.1-pro/v1` | Gemini 3.1 Pro, маршрут привязан к модели |

SDK дописывает `/responses` или `/chat/completions`. Используйте только доверенный HTTPS-адрес: туда отправляется ключ. [GPT 5.5](https://docs.kie.ai/market/chat/gpt-5-5) · [GPT 6.2 Sol](https://docs.kie.ai/market/chat/gpt-6-2-sol) · [GPT 5.2](https://docs.kie.ai/market/chat/gpt-5-2) · [Gemini 3.1 Pro](https://docs.kie.ai/30442144e0)

`LLM_TIMEOUT` задаёт таймаут в секундах. `LLM_MAX_TOKENS` задаёт лимит выходных токенов по умолчанию. Явный `GenerationOptions` заменяет этот набор параметров. Для Chat при необходимости укажите `KIE_CHAT_TOKEN_FIELD=max_completion_tokens`, если модель ожидает это имя вместо `max_tokens`.

Для новых прогонов в `.env.example` выбран DeepSeek V4.1 Flash. Клиент отправляет `reasoning.effort=low`. Модель игнорирует `max_output_tokens` и `temperature`, поэтому клиент опускает их. Параметр `--max-requests` по-прежнему ограничивает число вызовов. [Параметры DeepSeek V4.1 Flash](https://kie.ai/deepseek-v4-1-flash)

Оставьте `KIE_STRUCTURED_OUTPUTS=prompt`, пока для конкретного маршрута и модели не подтверждена поддержка строгой схемы. В этом режиме схема передаётся в промпте, а ответ проверяется через Pydantic. При подтверждённой поддержке можно задать `KIE_STRUCTURED_OUTPUTS=json_schema`. В обоих случаях схема должна соответствовать Pydantic-модели. Провайдер может отклонить отдельные конструкции JSON Schema, включая необязательные свойства в строгом режиме.

## Вызов из проекта

Пример ниже выполняет генерацию и может списать кредиты. Он использует синтетический текст.

```python
from core.llm import create_client
from core.models import DomainModels

solar = DomainModels("solar")
result = create_client("kie").generate(
    system_prompt="Extract PCE. Use publication_id SYNTHETIC and result_id R1. Keep raw_value a string.",
    user_prompt="The synthetic solar cell achieved a power conversion efficiency of 22.4%.",
    response_model=solar.models["Result"],
)
```

Обрабатывайте `LLMError.code` для диагностики. Например, `missing_token` означает отсутствие ключа, `billing_required` — отсутствие доступного баланса, `model_unavailable` — модель или маршрут недоступны, `schema_validation` — ошибка схемы или формы результата. SDK не повторяет запросы автоматически.

## Тесты

Офлайн-тесты запускаются без ключа.

```powershell
python -m unittest discover -s tests -p test_role3_kie.py -v
```

Smoke-тест выполняет один реальный запрос на синтетическом тексте и может списать кредиты. Для запуска явно включите его после проверки списка моделей и баланса.

```powershell
$env:RUN_KIE_SMOKE = '1'
try {
    python -m unittest discover -s tests -p test_role3_kie_smoke.py -v
} finally {
    Remove-Item Env:RUN_KIE_SMOKE
}
```
