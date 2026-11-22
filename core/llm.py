"""Provider-independent generation with strict local Pydantic validation."""

from collections.abc import Callable
import json
import threading
import math
import os
from pathlib import Path
import re
from typing import TypeVar
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, ValidationError


KIE_BASE_URL = "https://api.kie.ai/openai/v1"
_DEEPSEEK_FLASH = "deepseek-v4-1-flash"
_PROJECT_ENV = Path(__file__).resolve().parents[1] / ".env"
Response = TypeVar("Response", bound=BaseModel)
Messages = list[dict[str, str]]


class LLMError(RuntimeError):
    """A failure with a stable code and a message safe to show to callers."""

    def __init__(self, code: str, message: str, *, status: int | None = None, issues: list[dict] | None = None):
        super().__init__(message)
        self.code = code
        self.status = status
        self.issues = issues or []
        self.raw_response: str | None = None


class GenerationOptions(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    temperature: float = Field(default=0.0, ge=0, le=2)
    max_tokens: int = Field(default=512, gt=0)
    think: bool | None = None
    seed: int | None = None


Transport = Callable[[str, Messages, dict, GenerationOptions], str | None]


def _unique_keys(pairs: list[tuple[str, object]]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return result


def _reject_constant(_value: str) -> None:
    raise ValueError("Non-standard JSON constant")


def _safe_label(value: object) -> str | int | None:
    if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_ .()/+–—−-]{0,63}", value):
        # Keep enum-like labels, while hiding long credential-like segments.
        if not re.search(r"[A-Za-z0-9]{20,}|^(?:sk[-_]|hf_|bearer )", value, re.I):
            return value
    if value is None or type(value) is int:
        return value
    return "[redacted]"


def _validation_issues(error: ValidationError, payload: object) -> list[dict]:
    issues = []
    for entry in error.errors(include_url=False):
        location = entry["loc"]
        row = payload
        record_id = None
        entity = location[0] if location and isinstance(location[0], str) else ""
        for part in location:
            if isinstance(row, dict):
                row = row.get(part)
            elif isinstance(row, list) and isinstance(part, int) and 0 <= part < len(row):
                row = row[part]
                if isinstance(row, dict):
                    record_id = _safe_label(row.get(f"{entity.lower()}_id"))
            else:
                break
        issue = {
            "path": [part if isinstance(part, int) or (
                entry["type"] != "extra_forbidden" and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", part)
            ) else "[redacted]" for part in location],
            "type": entry["type"], "record_id": record_id,
        }
        if entry["type"] == "literal_error":
            issue["received"] = _safe_label(entry.get("input"))
            issue["expected"] = entry.get("ctx", {}).get("expected")
        elif entry["type"] != "missing":
            issue["received_type"] = type(entry.get("input")).__name__
        issues.append(issue)
    return issues


def validate_answer(content: str | None, response_model: type[Response]) -> Response:
    """Validate a saved or freshly generated response without contacting a provider."""
    if content is None or (isinstance(content, str) and not content.strip()):
        raise LLMError("empty_response", "No final response content was returned.")
    if not isinstance(content, str):
        raise LLMError("invalid_response", "Expected text in the final response.")
    # Qwen may send reasoning separately or as a leading, delimited block.
    answer = re.sub(r"\A\s*(?:<think>.*?</think>\s*)+", "", content, flags=re.DOTALL)
    if not answer.strip() or answer.lstrip().startswith("<think>"):
        raise LLMError("reasoning_only", "The response contains no complete final answer.")
    # Some gateways leak the synthetic final-channel delimiter after valid JSON.
    # Remove only that delimiter; strict parsing still rejects extra content.
    answer = answer.strip()
    if answer.endswith("</final>"):
        answer = answer.removesuffix("</final>").rstrip().removeprefix("<final>").strip()
    try:
        payload = json.loads(answer, object_pairs_hook=_unique_keys, parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        raise LLMError("invalid_json", "The final answer is not a single valid JSON document.") from None
    try:
        return response_model.model_validate_json(answer, strict=True)
    except ValidationError as exc:
        errors = exc.errors(include_input=False)
        # Терпимый режим (VINITI_TOLERANT=1): лишние поля, добавленные моделью, отбрасываются, остальное проверяется строго.
        if os.environ.get("VINITI_TOLERANT") == "1" and errors and all(e["type"] == "extra_forbidden" for e in errors):
            for error in errors:
                node = payload
                for part in error["loc"][:-1]:
                    node = node[part]
                if isinstance(node, dict):
                    node.pop(error["loc"][-1], None)
            try:
                return response_model.model_validate_json(json.dumps(payload, ensure_ascii=False), strict=True)
            except ValidationError as retry:
                exc = retry
        # Pydantic's default message may contain raw inputs, including arbitrary text.
        codes = sorted({error["type"] for error in exc.errors(include_input=False)})
        raise LLMError("schema_validation", "JSON failed schema validation: " + ", ".join(codes),
                       issues=_validation_issues(exc, payload)) from None


def _http_error(status: int) -> LLMError:
    errors = {
        401: ("authorization", "The inference service rejected authentication."),
        402: ("billing_required", "The inference service requires credits or payment."),
        403: ("authorization", "The inference service denied access."),
        404: ("model_unavailable", "The endpoint or requested model was not found."),
        408: ("timeout", "The inference service timed out."),
        429: ("rate_limit", "The inference service rejected the request due to a quota or rate limit."),
        503: ("service_unavailable", "The inference service is unavailable."),
        504: ("timeout", "The inference gateway timed out."),
    }
    code, message = errors.get(status, ("http_error", "The inference service rejected the request."))
    return LLMError(code, message, status=status)


def _kie_error(payload: object, status: int | None = None) -> LLMError | None:
    body = payload if isinstance(payload, dict) else {}
    error = body.get("error")
    details = error if isinstance(error, dict) else {}
    code = details.get("code") or body.get("code")
    try:
        reported_status = int(str(code))
    except ValueError:
        reported_status = None
    if status is None and not error and code in (None, 0, 200, "0", "200"):
        return None
    status = reported_status if reported_status and 400 <= reported_status <= 599 else status
    hint = " ".join(str(value) for value in (
        code, details.get("type"), details.get("param"), details.get("message"),
        body.get("type"), body.get("param"), body.get("msg"), body.get("message"),
        error if isinstance(error, str) else None,
    ) if value is not None).lower().replace("_", " ").replace("-", " ")
    for result, markers in (
        ("billing_required", ("insufficient balance", "insufficient credit", "insufficient quota",
                              "not enough credit", "balance is insufficient", "payment required")),
        ("authorization", ("unauthorized", "authentication failed", "invalid api key")),
        ("rate_limit", ("rate limit", "too many requests")),
        ("timeout", ("timed out", "timeout")),
        ("model_unavailable", ("model not found", "model does not exist", "model unavailable",
                               "unknown model", "unsupported model", "invalid model")),
        ("schema_validation", ("json schema", "response format", "text.format", "invalid schema")),
    ):
        if any(marker in hint for marker in markers):
            return LLMError(result, f"KIE rejected the request ({result}).", status=status)
    if status is not None:
        if 500 <= status < 600 and status != 504:
            return LLMError("service_unavailable", "KIE returned a server error.", status=status)
        return _http_error(status)
    return LLMError("provider_error", "KIE returned an error in the response body.")


def _kie_answer(body: object, mode: str) -> str | None:
    if not isinstance(body, dict):
        raise LLMError("invalid_response", "Expected an object from KIE.")
    error = _kie_error(body)
    if error:
        raise error
    try:
        if mode == "chat_completions":
            choice = body["choices"][0]
            if choice.get("finish_reason") == "length":
                raise LLMError("output_limit", "KIE reached the configured output token limit.")
            if choice.get("finish_reason") == "content_filter" or choice["message"].get("refusal"):
                raise LLMError("refusal", "KIE declined to generate a final answer.")
            return choice["message"].get("content")

        if body.get("status") == "incomplete":
            if (body.get("incomplete_details") or {}).get("reason") == "max_output_tokens":
                raise LLMError("output_limit", "KIE reached the configured output token limit.")
            raise LLMError("invalid_response", "KIE returned an incomplete response.")
        if body.get("status") != "completed":
            raise LLMError("invalid_response", "KIE did not return a completed response.")
        texts = []
        for item in body["output"]:
            if item["type"] != "message":
                continue
            for part in item["content"]:
                if part["type"] == "refusal":
                    raise LLMError("refusal", "KIE declined to generate a final answer.")
                if part["type"] == "output_text":
                    texts.append(part["text"])
        return "".join(texts)
    except (KeyError, IndexError, TypeError, AttributeError):
        raise LLMError("invalid_response", "Unexpected KIE response envelope.") from None


_FINAL_STREAM_EVENTS = {"response.completed", "response.incomplete", "response.failed"}


def _collect_kie_stream(lines) -> dict:
    """Собрать ответ Responses API из потока SSE: финальное событие несёт тот же объект, что обычный ответ
    (`output`, `status`, `usage`), а KIE кладёт `credits_consumed` в само событие. Поток нужен потому, что
    шлюз KIE обрывает запрос без ответа на ≈125 с (HTTP 524), а при потоке данные идут сразу."""
    body = None
    for line in lines:
        if isinstance(line, bytes):
            line = line.decode("utf-8", errors="replace")
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if not data or data == "[DONE]":
            continue
        try:
            event = json.loads(data)
        except ValueError:
            continue
        kind = event.get("type")
        if kind in _FINAL_STREAM_EVENTS and isinstance(event.get("response"), dict):
            body = dict(event["response"])
            if isinstance(event.get("credits_consumed"), (int, float)):
                body["credits_consumed"] = event["credits_consumed"]
        elif kind == "error" or ("code" in event and "msg" in event):
            body = {"error": event.get("error") or event} if kind == "error" else event
    if body is None:
        raise LLMError("invalid_response", "KIE stream ended without a final response.")
    return body


def _kie_client(model: str | None, timeout: float, *, offline=False) -> "LLMClient":
    try:
        from dotenv import dotenv_values
    except ImportError:
        raise LLMError("missing_dependency", "Install python-dotenv to load KIE settings.") from None

    config = dotenv_values(os.environ.get("VINITI_ENV_FILE") or _PROJECT_ENV,
                           interpolate=False, encoding="utf-8-sig")

    def setting(name: str, default: str = "") -> str:
        return (os.environ.get(name, config.get(name)) or default).strip()

    key = setting("KIE_API_KEY")
    if not key and not offline:
        raise LLMError("missing_token", "Set KIE_API_KEY in .env or the process environment.")
    model = model or setting("KIE_MODEL")
    if not model:
        raise LLMError("configuration", "Set KIE_MODEL to a model ID supported by the endpoint.")
    mode = setting("KIE_API_MODE", "responses")
    structured = setting("KIE_STRUCTURED_OUTPUTS", "prompt")
    token_field = setting("KIE_CHAT_TOKEN_FIELD", "max_tokens")
    if mode not in {"responses", "chat_completions"}:
        raise LLMError("configuration", "KIE_API_MODE must be responses or chat_completions.")
    deepseek_flash = model == _DEEPSEEK_FLASH
    if deepseek_flash and mode != "responses":
        raise LLMError("configuration", "DeepSeek V4.1 Flash on KIE requires the Responses API.")
    if structured not in {"prompt", "json_schema"}:
        raise LLMError("configuration", "KIE_STRUCTURED_OUTPUTS must be prompt or json_schema.")
    if token_field not in {"max_tokens", "max_completion_tokens"}:
        raise LLMError("configuration", "Invalid KIE_CHAT_TOKEN_FIELD.")

    base_url = setting("KIE_BASE_URL", KIE_BASE_URL).rstrip("/")
    try:
        endpoint = urlsplit(base_url)
        if (endpoint.scheme != "https" or not endpoint.hostname or endpoint.username is not None
                or endpoint.query or endpoint.fragment
                or endpoint.path.endswith(("/models", "/responses", "/chat/completions"))):
            raise ValueError
        timeout = float(setting("LLM_TIMEOUT", str(timeout)))
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError
        defaults = GenerationOptions(max_tokens=int(setting("LLM_MAX_TOKENS", "512")))
        if model == _DEEPSEEK_FLASH and setting("KIE_REASONING", "low").lower() == "none":
            defaults = defaults.model_copy(update={"think": False})  # reasoning.effort=none: быстрее и дешевле
    except ValueError:
        raise LLMError("configuration", "Check KIE_BASE_URL, LLM_TIMEOUT and LLM_MAX_TOKENS.") from None

    if offline:
        def refuses_network(*_args):
            raise LLMError("offline_cache_miss", "No cached response is available. No request was sent.")
        return LLMClient(model, refuses_network, default_options=defaults)

    try:
        import httpx
        from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI
    except ImportError:
        raise LLMError("missing_dependency", "Install openai 2.x to use KIE.") from None
    client = OpenAI(api_key=key, base_url=base_url, timeout=timeout, max_retries=0)
    # Поток (по умолчанию для Responses API): без него шлюз KIE обрывает долгие ответы на ≈125 с (HTTP 524).
    stream = mode == "responses" and setting("KIE_STREAM", "1") != "0"

    def generate(model: str, messages: Messages, schema: dict, options: GenerationOptions):
        if options.seed is not None or (options.think is not None and not deepseek_flash):
            raise LLMError("unsupported_option", "KIE thinking and seed are not configured.")
        params = {"model": model, "stream": stream}
        # Reasoning models can reject sampling controls. Only send a non-default value.
        if options.temperature and not deepseek_flash:
            params["temperature"] = options.temperature
        format_spec = {"name": "response", "schema": schema, "strict": True}
        if mode == "responses":
            call = client.responses.with_raw_response.create
            inputs = [
                {"role": message["role"], "content": [{"type": "input_text", "text": message["content"]}]}
                for message in messages
            ]
            params["input"] = inputs
            if deepseek_flash:
                # KIE does not enforce max_output_tokens for this model.
                params["reasoning"] = {"effort": "none" if options.think is False else "low"}
            else:
                params.update(max_output_tokens=options.max_tokens, store=False)
            if structured == "json_schema":
                params["text"] = {"format": {"type": "json_schema", **format_spec}}
        else:
            call = client.chat.completions.with_raw_response.create
            params.update(messages=messages)
            params[token_field] = options.max_tokens
            if structured == "json_schema":
                params["response_format"] = {"type": "json_schema", "json_schema": format_spec}
        try:
            # Inspect the raw envelope before the SDK coerces it into a success model.
            raw = call(**params).http_response
            try:
                if stream and "text/event-stream" in raw.headers.get("content-type", ""):
                    body = _collect_kie_stream(raw.iter_lines())
                else:
                    # A streaming request can still receive a plain JSON envelope.
                    raw.read()
                    body = raw.json()
            finally:
                raw.close()
        except APITimeoutError:
            raise LLMError("timeout", "The KIE request timed out.") from None
        except httpx.TimeoutException:
            raise LLMError("timeout", "The KIE stream timed out.") from None
        except httpx.HTTPError:
            raise LLMError("network_error", "The KIE stream was interrupted.") from None
        except APIStatusError as exc:
            raise _kie_error(exc.body, exc.status_code) from None
        except APIConnectionError:
            raise LLMError("network_error", "Could not connect to KIE.") from None
        except ValueError:
            raise LLMError("invalid_response", "KIE returned an invalid JSON envelope.") from None
        if isinstance(body, dict):
            usage = body.get("usage")
            if isinstance(usage, dict):
                client_wrapper.last_usage.update({
                    name: usage[name] for name in ("input_tokens", "output_tokens", "total_tokens",
                                                   "prompt_tokens", "completion_tokens")
                    if isinstance(usage.get(name), int)
                })
                for field in ("output_tokens_details", "completion_tokens_details"):
                    details = usage.get(field)
                    if isinstance(details, dict) and type(details.get("reasoning_tokens")) is int:
                        client_wrapper.last_usage["reasoning_tokens"] = details["reasoning_tokens"]
                        break
            if isinstance(body.get("credits_consumed"), (int, float)):
                client_wrapper.last_usage["credits_consumed"] = body["credits_consumed"]
        try:
            content = _kie_answer(body, mode)
        except LLMError as exc:
            if exc.code == "output_limit" and isinstance(body, dict):
                if mode == "chat_completions":
                    message = body["choices"][0].get("message") or {}
                    truncated = message.get("content")
                else:
                    truncated = "".join(part["text"] for item in body.get("output", [])
                                        if item.get("type") == "message" for part in item.get("content", [])
                                        if part.get("type") == "output_text" and isinstance(part.get("text"), str))
                if isinstance(truncated, str) and not truncated.lstrip().startswith("<think>"):
                    exc.raw_response = truncated.replace(key, "[redacted]")
            raise
        return content.replace(key, "[redacted]") if isinstance(content, str) else content

    client_wrapper = LLMClient(model, generate, default_options=defaults)
    return client_wrapper


class LLMClient:
    """Generate a validated Pydantic response through the chosen transport."""

    def __init__(self, model: str, transport: Transport, *, default_options: GenerationOptions | None = None):
        self.model = model
        self._transport = transport
        self._default_options = default_options or GenerationOptions()
        self._usage = threading.local()  # расход последнего запроса — свой у каждого потока (параллельные части)

    @property
    def last_usage(self) -> dict[str, int | float]:
        usage = getattr(self._usage, "value", None)
        if usage is None:
            usage = self._usage.value = {}
        return usage

    @last_usage.setter
    def last_usage(self, value: dict[str, int | float]) -> None:
        self._usage.value = value

    def generation_options(self, options: GenerationOptions | None = None) -> GenerationOptions:
        """Resolve the effective options for a request, including provider defaults."""
        return options if options is not None else self._default_options

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[Response],
        json_schema: dict | None = None,
        options: GenerationOptions | None = None,
        on_response: Callable[[str, dict], None] | None = None,
    ) -> Response:
        schema = response_model.model_json_schema()
        if json_schema is not None and json_schema != schema:
            raise LLMError("configuration", "JSON Schema must match the Pydantic response model.")
        system = (
            f"{system_prompt}\n\nReturn only the final JSON document matching this schema. "
            f"Do not include markdown or reasoning.\n{json.dumps(schema, ensure_ascii=False)}"
        )
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user_prompt}]
        self.last_usage.clear()
        content = self._transport(self.model, messages, schema, self.generation_options(options))
        if on_response is not None and isinstance(content, str):
            final_text = re.sub(r"\A\s*(?:<think>.*?</think>\s*)+", "", content, flags=re.DOTALL)
            if not final_text.lstrip().startswith("<think>"):
                on_response(final_text, self.last_usage.copy())
        try:
            return validate_answer(content, response_model)
        except LLMError as exc:
            if isinstance(content, str):
                # Keep only the final model text for optional local replay.
                exc.raw_response = re.sub(r"\A\s*(?:<think>.*?</think>\s*)+", "", content, flags=re.DOTALL)
                if exc.raw_response.lstrip().startswith("<think>"):
                    exc.raw_response = None
            raise


def create_client(
    provider: str = "mock",
    *,
    model: str | None = None,
    timeout: float = 30.0,
    mock_response: str | dict | None = None,
    mock_error: LLMError | None = None,
    offline: bool = False,
) -> LLMClient:
    """Create a client without model downloads or implicit provider selection."""
    if not math.isfinite(timeout) or timeout <= 0:
        raise LLMError("configuration", "Timeout must be a finite positive number.")
    if provider == "mock":
        try:
            answer = (
                json.dumps(mock_response, allow_nan=False)
                if isinstance(mock_response, dict)
                else mock_response
            )
        except (TypeError, ValueError):
            raise LLMError("configuration", "The mock response object must be JSON serializable.") from None

        def generate(_model, _messages, _schema, _options):
            if mock_error is not None:
                raise LLMError(mock_error.code, str(mock_error), status=mock_error.status)
            return answer

        return LLMClient(model or "mock", generate)
    if provider == "kie":
        return _kie_client(model, timeout, offline=offline)
    raise LLMError("unknown_provider", "Choose mock or kie.")
