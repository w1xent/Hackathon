"""Provider-independent generation with strict local Pydantic validation."""

from collections.abc import Callable
import json
import math
import os
from pathlib import Path
import re
from typing import TypeVar
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, ValidationError


KIE_BASE_URL = "https://api.kie.ai/openai/v1"
_PROJECT_ENV = Path(__file__).resolve().parents[1] / ".env"
Response = TypeVar("Response", bound=BaseModel)
Messages = list[dict[str, str]]


class LLMError(RuntimeError):
    """A failure with a stable code and a message safe to show to callers."""

    def __init__(self, code: str, message: str, *, status: int | None = None):
        super().__init__(message)
        self.code = code
        self.status = status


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


def _validate_answer(content: str | None, response_model: type[Response]) -> Response:
    if content is None or (isinstance(content, str) and not content.strip()):
        raise LLMError("empty_response", "No final response content was returned.")
    if not isinstance(content, str):
        raise LLMError("invalid_response", "Expected text in the final response.")
    # Qwen may send reasoning separately or as a leading, delimited block.
    answer = re.sub(r"\A\s*(?:<think>.*?</think>\s*)+", "", content, flags=re.DOTALL)
    if not answer.strip() or answer.lstrip().startswith("<think>"):
        raise LLMError("reasoning_only", "The response contains no complete final answer.")
    try:
        json.loads(answer, object_pairs_hook=_unique_keys, parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        raise LLMError("invalid_json", "The final answer is not a single valid JSON document.") from None
    try:
        return response_model.model_validate_json(answer, strict=True)
    except ValidationError as exc:
        # Pydantic's default message may contain raw inputs, including arbitrary text.
        codes = sorted({error["type"] for error in exc.errors(include_input=False)})
        raise LLMError("schema_validation", "JSON failed schema validation: " + ", ".join(codes)) from None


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


def _kie_client(model: str | None, timeout: float) -> "LLMClient":
    try:
        from dotenv import dotenv_values
    except ImportError:
        raise LLMError("missing_dependency", "Install python-dotenv to load KIE settings.") from None

    config = dotenv_values(_PROJECT_ENV, interpolate=False, encoding="utf-8-sig")

    def setting(name: str, default: str = "") -> str:
        return (os.environ.get(name, config.get(name)) or default).strip()

    key = setting("KIE_API_KEY")
    if not key:
        raise LLMError("missing_token", "Set KIE_API_KEY in .env or the process environment.")
    model = model or setting("KIE_MODEL")
    if not model:
        raise LLMError("configuration", "Set KIE_MODEL to a model ID supported by the endpoint.")
    mode = setting("KIE_API_MODE", "responses")
    structured = setting("KIE_STRUCTURED_OUTPUTS", "prompt")
    token_field = setting("KIE_CHAT_TOKEN_FIELD", "max_tokens")
    if mode not in {"responses", "chat_completions"}:
        raise LLMError("configuration", "KIE_API_MODE must be responses or chat_completions.")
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
    except ValueError:
        raise LLMError("configuration", "Check KIE_BASE_URL, LLM_TIMEOUT and LLM_MAX_TOKENS.") from None

    try:
        from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI
    except ImportError:
        raise LLMError("missing_dependency", "Install openai 2.x to use KIE.") from None
    client = OpenAI(api_key=key, base_url=base_url, timeout=timeout, max_retries=0)

    def generate(model: str, messages: Messages, schema: dict, options: GenerationOptions):
        if options.think is not None or options.seed is not None:
            raise LLMError("unsupported_option", "KIE thinking and seed are not configured.")
        params = {"model": model, "stream": False}
        # Reasoning models can reject sampling controls. Only send a non-default value.
        if options.temperature:
            params["temperature"] = options.temperature
        format_spec = {"name": "response", "schema": schema, "strict": True}
        if mode == "responses":
            call = client.responses.with_raw_response.create
            inputs = [
                {"role": message["role"], "content": [{"type": "input_text", "text": message["content"]}]}
                for message in messages
            ]
            params.update(input=inputs, max_output_tokens=options.max_tokens, store=False)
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
            body = call(**params).http_response.json()
        except APITimeoutError:
            raise LLMError("timeout", "The KIE request timed out.") from None
        except APIStatusError as exc:
            raise _kie_error(exc.body, exc.status_code) from None
        except APIConnectionError:
            raise LLMError("network_error", "Could not connect to KIE.") from None
        except ValueError:
            raise LLMError("invalid_response", "KIE returned an invalid JSON envelope.") from None
        return _kie_answer(body, mode)

    return LLMClient(model, generate, default_options=defaults)


class LLMClient:
    """Generate a validated Pydantic response through the chosen transport."""

    def __init__(self, model: str, transport: Transport, *, default_options: GenerationOptions | None = None):
        self.model = model
        self._transport = transport
        self._default_options = default_options or GenerationOptions()

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[Response],
        json_schema: dict | None = None,
        options: GenerationOptions | None = None,
    ) -> Response:
        schema = response_model.model_json_schema()
        if json_schema is not None and json_schema != schema:
            raise LLMError("configuration", "JSON Schema must match the Pydantic response model.")
        system = (
            f"{system_prompt}\n\nReturn only the final JSON document matching this schema. "
            f"Do not include markdown or reasoning.\n{json.dumps(schema, ensure_ascii=False)}"
        )
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user_prompt}]
        content = self._transport(self.model, messages, schema, options or self._default_options)
        return _validate_answer(content, response_model)


def create_client(
    provider: str = "mock",
    *,
    model: str | None = None,
    timeout: float = 30.0,
    mock_response: str | dict | None = None,
    mock_error: LLMError | None = None,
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
        return _kie_client(model, timeout)
    raise LLMError("unknown_provider", "Choose mock or kie.")
