"""Provider-independent generation with strict local Pydantic validation."""

from collections.abc import Callable
from http.client import HTTPConnection, HTTPException, HTTPSConnection
import json
import math
import os
import re
from typing import Literal, TypeVar
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, ValidationError


HF_MODEL = "Qwen/Qwen3-8B"
OLLAMA_MODEL = "qwen3:8b"
Response = TypeVar("Response", bound=BaseModel)
Messages = list[dict[str, str]]
ResponseMode = Literal["prompt", "json_object", "json_schema"]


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


def _huggingface_transport(
    provider: str, token: str, timeout: float, mode: ResponseMode
) -> Transport:
    try:
        from huggingface_hub import InferenceClient
        from huggingface_hub.errors import HfHubHTTPError, InferenceTimeoutError
        from httpx import RequestError, TimeoutException
    except ImportError:
        raise LLMError("missing_dependency", "Install huggingface_hub 1.x for Hugging Face.") from None

    client = InferenceClient(provider=provider, token=token, timeout=timeout)

    def generate(model: str, messages: Messages, schema: dict, options: GenerationOptions):
        if options.think is not None:
            raise LLMError("unsupported_option", "Thinking control is not configured for this HF backend.")
        params = {
            "model": model,
            "messages": messages,
            "max_tokens": options.max_tokens,
            "temperature": options.temperature,
            "stream": False,
        }
        if options.seed is not None:
            params["seed"] = options.seed
        if mode == "json_object":
            params["response_format"] = {"type": "json_object"}
        elif mode == "json_schema":
            params["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "response", "schema": schema, "strict": True},
            }
        try:
            response = client.chat_completion(**params)
        except (InferenceTimeoutError, TimeoutException, TimeoutError):
            raise LLMError("timeout", "The Hugging Face request timed out.") from None
        except HfHubHTTPError as exc:
            raise _http_error(exc.response.status_code) from None
        except RequestError:
            raise LLMError("network_error", "Could not connect to Hugging Face.") from None
        except (ValueError, StopIteration):
            raise LLMError("model_unavailable", "The selected HF provider or model is unavailable.") from None
        if not response.choices:
            return None
        choice = response.choices[0]
        if choice.finish_reason == "length":
            raise LLMError("output_limit", "The model reached the configured output token limit.")
        return choice.message.content

    return generate


def _ollama_transport(url: str, timeout: float) -> Transport:
    try:
        endpoint = urlsplit(url)
        port = endpoint.port
    except ValueError:
        raise LLMError("configuration", "Invalid Ollama server URL.") from None
    if (
        endpoint.scheme not in {"http", "https"}
        or endpoint.hostname not in {"localhost", "127.0.0.1", "::1"}
        or endpoint.username is not None
        or endpoint.path not in {"", "/"}
        or endpoint.query
        or endpoint.fragment
    ):
        raise LLMError("configuration", "Ollama requires a loopback server URL without credentials.")
    connect = HTTPConnection if endpoint.scheme == "http" else HTTPSConnection

    def generate(model: str, messages: Messages, schema: dict, options: GenerationOptions):
        if model.lower().endswith((":cloud", "-cloud")):
            raise LLMError("configuration", "Select a locally installed Ollama model.")
        payload = {
            "model": model,
            "messages": messages,
            "format": schema,
            "stream": False,
            "think": options.think if options.think is not None else False,
            "options": {"temperature": options.temperature, "num_predict": options.max_tokens},
        }
        if options.seed is not None:
            payload["options"]["seed"] = options.seed
        connection = connect(endpoint.hostname, port, timeout=timeout)
        try:
            connection.request(
                "POST", "/api/chat", json.dumps(payload).encode("utf-8"),
                {"Content-Type": "application/json"},
            )
            response = connection.getresponse()
            if response.status != 200:
                raise _http_error(response.status)
            data = json.loads(response.read())
            if not isinstance(data, dict) or not isinstance(data.get("message"), dict):
                raise LLMError("invalid_response", "Unexpected Ollama response envelope.")
            if data.get("done_reason") == "length":
                raise LLMError("output_limit", "The model reached the configured output token limit.")
            return data["message"].get("content")
        except TimeoutError:
            raise LLMError("timeout", "The Ollama request timed out.") from None
        except (OSError, HTTPException):
            raise LLMError("network_error", "Could not connect to the local Ollama server.") from None
        except (ValueError, RecursionError):
            raise LLMError("invalid_response", "Unexpected Ollama response envelope.") from None
        finally:
            connection.close()

    return generate


class LLMClient:
    """Generate a validated Pydantic response through the chosen transport."""

    def __init__(self, model: str, transport: Transport):
        self.model = model
        self._transport = transport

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
        content = self._transport(self.model, messages, schema, options or GenerationOptions())
        return _validate_answer(content, response_model)


def create_client(
    provider: str = "mock",
    *,
    model: str | None = None,
    timeout: float = 30.0,
    mock_response: str | dict | None = None,
    mock_error: LLMError | None = None,
    ollama_url: str = "http://127.0.0.1:11434",
    hf_provider: str = "featherless-ai",
    hf_response_mode: ResponseMode = "prompt",
    hf_free_access_confirmed: bool = False,
) -> LLMClient:
    """Create a client without model downloads or implicit provider selection."""
    if not math.isfinite(timeout) or timeout <= 0:
        raise LLMError("configuration", "Timeout must be a finite positive number.")
    if provider == "mock":
        try:
            answer = json.dumps(mock_response, allow_nan=False) if isinstance(mock_response, dict) else mock_response
        except (TypeError, ValueError):
            raise LLMError("configuration", "The mock response object must be JSON serializable.") from None

        def generate(_model, _messages, _schema, _options):
            if mock_error is not None:
                raise LLMError(mock_error.code, str(mock_error), status=mock_error.status)
            return answer

        return LLMClient(model or "mock", generate)
    if provider == "ollama":
        return LLMClient(model or OLLAMA_MODEL, _ollama_transport(ollama_url, timeout))
    if provider == "huggingface":
        token = os.environ.get("HF_TOKEN", "").strip()
        if not token:
            raise LLMError("missing_token", "Set HF_TOKEN in the process environment.")
        if not hf_free_access_confirmed:
            raise LLMError("free_access_unconfirmed", "Free HF inference access has not been confirmed.")
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", hf_provider) or hf_provider == "auto":
            raise LLMError("configuration", "Select a specific Hugging Face provider.")
        hf_model = model or HF_MODEL
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", hf_model, flags=re.ASCII):
            raise LLMError("configuration", "Use a Hugging Face repository ID without a routing suffix.")
        if hf_response_mode not in {"prompt", "json_object", "json_schema"}:
            raise LLMError("configuration", "Unknown Hugging Face response mode.")
        return LLMClient(hf_model, _huggingface_transport(hf_provider, token, timeout, hf_response_mode))
    raise LLMError("unknown_provider", "Choose mock, huggingface or ollama.")
