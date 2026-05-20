from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from typing import Any, Protocol

from openai import APIError, OpenAI


@dataclass(frozen=True, slots=True)
class ModelMessage:
    role: str
    content: str


@dataclass(frozen=True, slots=True)
class ModelStep:
    thought: str
    action: str
    action_input: dict[str, Any]
    raw_response: str


class ModelAdapter(Protocol):
    def complete(self, messages: list[ModelMessage]) -> str:
        raise NotImplementedError

    def complete_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> dict[str, Any]:
        raise NotImplementedError


class OpenAIModelAdapter:
    def __init__(
        self,
        *,
        model: str,
        api_base: str,
        api_key: str,
        temperature: float,
        request_max_retries: int = 4,
        request_retry_base_seconds: float = 3.0,
        request_retry_max_seconds: float = 20.0,
    ) -> None:
        self.model = model
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key
        self.temperature = temperature
        self.request_max_retries = max(0, request_max_retries)
        self.request_retry_base_seconds = max(0.0, request_retry_base_seconds)
        self.request_retry_max_seconds = max(
            self.request_retry_base_seconds,
            request_retry_max_seconds,
        )
        self._client = OpenAI(
            api_key=self.api_key,
            base_url=self.api_base,
        )

    def _status_code(self, exc: APIError) -> int | None:
        return getattr(exc, "status_code", None)

    def _error_code(self, exc: APIError) -> str | None:
        body = getattr(exc, "body", None)
        if isinstance(body, dict):
            error = body.get("error")
            if isinstance(error, dict):
                code = error.get("code")
                if isinstance(code, str) and code:
                    return code
        code = getattr(exc, "code", None)
        if isinstance(code, str) and code:
            return code
        return None

    def _is_retryable(self, exc: APIError) -> bool:
        status_code = self._status_code(exc)
        return status_code in {408, 409, 429, 500, 502, 503, 504}

    def _retry_delay_seconds(self, exc: APIError, attempt_index: int) -> float:
        response = getattr(exc, "response", None)
        if response is not None:
            headers = getattr(response, "headers", None)
            if headers is not None:
                retry_after = headers.get("retry-after")
                if retry_after is not None:
                    try:
                        parsed = float(retry_after)
                    except (TypeError, ValueError):
                        parsed = None
                    if parsed is not None and parsed >= 0:
                        return min(parsed, self.request_retry_max_seconds)

        exponential_delay = self.request_retry_base_seconds * (2 ** max(0, attempt_index - 1))
        return min(exponential_delay, self.request_retry_max_seconds)

    def _request_with_retries(self, **kwargs: Any) -> Any:
        if not self.api_key:
            raise RuntimeError("Missing model API key in config.agent.api_key.")
        response = None
        total_attempts = self.request_max_retries + 1
        for attempt_index in range(1, total_attempts + 1):
            try:
                response = self._client.chat.completions.create(**kwargs)
                break
            except APIError as exc:
                status_code = self._status_code(exc)
                error_code = self._error_code(exc) or "unknown"
                should_retry = self._is_retryable(exc) and attempt_index < total_attempts
                if should_retry:
                    delay_seconds = self._retry_delay_seconds(exc, attempt_index)
                    print(
                        (
                            "[model retry] request failed "
                            f"(attempt {attempt_index}/{total_attempts}, "
                            f"status={status_code}, code={error_code}). "
                            f"Sleeping {delay_seconds:.1f}s before retry."
                        ),
                        file=sys.stderr,
                        flush=True,
                    )
                    time.sleep(delay_seconds)
                    continue
                raise RuntimeError(
                    "Model request failed"
                    f" after {attempt_index} attempt(s)"
                    f" (status={status_code}, code={error_code}): {exc}"
                ) from exc

        if response is None:
            raise RuntimeError("Model request failed without returning a response.")
        return response

    def complete(self, messages: list[ModelMessage]) -> str:
        response = self._request_with_retries(
            model=self.model,
            messages=[{"role": message.role, "content": message.content} for message in messages],
            temperature=self.temperature,
        )

        choices = response.choices or []
        if not choices:
            raise RuntimeError("Model response missing choices.")
        content = choices[0].message.content
        if not isinstance(content, str):
            raise RuntimeError("Model response missing text content.")
        return content

    def complete_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> dict[str, Any]:
        response = self._request_with_retries(
            model=self.model,
            messages=messages,
            tools=tools,
            temperature=self.temperature,
            extra_body={"enable_thinking": True},
        )
        return response.model_dump(mode="json")


class ScriptedModelAdapter:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)

    def complete(self, messages: list[ModelMessage]) -> str:
        del messages
        if not self._responses:
            raise RuntimeError("No scripted model responses remaining.")
        return self._responses.pop(0)

    def complete_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> dict[str, Any]:
        del messages, tools
        if not self._responses:
            raise RuntimeError("No scripted model responses remaining.")
        return {"choices": [{"message": {"role": "assistant", "content": self._responses.pop(0)}}]}
