"""Chat LLM via the local OpenAI-compatible API.

Target: OPENAI_BASE_URL=http://127.0.0.1:8888/v1  key=local
Model id comes from Settings.llm_model.

Pass a warmed OpenAI `client` from Mill to reuse one HTTP session.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from openai import APIStatusError, OpenAI

from mill.config import Settings, check_llm_endpoint, llm_http_client, sdk_api_key


@dataclass(frozen=True)
class CompletionResult:
    content: str
    reasoning: str
    finish_reason: str | None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


def _as_text(value: object) -> str:
    if isinstance(value, str):
        return value.strip()
    return ""


def message_text(message: object) -> tuple[str, str]:
    """Visible answer, then the reasoning trace some local models return beside it."""
    content = getattr(message, "content", None)
    reasoning = getattr(message, "reasoning_content", None)
    if not isinstance(reasoning, str) or not reasoning.strip():
        extra = getattr(message, "model_extra", None)
        if isinstance(extra, dict):
            reasoning = extra.get("reasoning_content") or extra.get("reasoning")
    return _as_text(content), _as_text(reasoning)


def visible_reply(message: object, finish_reason: str | None) -> str:
    content, reasoning = message_text(message)
    if content:
        return content
    if reasoning and finish_reason == "length":
        return f"Stopped at the token limit.\n\n{reasoning}"
    if reasoning:
        return reasoning
    if finish_reason == "length":
        return "The model hit the token limit before it wrote an answer."
    return ""


def _client_for(settings: Settings, client: OpenAI | None) -> OpenAI:
    """Check the endpoint policy, then reuse `client` or build one bound to `settings`.

    A reused `OpenAI` client is checked against its own `base_url`, which is where
    its requests go.
    """
    base_url = check_llm_endpoint(settings.openai_base_url, settings)
    if client is not None:
        if isinstance(client, OpenAI):
            check_llm_endpoint(str(client.base_url), settings)
        return client
    return OpenAI(
        base_url=base_url,
        api_key=sdk_api_key(settings.openai_api_key),
        http_client=llm_http_client(),
    )


def _create_with_format(
    openai: OpenAI,
    kwargs: dict[str, Any],
    *,
    json_schema: dict[str, Any] | None = None,
    schema_name: str = "response",
    json_object: bool = False,
):
    """Send chat completion, enforcing JSON schema/object when the server accepts it."""
    attempts: list[dict[str, Any] | None] = []
    if json_schema is not None:
        attempts.append(
            {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "strict": True,
                    "schema": json_schema,
                },
            }
        )
        attempts.append({"type": "json_object"})
        attempts.append(None)
    elif json_object:
        attempts.append({"type": "json_object"})
        attempts.append(None)
    else:
        attempts.append(None)

    last_exc: Exception | None = None
    for fmt in attempts:
        req = dict(kwargs)
        if fmt is not None:
            req["response_format"] = fmt
        try:
            return openai.chat.completions.create(**req)
        except APIStatusError as exc:
            if exc.status_code in {400, 422} and fmt is not None:
                last_exc = exc
                continue
            raise
    assert last_exc is not None
    raise last_exc


def complete_result(
    settings: Settings,
    system: str,
    user: str,
    *,
    client: OpenAI | None = None,
    json_schema: dict[str, Any] | None = None,
    schema_name: str = "response",
    json_object: bool = False,
) -> CompletionResult:
    """Chat completion with content, reasoning, finish_reason, and token usage."""
    openai = _client_for(settings, client)
    extra: dict[str, object] = {}
    if settings.llm_thinking_budget is not None:
        extra["thinking_budget_tokens"] = settings.llm_thinking_budget

    kwargs: dict[str, Any] = {
        "model": settings.llm_model,
        "temperature": settings.llm_temperature,
        "max_tokens": settings.llm_max_tokens,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    if extra:
        kwargs["extra_body"] = extra

    resp = _create_with_format(
        openai,
        kwargs,
        json_schema=json_schema,
        schema_name=schema_name,
        json_object=json_object,
    )
    choice = resp.choices[0]
    content, reasoning = message_text(choice.message)
    usage = getattr(resp, "usage", None)
    prompt_tokens = getattr(usage, "prompt_tokens", None) if usage is not None else None
    completion_tokens = (
        getattr(usage, "completion_tokens", None) if usage is not None else None
    )
    return CompletionResult(
        content=content,
        reasoning=reasoning,
        finish_reason=choice.finish_reason,
        prompt_tokens=int(prompt_tokens) if prompt_tokens is not None else None,
        completion_tokens=(
            int(completion_tokens) if completion_tokens is not None else None
        ),
    )


def complete(
    settings: Settings,
    system: str,
    user: str,
    *,
    client: OpenAI | None = None,
):
    """Raw chat completion choice. Prefer complete_result() for decisions."""
    openai = _client_for(settings, client)
    extra: dict[str, object] = {}
    if settings.llm_thinking_budget is not None:
        extra["thinking_budget_tokens"] = settings.llm_thinking_budget
    resp = openai.chat.completions.create(
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        extra_body=extra or None,
    )
    return resp.choices[0]


def content_only(
    settings: Settings,
    system: str,
    user: str,
    *,
    client: OpenAI | None = None,
) -> tuple[str, str | None]:
    """Final message content and finish_reason. Empty content is not filled from reasoning."""
    res = complete_result(settings, system, user, client=client)
    return res.content, res.finish_reason


def chat(
    settings: Settings,
    system: str,
    user: str,
    *,
    client: OpenAI | None = None,
) -> str:
    choice = complete(settings, system, user, client=client)
    return visible_reply(choice.message, choice.finish_reason)
