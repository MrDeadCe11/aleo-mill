"""Chat LLM via the Qwen one-click OpenAI-compatible API.

Target: OPENAI_BASE_URL=http://127.0.0.1:8888/v1  key=local
Model id comes from Settings.llm_model (see one-click MODEL_ID).

Pass a warmed OpenAI `client` from Mill to reuse one HTTP session.
"""

from __future__ import annotations

from openai import OpenAI

from mill.config import Settings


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


def complete(
    settings: Settings,
    system: str,
    user: str,
    *,
    client: OpenAI | None = None,
):
    """Raw chat completion. Prefer chat() for answers; use content_only for decisions."""
    openai = client or OpenAI(
        base_url=settings.openai_base_url,
        api_key=settings.openai_api_key,
    )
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
    choice = complete(settings, system, user, client=client)
    content, _reasoning = message_text(choice.message)
    return content, choice.finish_reason


def chat(
    settings: Settings,
    system: str,
    user: str,
    *,
    client: OpenAI | None = None,
) -> str:
    choice = complete(settings, system, user, client=client)
    return visible_reply(choice.message, choice.finish_reason)
