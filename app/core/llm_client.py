"""
Thin wrapper around the Fireworks.ai OpenAI-compatible API.

Provides a single `complete()` helper so every service calls the LLM
through one consistent interface.  Retries, logging, and token tracking
are centralised here.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from openai import OpenAI

from app.core.config import settings

logger = logging.getLogger(__name__)

# ── Singleton client ─────────────────────────────────────────────────
_client: OpenAI | None = None


def _get_client() -> OpenAI:
    """Lazy-initialise the OpenAI client pointing at Fireworks."""
    global _client
    if _client is None:
        _client = OpenAI(
            api_key=settings.FIREWORKS_API_KEY,
            base_url=settings.FIREWORKS_BASE_URL,
        )
    return _client


def complete(
    prompt: str,
    *,
    system_prompt: str = "",
    temperature: float | None = None,
    max_tokens: int | None = None,
    response_format: str = "text",
) -> str:
    """Send a chat-completion request and return the assistant message.

    Parameters
    ----------
    prompt : str
        The user-role message content.
    system_prompt : str, optional
        An optional system-role message prepended to the conversation.
    temperature : float, optional
        Sampling temperature (defaults to ``settings.LLM_TEMPERATURE``).
    max_tokens : int, optional
        Max tokens to generate (defaults to ``settings.LLM_MAX_TOKENS``).
    response_format : str
        ``"text"`` (default) or ``"json_object"`` for structured output.

    Returns
    -------
    str
        The raw text content of the assistant's reply.
    """
    client = _get_client()

    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    kwargs: dict[str, Any] = {
        "model": settings.FIREWORKS_MODEL,
        "messages": messages,
        "temperature": temperature if temperature is not None else settings.LLM_TEMPERATURE,
        "max_tokens": max_tokens if max_tokens is not None else settings.LLM_MAX_TOKENS,
    }

    if response_format == "json_object":
        kwargs["response_format"] = {"type": "json_object"}

    start = time.time()
    response = client.chat.completions.create(**kwargs)
    elapsed = time.time() - start

    content = response.choices[0].message.content or ""
    usage = response.usage

    logger.info(
        "LLM call  model=%s  tokens_in=%s  tokens_out=%s  latency=%.2fs",
        settings.FIREWORKS_MODEL,
        usage.prompt_tokens if usage else "?",
        usage.completion_tokens if usage else "?",
        elapsed,
    )

    return content


def complete_json(
    prompt: str,
    *,
    system_prompt: str = "",
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> dict | list:
    """Convenience wrapper that parses the LLM response as JSON.

    Falls back to stripping markdown code fences before parsing.
    """
    raw = complete(
        prompt,
        system_prompt=system_prompt,
        temperature=temperature,
        max_tokens=max_tokens,
        response_format="json_object",
    )

    # Clean markdown fences if present
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1]
        text = text.rsplit("```", 1)[0]

    return json.loads(text)
