"""Thin wrapper around the OpenAI-compatible LiteLLM endpoint.

Only OPENAI_API_KEY and OPENAI_BASE_URL are read (CONTRACT.md). The client is
created lazily so the service starts, and /health answers, even when the key
is missing or the endpoint is unreachable.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time

log = logging.getLogger("llm")

CHAT_MODEL = "claude-haiku-5.5"  # README: the chat model enabled on the endpoint

_client = None


class LLMError(RuntimeError):
    pass


def _get_client():
    global _client
    if _client is None:
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise LLMError("OPENAI_API_KEY not set")
        from openai import OpenAI

        _client = OpenAI(
            api_key=key,
            base_url=os.environ.get("OPENAI_BASE_URL") or None,
            max_retries=0,  # retries are handled here, against our own deadline
        )
    return _client


def parse_json(text: str) -> dict:
    """Parse a JSON object from model output, tolerating code fences or prose."""
    if not text:
        raise ValueError("empty response")
    text = text.strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
        candidate = fenced.group(1) if fenced else text[text.find("{"): text.rfind("}") + 1]
        obj = json.loads(candidate)
    if not isinstance(obj, dict):
        raise ValueError("response is not a JSON object")
    return obj


def chat_json(
    system: str,
    user: str,
    *,
    timeout: float = 10.0,
    retries: int = 1,
    deadline: float | None = None,
    max_tokens: int = 2000,
    temperature: float = 0.0,
) -> dict:
    """One JSON-mode chat completion with a per-attempt timeout and bounded retries.

    `deadline` is a time.monotonic() value; no attempt starts or runs past it,
    which keeps the whole /chat call inside the evaluator's 30 s limit.
    """
    client = _get_client()
    last_err: Exception | None = None
    use_json_mode = True
    for attempt in range(retries + 1):
        budget = timeout
        if deadline is not None:
            budget = min(timeout, deadline - time.monotonic())
        if budget < 1.5:
            break
        try:
            kwargs = dict(
                model=CHAT_MODEL,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=budget,
            )
            if use_json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            resp = client.chat.completions.create(**kwargs)
            choice = resp.choices[0]
            content = choice.message.content or ""
            if not content and choice.finish_reason == "length":
                # Hidden reasoning used the whole token budget; retrying is the only fix.
                raise ValueError("empty content (token limit reached during reasoning)")
            return parse_json(content)
        except Exception as e:  # network, timeout, bad JSON, provider errors
            last_err = e
            # Some providers reject response_format; the prompt already demands JSON.
            if "response_format" in str(e).lower() or "json_object" in str(e).lower():
                use_json_mode = False
            log.warning("LLM attempt %d failed: %s: %s", attempt + 1, type(e).__name__, str(e)[:200])
    raise LLMError(f"LLM call failed: {last_err}")
