"""Provider-agnostic LLM client (Gemini API, Groq or Ollama), selected via .env.

Robust to free-tier rate limits:
- waits LLM_CALL_DELAY_SECONDS between real API calls (pacing),
- on HTTP 429 / quota errors, honours the server's retry-after hint and retries with backoff,
- if the primary provider is still failing, tries LLM_FALLBACK_PROVIDER (if set).
"""
from __future__ import annotations

import logging
import time

from src import config

logger = logging.getLogger(__name__)

MAX_RETRIES = 6
MAX_WAIT_SECONDS = 120  # longer waits usually mean a daily quota: give up on this provider
_last_call = 0.0


class RateLimitError(RuntimeError):
    """Raised when a provider keeps rate-limiting us (or a daily quota is exhausted)."""


def _pace() -> None:
    """Sleep so that consecutive API calls are at least LLM_CALL_DELAY_SECONDS apart."""
    global _last_call
    wait = config.LLM_CALL_DELAY_SECONDS - (time.monotonic() - _last_call)
    if wait > 0:
        time.sleep(wait)
    _last_call = time.monotonic()


def _parse_retry_after(value: str | None) -> float | None:
    """Parse a retry-after header ('12', '12.5', '1m30s', '250ms') into seconds."""
    if not value:
        return None
    value = value.strip()
    try:
        return float(value)
    except ValueError:
        pass
    import re

    total, found = 0.0, False
    for num, unit in re.findall(r"([\d.]+)(ms|h|m|s)", value):
        found = True
        total += float(num) * {"ms": 0.001, "s": 1, "m": 60, "h": 3600}[unit]
    return total if found else None


def _sleep_or_give_up(provider: str, attempt: int, hint: float | None) -> None:
    """Back off before retrying; raise RateLimitError if the wait is too long or retries are spent."""
    wait = hint if hint is not None else min(2 ** attempt * 5, MAX_WAIT_SECONDS)
    if wait > MAX_WAIT_SECONDS or attempt >= MAX_RETRIES - 1:
        raise RateLimitError(f"{provider}: rate limit / quota exhausted (server asked to wait {wait:.0f}s)")
    logger.warning("%s rate limited, waiting %.0fs (attempt %d/%d)", provider, wait + 1, attempt + 1, MAX_RETRIES)
    time.sleep(wait + 1)


def _gemini(prompt: str, json_mode: bool) -> str:
    """Call the Gemini API with retry on 429 / RESOURCE_EXHAUSTED."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=config.GEMINI_API_KEY)
    cfg = types.GenerateContentConfig(
        temperature=0, response_mime_type="application/json" if json_mode else None)
    for attempt in range(MAX_RETRIES):
        _pace()
        try:
            return client.models.generate_content(
                model=config.GEMINI_MODEL, contents=prompt, config=cfg).text
        except Exception as exc:  # noqa: BLE001 - SDK error classes vary by version
            msg = str(exc)
            if "429" in msg or "RESOURCE_EXHAUSTED" in msg or "quota" in msg.lower():
                _sleep_or_give_up("gemini", attempt, None)
                continue
            raise
    raise RateLimitError("gemini: retries exhausted")


def _groq(prompt: str, json_mode: bool) -> str:
    """Call the Groq API (OpenAI-compatible) with retry honouring retry-after."""
    import requests

    payload = {"model": config.GROQ_MODEL, "temperature": 0,
               "messages": [{"role": "user", "content": prompt}], "max_completion_tokens": 4096}
    if "gpt-oss" in config.GROQ_MODEL:
        # Reasoning models think first: at the default effort the thinking can use the whole token
        # budget and the answer comes back empty (finish_reason "length").
        payload["reasoning_effort"] = config.GROQ_REASONING_EFFORT
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    headers = {"Authorization": f"Bearer {config.GROQ_API_KEY}"}
    for attempt in range(MAX_RETRIES):
        _pace()
        try:
            r = requests.post("https://api.groq.com/openai/v1/chat/completions",
                              json=payload, headers=headers, timeout=120)
        except (requests.ConnectionError, requests.Timeout) as exc:  # dropped connection: retry
            logger.warning("groq connection error (%s), retrying", type(exc).__name__)
            time.sleep(2 ** attempt * 3)
            continue
        if r.status_code == 400 and "json" in r.text.lower() and "response_format" in payload:
            # Groq's strict JSON mode rejected the output: retry in plain mode,
            # the caller's parser already extracts the JSON object from free text.
            logger.warning("groq JSON validation failed, retrying without strict JSON mode")
            payload.pop("response_format")
            continue
        if r.status_code == 429 or r.status_code >= 500:
            _sleep_or_give_up("groq", attempt, _parse_retry_after(r.headers.get("retry-after")))
            continue
        if r.status_code >= 400:
            raise RuntimeError(f"groq HTTP {r.status_code}: {r.text[:300]}")
        return r.json()["choices"][0]["message"]["content"]
    raise RateLimitError("groq: retries exhausted")


def _ollama(prompt: str, json_mode: bool) -> str:
    """Call a local Ollama server (no rate limits)."""
    import requests

    payload = {"model": config.OLLAMA_MODEL, "prompt": prompt, "stream": False,
               "options": {"temperature": 0}}
    if json_mode:
        payload["format"] = "json"
    r = requests.post(f"{config.OLLAMA_BASE_URL}/api/generate", json=payload, timeout=300)
    r.raise_for_status()
    return r.json()["response"]


_PROVIDERS = {"gemini": _gemini, "groq": _groq, "ollama": _ollama}


def generate(prompt: str, json_mode: bool = False) -> str:
    """Generate text with LLM_PROVIDER; on rate-limit exhaustion fall back to LLM_FALLBACK_PROVIDER."""
    order = [config.LLM_PROVIDER]
    if config.LLM_FALLBACK_PROVIDER and config.LLM_FALLBACK_PROVIDER not in order:
        order.append(config.LLM_FALLBACK_PROVIDER)
    last_exc: Exception | None = None
    for name in order:
        if name not in _PROVIDERS:
            raise ValueError(f"Unknown LLM provider: {name}")
        try:
            return _PROVIDERS[name](prompt, json_mode)
        except RateLimitError as exc:
            logger.warning("%s", exc)
            last_exc = exc
    raise last_exc or RuntimeError("No LLM provider available")
