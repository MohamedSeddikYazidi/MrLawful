"""The ONE place that talks to a hosted LLM (generation, query rewriting, grading, judging).

Why a single wrapper:
- Every free provider (Gemini, Groq, OpenRouter, Hugging Face) offers the same
  OpenAI-style `/chat/completions` endpoint, so one HTTP function serves them all.
- Free tiers are rate limited: we pace calls (requests_per_minute) and retry with
  exponential backoff on 429 / 5xx.
- Every answer is cached on disk by hash(provider + model + prompt): re-running an
  evaluation costs no quota, and cached answers can be replayed without an API key.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time

import requests

from src import config

log = logging.getLogger(__name__)

ENDPOINTS = {  # provider -> (base URL, env var holding the key)
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "huggingface": ("https://router.huggingface.co/v1", "HF_TOKEN"),
}
_cache: dict[str, str] | None = None
_last_call = 0.0


def _settings() -> tuple[str, str]:
    cfg = config.load()["llm"]
    return cfg["provider"], cfg["models"][cfg["provider"]]


def _load_cache() -> dict[str, str]:
    global _cache
    if _cache is None:
        file = config.path("llm_cache")
        _cache = json.loads(file.read_text(encoding="utf-8")) if file.exists() else {}
    return _cache


def _save_cache() -> None:
    """Merge with the file on disk first, so two processes running at once never erase each other's answers."""
    file = config.path("llm_cache")
    on_disk = json.loads(file.read_text(encoding="utf-8")) if file.exists() else {}
    on_disk.update(_load_cache())
    _load_cache().update(on_disk)
    config.write_json(file, on_disk)


def _pace() -> None:
    """Wait so that calls are spaced by 60 / requests_per_minute seconds."""
    global _last_call
    gap = 60 / config.load()["llm"]["requests_per_minute"]
    wait = gap - (time.monotonic() - _last_call)
    if wait > 0:
        time.sleep(wait)
    _last_call = time.monotonic()


def _call_api(prompt: str, provider: str, model: str) -> str:
    """POST one chat request, retrying rate limits and server errors with backoff."""
    base_url, key_env = ENDPOINTS[provider]
    key = os.getenv(key_env)
    if not key:
        raise RuntimeError(f"{key_env} is not set (see .env.example)")
    cfg = config.load()["llm"]
    body = {"model": model, "temperature": cfg["temperature"],
            "messages": [{"role": "user", "content": prompt}]}
    for attempt in range(cfg["max_retries"]):
        _pace()
        try:
            r = requests.post(f"{base_url}/chat/completions", json=body, timeout=120,
                              headers={"Authorization": f"Bearer {key}"})
        except requests.RequestException as exc:
            log.warning("LLM network error %s, retrying", type(exc).__name__)
            time.sleep(2 ** attempt * 2)
            continue
        if r.status_code == 429 and re.search(r"per ?day|free_tier_requests|daily", r.text, re.I):
            # A daily quota does not come back in minutes: stop now instead of wasting retries.
            raise RuntimeError(f"{provider}: daily free-tier quota exhausted, try again tomorrow")
        if r.status_code == 429 or r.status_code >= 500:
            wait = min(2 ** attempt * 5, 120)
            log.warning("LLM HTTP %s, retry %d in %ss", r.status_code, attempt + 1, wait)
            time.sleep(wait)
            continue
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"] or ""
    raise RuntimeError(f"{provider}: still failing after {cfg['max_retries']} retries")


def complete(prompt: str) -> str:
    """Answer `prompt` with the configured provider (served from the cache when possible)."""
    provider, model = _settings()
    key = hashlib.sha256(f"{provider}|{model}|{prompt}".encode()).hexdigest()
    cache = _load_cache()
    if key not in cache:
        cache[key] = _call_api(prompt, provider, model).strip()
        _save_cache()
    return cache[key]


def complete_json(prompt: str) -> dict:
    """Like complete(), but parse the first {...} object in the answer ({} if none)."""
    match = re.search(r"\{.*\}", complete(prompt), re.DOTALL)
    try:
        return json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        return {}
