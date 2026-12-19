"""Provider-agnostic LLM client for evidence-backed manuscript evaluation.

Supports:
- Google Gemini (GEMINI_API_KEY / GOOGLE_API_KEY)
- OpenAI / OpenAI-compatible APIs (OPENAI_API_KEY + optional OPENAI_BASE_URL)
- Anthropic Claude (ANTHROPIC_API_KEY)

Uses httpx directly (no extra SDK dependencies), implements timeouts + exponential
backoff retries, strips code fences when parsing JSON, and never logs or returns API keys.
"""
import json
import re
import random
import time
import httpx
from . import config


class LLMError(Exception):
    pass


def configured_provider() -> tuple[str | None, str | None]:
    """Return (provider_name, model_name) if an API key is configured, else (None, None)."""
    pref = config.LLM_PROVIDER
    if pref == "rules":
        return None, None
    if pref == "gemini":
        return ("gemini", config.GEMINI_MODEL) if config.GEMINI_API_KEY else (None, None)
    if pref == "openai":
        return ("openai", config.OPENAI_MODEL) if config.OPENAI_API_KEY else (None, None)
    if pref == "anthropic":
        return ("anthropic", config.ANTHROPIC_MODEL) if config.ANTHROPIC_API_KEY else (None, None)
    # auto-detect
    if config.GEMINI_API_KEY:
        return "gemini", config.GEMINI_MODEL
    if config.OPENAI_API_KEY:
        return "openai", config.OPENAI_MODEL
    if config.ANTHROPIC_API_KEY:
        return "anthropic", config.ANTHROPIC_MODEL
    return None, None


def status_info() -> dict:
    """Public capability summary (NEVER includes API keys)."""
    prov, model = configured_provider()
    return {
        "llm_configured": bool(prov),
        "provider": prov,
        "model": model,
        "mode_preference": config.LLM_PROVIDER,
        "fallback_engine": "rules-2.0",
        "weights": dict(config.READINESS_WEIGHTS),
    }


def _extract_json(text: str) -> dict:
    text = (text or "").strip()
    # Strip markdown ```json ... ``` fences if present
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if fence:
        text = fence.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise LLMError(f"LLM returned invalid JSON: {e}")
    if not isinstance(data, dict):
        raise LLMError("LLM response JSON must be an object.")
    return data


def _call_gemini(system_prompt: str, user_prompt: str, model: str) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    params = {"key": config.GEMINI_API_KEY}
    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
        },
    }
    r = httpx.post(url, params=params, json=payload, timeout=config.LLM_TIMEOUT_SECONDS)
    r.raise_for_status()
    data = r.json()
    try:
        return data["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError) as e:
        raise LLMError(f"Unexpected Gemini response shape: {e}")


def _call_openai(system_prompt: str, user_prompt: str, model: str) -> str:
    url = f"{config.OPENAI_BASE_URL}/chat/completions"
    headers = {"Authorization": f"Bearer {config.OPENAI_API_KEY}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    r = httpx.post(url, headers=headers, json=payload, timeout=config.LLM_TIMEOUT_SECONDS)
    r.raise_for_status()
    data = r.json()
    try:
        return data["choices"][0]["message"]["content"]
    except (KeyError, IndexError) as e:
        raise LLMError(f"Unexpected OpenAI response shape: {e}")


def _call_anthropic(system_prompt: str, user_prompt: str, model: str) -> str:
    url = "https://api.anthropic.com/v1/messages"
    headers = {
        "x-api-key": config.ANTHROPIC_API_KEY,
        "anthropic-version": "2023-06-01",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "max_tokens": 4096,
        "temperature": 0.1,
        "system": system_prompt,
        "messages": [{"role": "user", "content": user_prompt}],
    }
    r = httpx.post(url, headers=headers, json=payload, timeout=config.LLM_TIMEOUT_SECONDS)
    r.raise_for_status()
    data = r.json()
    try:
        return data["content"][0]["text"]
    except (KeyError, IndexError) as e:
        raise LLMError(f"Unexpected Anthropic response shape: {e}")


def complete_json(system_prompt: str, user_prompt: str) -> tuple[dict, str, str]:
    """Call the configured LLM provider with retries & backoff. Returns (json_dict, provider, model)."""
    prov, model = configured_provider()
    if not prov or not model:
        raise LLMError("No LLM API key configured on the server.")

    caller = {
        "gemini": _call_gemini,
        "openai": _call_openai,
        "anthropic": _call_anthropic,
    }[prov]

    last_err: Exception | None = None
    attempts = max(1, config.LLM_MAX_RETRIES + 1)
    for attempt in range(attempts):
        try:
            raw = caller(system_prompt, user_prompt, model)
            return _extract_json(raw), prov, model
        except Exception as e:
            last_err = e
            if attempt < attempts - 1:
                retryable = isinstance(e, (httpx.TimeoutException, httpx.NetworkError)) or (
                    isinstance(e, httpx.HTTPStatusError) and e.response.status_code in (429, 500, 502, 503, 504)
                )
                if not retryable:
                    break
                delay = (1.5 * (attempt + 1)) + random.uniform(0, 0.75)
                time.sleep(delay)
    raise LLMError(f"LLM evaluation failed after {attempts} attempt(s): {last_err.__class__.__name__}: {str(last_err)[:180]}")
