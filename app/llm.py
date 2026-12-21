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
from typing import TypeVar
import httpx
from pydantic import BaseModel, ValidationError
from sqlalchemy.orm import Session
from . import config
from .chunking import estimate_tokens
from .models import AIUsageLog

T = TypeVar("T", bound=BaseModel)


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
        "timeout_seconds": config.LLM_TIMEOUT_SECONDS,
        "max_retries": config.LLM_MAX_RETRIES,
        "max_input_tokens": config.LLM_MAX_INPUT_TOKENS,
        "max_output_tokens": config.LLM_MAX_OUTPUT_TOKENS,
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


def _call_gemini(system_prompt: str, user_prompt: str, model: str, max_output_tokens: int) -> tuple[str, dict]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    params = {"key": config.GEMINI_API_KEY}
    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "temperature": 0.1,
            "maxOutputTokens": max_output_tokens,
            "responseMimeType": "application/json",
        },
    }
    r = httpx.post(url, params=params, json=payload, timeout=config.LLM_TIMEOUT_SECONDS)
    r.raise_for_status()
    data = r.json()
    um = data.get("usageMetadata") or {}
    usage = {
        "prompt_tokens": int(um.get("promptTokenCount") or 0),
        "completion_tokens": int(um.get("candidatesTokenCount") or 0),
        "total_tokens": int(um.get("totalTokenCount") or 0),
    }
    try:
        return data["candidates"][0]["content"]["parts"][0]["text"], usage
    except (KeyError, IndexError) as e:
        raise LLMError(f"Unexpected Gemini response shape: {e}")


def _call_openai(system_prompt: str, user_prompt: str, model: str, max_output_tokens: int) -> tuple[str, dict]:
    url = f"{config.OPENAI_BASE_URL}/chat/completions"
    headers = {"Authorization": f"Bearer {config.OPENAI_API_KEY}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "temperature": 0.1,
        "max_tokens": max_output_tokens,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    r = httpx.post(url, headers=headers, json=payload, timeout=config.LLM_TIMEOUT_SECONDS)
    r.raise_for_status()
    data = r.json()
    u = data.get("usage") or {}
    usage = {
        "prompt_tokens": int(u.get("prompt_tokens") or 0),
        "completion_tokens": int(u.get("completion_tokens") or 0),
        "total_tokens": int(u.get("total_tokens") or 0),
    }
    try:
        return data["choices"][0]["message"]["content"], usage
    except (KeyError, IndexError) as e:
        raise LLMError(f"Unexpected OpenAI response shape: {e}")


def _call_anthropic(system_prompt: str, user_prompt: str, model: str, max_output_tokens: int) -> tuple[str, dict]:
    url = "https://api.anthropic.com/v1/messages"
    headers = {
        "x-api-key": config.ANTHROPIC_API_KEY,
        "anthropic-version": "2023-06-01",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "max_tokens": max_output_tokens,
        "temperature": 0.1,
        "system": system_prompt,
        "messages": [{"role": "user", "content": user_prompt}],
    }
    r = httpx.post(url, headers=headers, json=payload, timeout=config.LLM_TIMEOUT_SECONDS)
    r.raise_for_status()
    data = r.json()
    u = data.get("usage") or {}
    pt = int(u.get("input_tokens") or 0)
    ct = int(u.get("output_tokens") or 0)
    usage = {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}
    try:
        return data["content"][0]["text"], usage
    except (KeyError, IndexError) as e:
        raise LLMError(f"Unexpected Anthropic response shape: {e}")


def _enforce_token_budget(system_prompt: str, user_prompt: str) -> str:
    """Trim `user_prompt` cleanly if combined input exceeds LLM_MAX_INPUT_TOKENS."""
    sys_toks = estimate_tokens(system_prompt)
    budget = max(256, config.LLM_MAX_INPUT_TOKENS - sys_toks)
    if estimate_tokens(user_prompt) <= budget:
        return user_prompt
    max_words = max(120, int(budget / 1.3))
    words = user_prompt.split()
    return " ".join(words[:max_words])


def _log_usage(
    db: Session | None,
    *,
    user_id: int | None,
    provider: str,
    model: str,
    feature: str,
    usage: dict,
    latency_ms: int,
    status: str,
    error_type: str = "",
) -> None:
    if db is None:
        return
    try:
        db.add(
            AIUsageLog(
                user_id=user_id,
                provider=provider,
                model=model,
                feature=feature,
                prompt_tokens=int(usage.get("prompt_tokens") or 0),
                completion_tokens=int(usage.get("completion_tokens") or 0),
                total_tokens=int(usage.get("total_tokens") or 0),
                latency_ms=max(0, int(latency_ms)),
                status=status,
                error_type=error_type[:120],
            )
        )
        db.commit()
    except Exception:
        try:
            db.rollback()
        except Exception:
            pass


def _sanitize_error(err: Exception | str) -> str:
    """Strip URLs, query parameters (e.g. ?key=...), and internal tracebacks."""
    raw = str(err or "")
    # Remove any URLs including query strings with API keys
    cleaned = re.sub(r"https?://\S+", "[redacted-url]", raw)
    cleaned = re.sub(r"([?&](?:key|api_key|token)=)[^&\s'\"]+", r"\1[REDACTED]", cleaned, flags=re.I)
    return cleaned.splitlines()[0][:180] if cleaned else "Unknown error"


def complete_json(
    system_prompt: str,
    user_prompt: str,
    *,
    max_output_tokens: int | None = None,
    db: Session | None = None,
    user_id: int | None = None,
    feature: str = "general",
) -> tuple[dict, str, str]:
    """Call the configured LLM provider with retries & backoff. Returns (json_dict, provider, model)."""
    prov, model = configured_provider()
    if not prov or not model:
        raise LLMError("No LLM API key configured on the server.")

    caller = {
        "gemini": _call_gemini,
        "openai": _call_openai,
        "anthropic": _call_anthropic,
    }[prov]

    bounded_user_prompt = _enforce_token_budget(system_prompt, user_prompt)
    out_tokens = max(128, min(8192, int(max_output_tokens or config.LLM_MAX_OUTPUT_TOKENS)))
    last_err: Exception | None = None
    attempts = max(1, config.LLM_MAX_RETRIES + 1)
    started = time.monotonic()

    for attempt in range(attempts):
        try:
            res = caller(system_prompt, bounded_user_prompt, model, out_tokens)
            if isinstance(res, tuple):
                raw, usage = res
            else:
                raw, usage = res, {}
            parsed = _extract_json(raw)
            if not usage.get("total_tokens"):
                pt = estimate_tokens(system_prompt + bounded_user_prompt)
                ct = estimate_tokens(raw)
                usage = {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}
            _log_usage(
                db,
                user_id=user_id,
                provider=prov,
                model=model,
                feature=feature,
                usage=usage,
                latency_ms=int((time.monotonic() - started) * 1000),
                status="ok",
            )
            return parsed, prov, model
        except Exception as e:
            last_err = e
            if attempt < attempts - 1:
                retryable = isinstance(e, (httpx.TimeoutException, httpx.NetworkError)) or (
                    isinstance(e, httpx.HTTPStatusError) and e.response.status_code in (429, 500, 502, 503, 504)
                )
                if not retryable:
                    break
                retry_after = 0.0
                if isinstance(e, httpx.HTTPStatusError) and e.response.status_code in (429, 503):
                    try:
                        retry_after = min(15.0, float(e.response.headers.get("Retry-After", "0") or 0))
                    except ValueError:
                        retry_after = 0.0
                exp_backoff = min(12.0, 1.5 * (2 ** attempt))
                delay = max(retry_after, exp_backoff + random.uniform(0.0, 0.5))
                time.sleep(delay)

    _log_usage(
        db,
        user_id=user_id,
        provider=prov,
        model=model,
        feature=feature,
        usage={},
        latency_ms=int((time.monotonic() - started) * 1000),
        status="error",
        error_type=last_err.__class__.__name__ if last_err else "LLMError",
    )
    raise LLMError(
        f"LLM evaluation failed after {attempts} attempt(s): {last_err.__class__.__name__}: {_sanitize_error(last_err)}"
    )


def complete_structured(
    system_prompt: str,
    user_prompt: str,
    schema_model: type[T],
    *,
    max_output_tokens: int | None = None,
    db: Session | None = None,
    user_id: int | None = None,
    feature: str = "structured",
) -> tuple[T, str, str]:
    """Call the configured LLM provider and validate the JSON output against a Pydantic schema."""
    data, prov, model = complete_json(
        system_prompt,
        user_prompt,
        max_output_tokens=max_output_tokens,
        db=db,
        user_id=user_id,
        feature=feature,
    )
    try:
        validated = schema_model.model_validate(data)
    except ValidationError as exc:
        raise LLMError(f"LLM response failed {schema_model.__name__} validation: {exc}")
    return validated, prov, model
