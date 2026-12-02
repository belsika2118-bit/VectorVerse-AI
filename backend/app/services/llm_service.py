"""The only place that talks to a language model. Errors carry safe messages (never the key)."""

import time
from dataclasses import dataclass

import httpx

from app.core.config import get_settings

ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"


class LlmError(Exception):
    """The language model call failed. The message is safe to show."""


class LlmNotConfigured(LlmError):
    pass


@dataclass(frozen=True)
class LlmResult:
    text: str
    ms: float
    model: str


def is_configured() -> bool:
    s = get_settings()
    if not s.llm_model:
        return False
    return bool(s.llm_api_key) if s.llm_provider == "anthropic" else bool(s.llm_base_url)


def describe() -> dict:
    s = get_settings()
    local = s.llm_provider != "anthropic" and any(
        h in s.llm_base_url for h in ("localhost", "127.0.0.1")
    )
    return {"configured": is_configured(), "provider": s.llm_provider,
            "model": s.llm_model or None, "local": local}


def generate_answer(system: str, user: str, max_tokens: int = 700) -> LlmResult:
    s = get_settings()
    if not is_configured():
        raise LlmNotConfigured(
            "No language model is configured. Set LLM_MODEL (and the URL or key) in backend/.env, then restart the API."
        )
    started = time.perf_counter()
    try:
        with httpx.Client(timeout=s.llm_timeout_s) as client:
            if s.llm_provider == "anthropic":
                response = client.post(
                    ANTHROPIC_URL,
                    headers={"x-api-key": s.llm_api_key, "anthropic-version": "2023-06-01"},
                    json={"model": s.llm_model, "max_tokens": max_tokens, "temperature": 0,
                          "system": system, "messages": [{"role": "user", "content": user}]},
                )
            else:
                headers = {"Authorization": f"Bearer {s.llm_api_key}"} if s.llm_api_key else {}
                response = client.post(
                    f"{s.llm_base_url.rstrip('/')}/chat/completions",
                    headers=headers,
                    json={"model": s.llm_model, "max_tokens": max_tokens, "temperature": 0,
                          "messages": [{"role": "system", "content": system},
                                       {"role": "user", "content": user}]},
                )
        response.raise_for_status()
        data = response.json()
    except httpx.HTTPStatusError as exc:
        raise LlmError(f"The language model service returned HTTP {exc.response.status_code}.") from exc
    except (httpx.HTTPError, ValueError) as exc:
        raise LlmError("Could not reach the language model service. Check the URL and that it is running.") from exc

    try:
        if s.llm_provider == "anthropic":
            text = "".join(b.get("text", "") for b in data["content"] if b.get("type") == "text")
        else:
            text = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        raise LlmError("The language model service sent an unexpected response.") from exc
    if not isinstance(text, str) or not text.strip():
        raise LlmError("The language model returned an empty answer.")
    return LlmResult(text=text.strip(), ms=(time.perf_counter() - started) * 1000, model=s.llm_model)