"""One small wrapper around the Anthropic API. The key never leaves the backend."""

import os
import time
from dataclasses import dataclass

try:  # read backend/.env when the app does not already do it
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

DEFAULT_MODEL = "claude-sonnet-5-5"
MAX_OUTPUT_TOKENS = 600
TIMEOUT_SECONDS = 60.0


class LLMError(Exception):
    """Safe to show to the user. `status` is the HTTP status we answer with."""

    def __init__(self, message: str, status: int = 502):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class LLMAnswer:
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    ms: float


def model_name() -> str:
    return os.getenv("LLM_MODEL", "").strip() or DEFAULT_MODEL


def is_configured() -> bool:
    return bool(os.getenv("ANTHROPIC_API_KEY", "").strip())


def generate(system: str, user: str) -> LLMAnswer:
    if not is_configured():
        raise LLMError("ANTHROPIC_API_KEY is not set in backend/.env.", 503)
    try:
        import anthropic
    except ImportError as exc:
        raise LLMError("The Anthropic package is missing: pip install anthropic.", 503) from exc

    model = model_name()
    client = anthropic.Anthropic(
        api_key=os.environ["ANTHROPIC_API_KEY"].strip(), timeout=TIMEOUT_SECONDS, max_retries=1
    )
    t0 = time.perf_counter()
    try:
        message = client.messages.create(
            model=model,
            max_tokens=MAX_OUTPUT_TOKENS,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
    except anthropic.APIConnectionError as exc:
        raise LLMError("Could not reach the Anthropic API. Check your internet connection.", 503) from exc
    except anthropic.APIStatusError as exc:
        if exc.status_code in (401, 403):
            raise LLMError("The Anthropic API rejected the key. Check ANTHROPIC_API_KEY.", 502) from exc
        if exc.status_code == 404:
            raise LLMError(f"Model '{model}' was not found. Check LLM_MODEL.", 502) from exc
        if exc.status_code == 429:
            raise LLMError("Rate limit reached. Wait a moment and try again.", 429) from exc
        raise LLMError(f"The Anthropic API returned an error ({exc.status_code}).", 502) from exc

    text = "".join(block.text for block in message.content if block.type == "text").strip()
    return LLMAnswer(
        text=text,
        model=model,
        input_tokens=message.usage.input_tokens,
        output_tokens=message.usage.output_tokens,
        ms=round((time.perf_counter() - t0) * 1000, 2),
    )