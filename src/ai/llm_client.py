"""Thin wrapper around the Gemini API so the rest of the code can be tested with a fake.

The API key is read from .env (python-dotenv) and is never printed, logged or
included in an exception message (see `redact`).
"""
import logging
import os
import random
import re
import time
from pathlib import Path
from typing import Callable, List, Optional, Protocol

import config

log = logging.getLogger(__name__)

RETRYABLE_CODES = {429, 500, 502, 503, 504}  # rate limit and transient server errors
_PLACEHOLDER = "your-api-key-here"


class LLMError(Exception):
    """Any failure talking to the model. The message never contains the API key."""


class LLMClient(Protocol):
    """What the pipeline needs from a model. Tests supply a fake with this shape."""

    def generate(self, prompt: str, system: Optional[str] = None) -> str: ...


def redact(text: str, secret: Optional[str]) -> str:
    """Remove the secret (and anything shaped like a Google API key) from text."""
    if secret:
        text = text.replace(secret, "[REDACTED]")
    return re.sub(r"AIza[0-9A-Za-z_\-]{20,}", "[REDACTED]", text)


def load_api_key(env_file: Optional[Path] = None) -> str:
    """Load GEMINI_API_KEY from .env (or the environment). Raises LLMError if missing."""
    from dotenv import load_dotenv  # imported here so tests of other modules don't need it

    load_dotenv(env_file or config.ENV_FILE)
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key or key == _PLACEHOLDER:
        raise LLMError(
            "GEMINI_API_KEY is not set. Copy .env.example to .env and put your key in it "
            "(get one at https://aistudio.google.com/apikey)."
        )
    return key


def _retry_hint_seconds(message: str) -> Optional[float]:
    """Gemini rate-limit errors often say 'Please retry in 12.3s'."""
    m = re.search(r"retry in ([\d.]+)\s*s", message, re.IGNORECASE)
    return float(m.group(1)) if m else None


class GeminiClient:
    """Gemini via the google-genai SDK, with pacing and retry with exponential backoff."""

    def __init__(
        self,
        api_key: str,
        model: str = config.GEMINI_MODEL,
        *,
        max_retries: int = config.AI_LLM_MAX_RETRIES,
        base_delay_s: float = config.AI_LLM_BASE_DELAY_S,
        min_interval_s: float = config.AI_LLM_MIN_INTERVAL_S,
        sdk_client=None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self._api_key = api_key
        self.model = model
        self.max_retries = max_retries
        self.base_delay_s = base_delay_s
        self.min_interval_s = min_interval_s
        self._sleep = sleep
        self._last_call = 0.0
        if sdk_client is None:
            from google import genai  # lazy: only needed for real calls

            sdk_client = genai.Client(api_key=api_key)
        self._sdk = sdk_client

    def __repr__(self) -> str:  # never show the key
        return f"GeminiClient(model={self.model!r})"

    def generate(self, prompt: str, system: Optional[str] = None) -> str:
        """Return the model's text. Retries rate limits and transient errors with backoff."""
        from google.genai import types

        cfg = types.GenerateContentConfig(system_instruction=system, temperature=0.0)
        for attempt in range(self.max_retries + 1):
            wait = self.min_interval_s - (time.monotonic() - self._last_call)
            if wait > 0:
                self._sleep(wait)  # stay under the free-tier requests-per-minute limit
            self._last_call = time.monotonic()
            try:
                response = self._sdk.models.generate_content(model=self.model, contents=prompt, config=cfg)
                text = response.text
                if not text:
                    raise LLMError("the model returned an empty response (possibly blocked by safety filters)")
                return text
            except LLMError:
                raise
            except Exception as e:  # SDK errors carry an HTTP status in .code
                message = redact(str(e), self._api_key)
                code = getattr(e, "code", None)
                if code in RETRYABLE_CODES and attempt < self.max_retries:
                    delay = self.base_delay_s * (2 ** attempt) + random.uniform(0, 1)
                    hint = _retry_hint_seconds(message)
                    if hint:
                        delay = max(delay, hint + 1)
                    log.warning("LLM call failed (HTTP %s), retry %d/%d in %.1fs", code, attempt + 1, self.max_retries, delay)
                    self._sleep(delay)
                    self._last_call = time.monotonic()
                    continue
                raise LLMError(f"Gemini request failed (HTTP {code}): {message[:300]}") from None
        raise LLMError("Gemini request failed after retries")  # pragma: no cover


def list_generation_models(api_key: str) -> List[str]:
    """Names of the models this key can call for text generation."""
    from google import genai

    client = genai.Client(api_key=api_key)
    names = []
    for m in client.models.list():
        if "generateContent" in (getattr(m, "supported_actions", None) or []):
            names.append(m.name.replace("models/", ""))
    return sorted(names)
