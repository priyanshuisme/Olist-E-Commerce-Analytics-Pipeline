import os
from types import SimpleNamespace

import pytest

from src.ai.llm_client import GeminiClient, LLMError, load_api_key, redact

KEY = "AIzaSyFAKEFAKEFAKEFAKEFAKEFAKEFAKE12345"


class ApiError(Exception):
    """Mimics the google-genai APIError: has an HTTP status in .code."""

    def __init__(self, code, message="boom"):
        super().__init__(message)
        self.code = code


class FakeSdk:
    """Stands in for genai.Client: .models.generate_content replays outcomes."""

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0
        self.models = SimpleNamespace(generate_content=self._generate)

    def _generate(self, model, contents, config):
        self.calls += 1
        out = self.outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        return SimpleNamespace(text=out)


def client(outcomes, sleeps, **kw):
    sdk = FakeSdk(outcomes)
    c = GeminiClient(KEY, "test-model", max_retries=kw.pop("max_retries", 3), base_delay_s=1.0,
                     min_interval_s=0, sdk_client=sdk, sleep=sleeps.append, **kw)
    return c, sdk


def test_success_needs_no_retry():
    sleeps = []
    c, sdk = client(["SELECT 1"], sleeps)
    assert c.generate("q") == "SELECT 1" and sdk.calls == 1 and sleeps == []


def test_rate_limit_is_retried_with_growing_backoff():
    sleeps = []
    c, sdk = client([ApiError(429), ApiError(429), "ok"], sleeps)
    assert c.generate("q") == "ok"
    assert sdk.calls == 3 and len(sleeps) == 2
    assert 1.0 <= sleeps[0] < 2.1 and 2.0 <= sleeps[1] < 3.1  # 1s then 2s, plus up to 1s jitter


def test_server_errors_are_retried_too():
    sleeps = []
    c, sdk = client([ApiError(503), "ok"], sleeps)
    assert c.generate("q") == "ok" and sdk.calls == 2


def test_gives_up_after_max_retries():
    sleeps = []
    c, sdk = client([ApiError(429)] * 4, sleeps, max_retries=3)
    with pytest.raises(LLMError, match="429"):
        c.generate("q")
    assert sdk.calls == 4 and len(sleeps) == 3  # first try + 3 retries


def test_non_retryable_error_fails_immediately():
    sleeps = []
    c, sdk = client([ApiError(400, "bad request")], sleeps)
    with pytest.raises(LLMError, match="400"):
        c.generate("q")
    assert sdk.calls == 1 and sleeps == []


def test_retry_after_hint_in_the_error_is_honoured():
    sleeps = []
    c, _ = client([ApiError(429, "quota exceeded. Please retry in 20.5s."), "ok"], sleeps)
    c.generate("q")
    assert sleeps[0] >= 21.5


def test_empty_response_is_an_error():
    c, _ = client([""], [])
    with pytest.raises(LLMError, match="empty"):
        c.generate("q")


def test_api_key_never_appears_in_errors_or_repr():
    c, _ = client([ApiError(401, f"invalid key {KEY} supplied")], [])
    with pytest.raises(LLMError) as exc:
        c.generate("q")
    assert KEY not in str(exc.value) and "[REDACTED]" in str(exc.value)
    assert KEY not in repr(c) and KEY not in str(c)


def test_redact_removes_the_secret_and_key_shaped_strings():
    assert KEY not in redact(f"key={KEY}", KEY)
    assert "AIza" not in redact("token AIzaSyDIFFERENTKEYDIFFERENTKEY123456 here", None)


@pytest.fixture
def clean_env():
    os.environ.pop("GEMINI_API_KEY", None)
    yield
    os.environ.pop("GEMINI_API_KEY", None)


def test_load_api_key_reads_the_env_file(tmp_path, clean_env):
    env = tmp_path / ".env"
    env.write_text(f"GEMINI_API_KEY={KEY}\n")
    assert load_api_key(env) == KEY


def test_load_api_key_missing_or_placeholder_raises_a_helpful_error(tmp_path, clean_env):
    with pytest.raises(LLMError, match=r"\.env"):
        load_api_key(tmp_path / "does_not_exist.env")
    os.environ.pop("GEMINI_API_KEY", None)
    (tmp_path / ".env").write_text("GEMINI_API_KEY=your-api-key-here\n")
    with pytest.raises(LLMError):
        load_api_key(tmp_path / ".env")
