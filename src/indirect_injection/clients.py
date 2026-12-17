"""Minimal HTTP clients (standard library only).

- ``OpenAICompatClient``: any API compatible with ``/chat/completions``.
- ``OllamaClient``: ``/api/chat`` on an Ollama server (local or elsewhere).

Both record tokens in ``usage.LEDGER`` and respect its spending cap.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any

from .usage import LEDGER, BudgetExceeded

# A 429 or a 5xx is retried; a 401 or a 402 is not.
_TRANSIENT_HTTP = frozenset({408, 409, 425, 429, 500, 502, 503, 504})
_MAX_BODY_BYTES = 64 * 1024 * 1024
_READ_TIMEOUT = 120


class ProviderError(RuntimeError):
    """A provider error. ``transient`` says whether a retry is worth it."""

    def __init__(self, message: str, *, transient: bool = True) -> None:
        super().__init__(message)
        self.transient = transient


def _http_error(who: str, exc: urllib.error.HTTPError) -> ProviderError:
    detail = exc.read().decode("utf-8", "replace")[:400]
    if exc.code == 401:
        return ProviderError(f"{who} rejected the key (HTTP 401).", transient=False)
    if exc.code == 402 or "balance" in detail.lower():
        return ProviderError(f"{who} is out of credit (HTTP {exc.code}).", transient=False)
    return ProviderError(f"{who} HTTP {exc.code}: {detail}", transient=exc.code in _TRANSIENT_HTTP)


def _read_body(response, deadline: float) -> bytes:
    """Read the body under a total deadline, not just a socket timeout.

    ``urlopen(timeout=...)`` bounds each socket operation; if the server keeps
    sending bytes, it never expires. ``read1`` avoids waiting to fill a large
    buffer.
    """
    chunks: list[bytes] = []
    total = 0
    while True:
        if deadline - time.monotonic() <= 0:
            raise TimeoutError("read deadline exceeded")
        try:
            chunk = response.read1(64 * 1024)
        except (TimeoutError, OSError) as e:
            raise TimeoutError(f"read interrupted: {e}") from e
        if not chunk:
            break
        chunks.append(chunk)
        total += len(chunk)
        if total > _MAX_BODY_BYTES:
            raise TimeoutError("response too large")
    return b"".join(chunks)


def _check_budget() -> None:
    try:
        LEDGER.check_budget()
    except BudgetExceeded as e:
        raise ProviderError(str(e), transient=False) from e


def _post_json(who: str, url: str, body: dict, headers: dict, timeout: int) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
    )
    deadline = time.monotonic() + timeout
    try:
        with urllib.request.urlopen(req, timeout=min(timeout, _READ_TIMEOUT)) as r:
            raw = _read_body(r, deadline)
        return json.loads(raw.decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        raise _http_error(who, e) from e
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise ProviderError(f"{who} unreachable or timed out: {e}") from e
    except json.JSONDecodeError as e:
        raise ProviderError(f"{who} returned something that is not JSON: {e}") from e


def _with_retry(fn, attempts: int = 3):
    last: Exception | None = None
    for i in range(attempts):
        try:
            return fn()
        except ProviderError as e:
            last = e
            if not e.transient or i == attempts - 1:
                break
            time.sleep(2 * (i + 1))
    assert last is not None
    raise last


# ---------------------------------------------------------------------------
class OpenAICompatClient:
    """An OpenAI-compatible ``/chat/completions`` API.

    ``base_url`` is the base (``https://.../v1`` or similar) or the full
    endpoint. ``extra_body`` is added to every request without overriding the
    core fields (for example, whatever reasoning control the provider uses).
    """

    provider = "openai"

    def __init__(
        self,
        base_url: str,
        api_key: str,
        *,
        extra_body: dict[str, Any] | None = None,
        role: str = "",
    ) -> None:
        if not base_url:
            raise ProviderError("missing API base URL", transient=False)
        if not api_key:
            raise ProviderError("missing API key", transient=False)
        url = base_url.rstrip("/")
        self.base_url = url if url.endswith("/chat/completions") else url + "/chat/completions"
        self.api_key = api_key
        self.extra_body = dict(extra_body or {})
        self.role = role

    def complete(
        self,
        messages: list[dict[str, Any]],
        model: str,
        *,
        temperature: float | None = None,
        max_tokens: int = 4096,
        json_mode: bool = False,
        timeout: int = 300,
    ) -> str:
        _check_budget()
        body: dict[str, Any] = {"model": model, "messages": messages, "max_tokens": max_tokens}
        if temperature is not None:
            body["temperature"] = temperature
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        for key, value in self.extra_body.items():
            body.setdefault(key, value)
        headers = {"Authorization": "Bearer " + self.api_key}
        data = _with_retry(lambda: _post_json("API", self.base_url, body, headers, timeout))
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as e:
            raise ProviderError(f"unexpected API response: {str(data)[:300]}") from e
        text = str(content).strip() if content is not None else ""
        usage = data.get("usage") or {}
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        LEDGER.record(
            role=self.role, provider=self.provider, model=model,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            cache_hit_tokens=int(cached),
            prompt_chars=sum(len(str(m.get("content", ""))) for m in messages),
            output_chars=len(text),
        )
        return text


# ---------------------------------------------------------------------------
class OllamaClient:
    """Ollama's ``/api/chat``. No key when local; with a key it sends ``Bearer``."""

    provider = "ollama"

    def __init__(self, base_url: str = "http://localhost:11434", api_key: str = "", *, role: str = "") -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = (api_key or "").strip()
        self.role = role

    def chat(
        self,
        messages: list[dict[str, Any]],
        model: str,
        *,
        temperature: float | None = None,
        json_mode: bool = False,
        think: bool | None = None,
        timeout: int = 600,
    ) -> str:
        _check_budget()
        body: dict[str, Any] = {"model": model, "messages": messages, "stream": False}
        if temperature is not None:
            body["options"] = {"temperature": temperature}
        if think is not None:
            body["think"] = think
        if json_mode:
            body["format"] = "json"
        headers = {"Authorization": "Bearer " + self.api_key} if self.api_key else {}
        data = _with_retry(lambda: _post_json("Ollama", self.base_url + "/api/chat", body, headers, timeout))
        content = str((data.get("message") or {}).get("content") or "").strip()
        LEDGER.record(
            role=self.role, provider=self.provider, model=model,
            prompt_tokens=int(data.get("prompt_eval_count") or 0),
            completion_tokens=int(data.get("eval_count") or 0),
            prompt_chars=sum(len(str(m.get("content", ""))) for m in messages),
            output_chars=len(content),
        )
        return content
