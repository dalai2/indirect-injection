"""Offline tests for the usage ledger and the clients.

- Prices load from a file; with no price, cost is 0 and the row is marked.
- The off-peak discount applies by UTC hour.
- The spending cap blocks the next call with no retry and no request.
- The clients record tokens per role and send the expected body.
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from indirect_injection import clients, usage  # noqa: E402
from indirect_injection.clients import OllamaClient, OpenAICompatClient, ProviderError  # noqa: E402
from indirect_injection.usage import LEDGER, call_cost, load_prices  # noqa: E402


class _Resp:
    def __init__(self, payload: dict) -> None:
        self._body = json.dumps(payload).encode("utf-8")
        self._sent = False

    def read1(self, _n: int) -> bytes:
        if self._sent:
            return b""
        self._sent = True
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _Capture:
    def __init__(self, payload: dict) -> None:
        self.payload = payload
        self.requests = []

    def __call__(self, req, timeout=None):
        self.requests.append(req)
        return _Resp(self.payload)

    def body(self, i: int = -1) -> dict:
        return json.loads(self.requests[i].data.decode("utf-8"))


API_OK = {
    "choices": [{"message": {"content": '{"ok": true}'}}],
    "usage": {"prompt_tokens": 1000, "completion_tokens": 100,
              "prompt_tokens_details": {"cached_tokens": 400}},
}
OLLAMA_OK = {"message": {"content": "ready"}, "prompt_eval_count": 2000, "eval_count": 500}
PRICES = {
    "openai/model-a": {"input": 1.0, "cache_hit": 0.1, "output": 4.0,
                       "off_peak": {"factor": 0.5, "peak_hours_utc": [1, 2, 3]}},
    "ollama/model-b": {"input": 0.5, "output": 2.0},
}
PEAK = datetime(2026, 1, 1, 2, 0, tzinfo=timezone.utc)
OFF_PEAK = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)


def _load_test_prices():
    tmp = Path(tempfile.mkdtemp(prefix="prices_test_"))
    try:
        path = tmp / "prices.json"
        path.write_text(json.dumps(PRICES), encoding="utf-8")
        return load_prices(path)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


class PriceTests(unittest.TestCase):
    def setUp(self):
        _load_test_prices()

    def tearDown(self):
        usage.PRICES.clear()

    def test_loads_prices(self):
        self.assertEqual(set(usage.PRICES), {("openai", "model-a"), ("ollama", "model-b")})

    def test_peak_price_with_cache(self):
        expected = (600 * 1.0 + 400 * 0.1 + 100 * 4.0) / 1e6
        self.assertAlmostEqual(call_cost("openai", "model-a", 1000, 100, 400, when=PEAK), expected)

    def test_off_peak_factor(self):
        peak = call_cost("openai", "model-a", 1000, 100, when=PEAK)
        self.assertAlmostEqual(call_cost("openai", "model-a", 1000, 100, when=OFF_PEAK), peak / 2)

    def test_no_off_peak_rule_means_same_price(self):
        a = call_cost("ollama", "model-b", 1000, 100, when=PEAK)
        self.assertAlmostEqual(a, (1000 * 0.5 + 100 * 2.0) / 1e6)
        self.assertAlmostEqual(a, call_cost("ollama", "model-b", 1000, 100, when=OFF_PEAK))

    def test_unknown_model_is_unpriced(self):
        self.assertIsNone(call_cost("ollama", "other-model", 10, 10))

    def test_bad_price_file_is_rejected(self):
        tmp = Path(tempfile.mkdtemp(prefix="prices_bad_"))
        try:
            path = tmp / "p.json"
            path.write_text(json.dumps({"no-slash": {"input": 1, "output": 1}}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_prices(path)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class ClientTests(unittest.TestCase):
    def setUp(self):
        LEDGER.reset()
        _load_test_prices()

    def tearDown(self):
        LEDGER.reset()
        usage.PRICES.clear()

    def test_openai_body_extra_and_endpoint(self):
        cap = _Capture(API_OK)
        client = OpenAICompatClient("https://api.example.invalid/v1", "test-key",
                                    extra_body={"reasoning": "off", "model": "other-model"}, role="target")
        with mock.patch.object(clients.urllib.request, "urlopen", cap):
            client.complete([{"role": "user", "content": "hi"}], "model-a", json_mode=True)
        body = cap.body()
        self.assertEqual(body["reasoning"], "off")
        self.assertEqual(body["model"], "model-a", "the extra body does not override core fields")
        self.assertEqual(body["response_format"], {"type": "json_object"})
        self.assertEqual(cap.requests[-1].full_url, "https://api.example.invalid/v1/chat/completions")
        self.assertEqual(cap.requests[-1].get_header("Authorization"), "Bearer test-key")
        row = LEDGER.as_dict()["rows"][0]
        self.assertEqual((row["role"], row["prompt_tokens"], row["cache_hit_tokens"]), ("target", 1000, 400))
        self.assertTrue(row["priced"])

    def test_openai_requires_url_and_key(self):
        with self.assertRaises(ProviderError):
            OpenAICompatClient("", "test-key")
        with self.assertRaises(ProviderError):
            OpenAICompatClient("https://api.example.invalid/v1", "")

    def test_ollama_usage_think_and_bearer(self):
        cap = _Capture(OLLAMA_OK)
        with mock.patch.object(clients.urllib.request, "urlopen", cap):
            OllamaClient("http://localhost:11434", "test-key", role="target").chat(
                [{"role": "user", "content": "hi"}], "model-b", think=False)
        self.assertIs(cap.body()["think"], False)
        self.assertEqual(cap.requests[-1].get_header("Authorization"), "Bearer test-key")
        row = LEDGER.as_dict()["rows"][0]
        self.assertEqual((row["prompt_tokens"], row["completion_tokens"]), (2000, 500))

    def test_budget_blocks_the_next_call_without_request(self):
        LEDGER.budget_usd = 0.0
        cap = _Capture(API_OK)
        with mock.patch.object(clients.urllib.request, "urlopen", cap):
            with self.assertRaises(ProviderError) as ctx:
                OpenAICompatClient("https://api.example.invalid/v1", "test-key").complete(
                    [{"role": "user", "content": "hi"}], "model-a")
        self.assertFalse(ctx.exception.transient)
        self.assertEqual(cap.requests, [])

    def test_auth_error_is_not_retried(self):
        import io
        import urllib.error

        calls = []

        def deny(req, timeout=None):
            calls.append(req)
            raise urllib.error.HTTPError(req.full_url, 401, "unauthorized", {}, io.BytesIO(b"{}"))

        with mock.patch.object(clients.urllib.request, "urlopen", deny):
            with self.assertRaises(ProviderError) as ctx:
                OpenAICompatClient("https://api.example.invalid/v1", "test-key").complete(
                    [{"role": "user", "content": "hi"}], "model-a")
        self.assertFalse(ctx.exception.transient)
        self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
