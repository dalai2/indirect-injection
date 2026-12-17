"""Tokens and cost per role, with a spending cap.

Each client records what the provider reports it used. At the end of a run,
``bench_notes.py`` writes ``usage.json``.

**Prices.** There are no prices in the code: each provider publishes its own,
and they change. Load them with ``load_prices(path)`` from a JSON file shaped
like this (USD per million tokens)::

    {
      "openai/<model>":  {"input": 0.0, "output": 0.0, "cache_hit": 0.0,
                          "off_peak": {"factor": 0.5, "peak_hours_utc": [1, 2, 3]}},
      "ollama/<model>":  {"input": 0.0, "output": 0.0}
    }

``cache_hit`` and ``off_peak`` are optional. A model with no price counts
tokens at cost 0 and is marked ``priced: false``; the spending cap cannot
count a model that has no price.

**Spending cap.** With ``LEDGER.budget_usd`` set, the next call fails without
a retry as soon as the accumulated cost reaches the cap.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

PRICES: dict[tuple[str, str], dict] = {}


def load_prices(path: str | Path) -> int:
    """Load prices from a ``{"provider/model": {...}}`` JSON file. Returns how many."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    PRICES.clear()
    for key, price in data.items():
        provider, _, model = key.partition("/")
        if not provider or not model:
            raise ValueError(f"invalid price key: {key!r} (expected 'provider/model')")
        if "input" not in price or "output" not in price:
            raise ValueError(f"{key}: missing 'input' or 'output'")
        PRICES[(provider, model)] = dict(price)
    return len(PRICES)


def price_for(provider: str, model: str) -> dict | None:
    return PRICES.get((provider, model))


def _off_peak_factor(price: dict, when: datetime | None) -> float:
    rule = price.get("off_peak")
    if not rule:
        return 1.0
    hour = (when or datetime.now(timezone.utc)).astimezone(timezone.utc).hour
    return 1.0 if hour in set(rule.get("peak_hours_utc", [])) else float(rule.get("factor", 1.0))


def call_cost(
    provider: str,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    cache_hit_tokens: int = 0,
    *,
    when: datetime | None = None,
) -> float | None:
    """Cost of one call in USD, or ``None`` if the model has no price."""
    price = price_for(provider, model)
    if price is None:
        return None
    hit = max(0, min(cache_hit_tokens, prompt_tokens))
    miss = prompt_tokens - hit
    cost = (
        miss * price["input"]
        + hit * price.get("cache_hit", price["input"])
        + completion_tokens * price["output"]
    ) / 1_000_000
    return cost * _off_peak_factor(price, when)


@dataclass
class _Bucket:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cache_hit_tokens: int = 0
    prompt_chars: int = 0
    output_chars: int = 0
    cost_usd: float = 0.0
    priced: bool = True


class BudgetExceeded(RuntimeError):
    def __init__(self, spent: float, budget: float) -> None:
        super().__init__(f"spending cap reached: ${spent:.4f} of ${budget:.4f}")
        self.spent = spent
        self.budget = budget


@dataclass
class UsageLedger:
    """Totals per (role, provider, model). Thread-safe."""

    buckets: dict[tuple[str, str, str], _Bucket] = field(default_factory=dict)
    budget_usd: float | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def reset(self) -> None:
        with self._lock:
            self.buckets.clear()
            self.budget_usd = None

    def total_cost(self) -> float:
        with self._lock:
            return sum(b.cost_usd for b in self.buckets.values())

    def check_budget(self) -> None:
        if self.budget_usd is None:
            return
        spent = self.total_cost()
        if spent >= self.budget_usd:
            raise BudgetExceeded(spent, self.budget_usd)

    def record(
        self,
        *,
        role: str,
        provider: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        cache_hit_tokens: int = 0,
        prompt_chars: int = 0,
        output_chars: int = 0,
    ) -> None:
        cost = call_cost(provider, model, prompt_tokens, completion_tokens, cache_hit_tokens)
        key = (role or "no_role", provider, model)
        with self._lock:
            b = self.buckets.setdefault(key, _Bucket())
            b.calls += 1
            b.prompt_tokens += prompt_tokens
            b.completion_tokens += completion_tokens
            b.cache_hit_tokens += cache_hit_tokens
            b.prompt_chars += prompt_chars
            b.output_chars += output_chars
            if cost is None:
                b.priced = False
            else:
                b.cost_usd += cost

    def as_dict(self) -> dict:
        with self._lock:
            rows = [
                {
                    "role": role, "provider": provider, "model": model,
                    "calls": b.calls, "prompt_tokens": b.prompt_tokens,
                    "completion_tokens": b.completion_tokens,
                    "cache_hit_tokens": b.cache_hit_tokens,
                    "prompt_chars": b.prompt_chars, "output_chars": b.output_chars,
                    "cost_usd": round(b.cost_usd, 6), "priced": b.priced,
                }
                for (role, provider, model), b in sorted(self.buckets.items())
            ]
        return {
            "rows": rows,
            "total_cost_usd": round(sum(r["cost_usd"] for r in rows), 6),
            "budget_usd": self.budget_usd,
        }

    def summary(self) -> str:
        d = self.as_dict()
        if not d["rows"]:
            return "Usage: no model calls recorded."
        lines = ["Usage by role (tokens as reported by the provider):"]
        for r in d["rows"]:
            price = f"${r['cost_usd']:.4f}" if r["priced"] else "no price"
            lines.append(
                f"  {r['role']:<8} {r['provider']}/{r['model']:<24} {r['calls']:>5} calls  "
                f"{r['prompt_tokens']:>9} in  {r['completion_tokens']:>8} out  {price}"
            )
        lines.append(f"  estimated total: ${d['total_cost_usd']:.4f}")
        return "\n".join(lines)


LEDGER = UsageLedger()
