"""Hard spending guard for paid (OpenRouter) requests, with a persistent ledger.

Rules:
- every request is checked against the budget BEFORE it is sent, using a
  deliberately high cost estimate;
- every attempt is written to the ledger, including failures and retries
  (a failed attempt is charged at its estimate, since it may have been billed);
- spending counts the provider's actual cost when reported, else the estimate;
- new requests stop once  spent + estimate > max - reserve.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path


class BudgetExceeded(RuntimeError):
    pass


def estimate_tokens(text: str) -> int:
    """Upper-bound style estimate: ~2 characters per token plus fixed overhead."""
    return math.ceil(len(text) / 2) + 400


def estimate_cost(input_text: str, price_in_per_mtok: float, max_output_tokens: int = 0, price_out_per_mtok: float = 0.0) -> float:
    return (estimate_tokens(input_text) * price_in_per_mtok + max_output_tokens * price_out_per_mtok) / 1_000_000


class BudgetGuard:
    def __init__(self, ledger_path, max_usd: float, reserve_usd: float):
        self.path = Path(ledger_path)
        self.max_usd = float(max_usd)
        self.reserve_usd = float(reserve_usd)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def limit(self) -> float:
        return self.max_usd - self.reserve_usd

    def entries(self) -> list[dict]:
        if not self.path.exists():
            return []
        with open(self.path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def spent(self) -> float:
        total = 0.0
        for e in self.entries():
            actual = e.get("actual_usd")
            total += actual if actual is not None else e.get("estimated_usd", 0.0)
        return total

    def remaining(self) -> float:
        return self.limit - self.spent()

    def check(self, estimated_usd: float) -> None:
        """Raise before sending if the next request could pass the limit.

        The projected cost is the larger of the estimate and the most expensive
        request actually billed so far, so an estimate that turns out too low
        cannot let spending run past the limit one request at a time.
        """
        entries = self.entries()
        spent = sum(e["actual_usd"] if e.get("actual_usd") is not None else e.get("estimated_usd", 0.0) for e in entries)
        worst = max((e["actual_usd"] for e in entries if e.get("actual_usd") is not None), default=0.0)
        projected = max(estimated_usd, worst)
        if spent + projected > self.limit + 1e-12:
            raise BudgetExceeded(
                f"budget stop: spent ${spent:.6f} + projected ${projected:.6f} "
                f"would pass the limit ${self.limit:.2f} (max ${self.max_usd:.2f}, reserve ${self.reserve_usd:.2f})"
            )

    def record(self, *, model: str, purpose: str, estimated_usd: float, actual_usd, ok: bool, note: str = "") -> None:
        entry = {
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "model": model,
            "purpose": purpose,
            "estimated_usd": estimated_usd,
            "actual_usd": actual_usd,
            "ok": ok,
            "note": note,
        }
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
