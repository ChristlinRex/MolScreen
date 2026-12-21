"""Daily USD budget guard. In-memory (resets on restart or UTC day change).

On hosts with ephemeral disks this is a first line of defence only; set a spend limit in the
Anthropic console as the hard backstop.
"""

from __future__ import annotations

import threading
from datetime import UTC, datetime


class BudgetExceeded(Exception):
    pass


class DailyBudget:
    def __init__(self, limit_usd: float):
        self.limit = limit_usd
        self._day = self._today()
        self._spent = 0.0
        self._lock = threading.Lock()

    @staticmethod
    def _today() -> str:
        return datetime.now(UTC).strftime("%Y-%m-%d")

    def _roll(self) -> None:
        today = self._today()
        if today != self._day:
            self._day, self._spent = today, 0.0

    def check(self) -> None:
        with self._lock:
            self._roll()
            if self._spent >= self.limit:
                raise BudgetExceeded(f"Daily budget of ${self.limit:.2f} is used up. Try again tomorrow.")

    def add(self, usd: float) -> None:
        with self._lock:
            self._roll()
            self._spent += usd

    @property
    def spent(self) -> float:
        with self._lock:
            self._roll()
            return self._spent
