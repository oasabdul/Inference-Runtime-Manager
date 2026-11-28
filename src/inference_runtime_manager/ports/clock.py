"""Clock port to keep startup polling deterministic in tests."""

from __future__ import annotations

from datetime import datetime
from typing import Protocol


class Clock(Protocol):
    def monotonic(self) -> float:
        """Monotonic seconds."""

    def sleep(self, seconds: float) -> None:
        """Block for at most ``seconds``."""

    def now(self) -> datetime:
        """Timezone-aware UTC timestamp."""
