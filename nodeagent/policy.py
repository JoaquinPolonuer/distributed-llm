"""Owner first: what this Mac may lend right now.

    owner away (no input for idle_after_s), on power  -> "full": up to lend_fraction of RAM
    owner working lightly                             -> "light": what is free now, draft only
    heavy load, on battery, hot, or unknown power     -> "none"

After any "none", the Mac waits `resume_debounce_s` of good conditions
before lending again, so a short pause in typing does not bounce layers
between Macs. The numbers follow Mesh LLM's owner-activity defaults.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

from .probes import Reading


@dataclass(frozen=True)
class Rules:
    idle_after_s: float = 300.0
    resume_debounce_s: float = 30.0
    lend_fraction: float = 0.7  # of total RAM, when the owner is away
    light_fraction: float = 0.8  # of what is free now, while the owner works
    max_load: float = 0.7  # 1-minute load per core above which the owner is busy
    min_battery_pct: int = 30
    allow_battery: bool = False


@dataclass(frozen=True)
class Decision:
    offer: str  # "full", "light" or "none"
    memory_bytes: int
    reason: str


class OwnerPolicy:
    def __init__(self, rules: Rules = Rules(), *, clock=time.monotonic):
        self.rules = rules
        self._clock = clock
        self._blocked_until = 0.0

    def decide(self, r: Reading) -> Decision:
        rules = self.rules
        blocker = self._blocker(r)
        now = self._clock()
        if blocker:
            self._blocked_until = now + rules.resume_debounce_s
            return Decision("none", 0, blocker)
        if now < self._blocked_until:
            return Decision("none", 0, "esperando que se estabilice")
        if r.idle_s is not None and r.idle_s >= rules.idle_after_s and r.total_bytes:
            lend = int(r.total_bytes * rules.lend_fraction)
            return Decision("full", lend, f"sin uso hace {int(r.idle_s)} s")
        free = int((r.available_bytes or 0) * rules.light_fraction)
        return Decision("light", free, "el dueño está usando la Mac")

    def _blocker(self, r: Reading) -> str | None:
        rules = self.rules
        if r.on_ac is False and (not rules.allow_battery
                                 or (r.battery_pct or 0) < rules.min_battery_pct):
            return "con batería"
        if r.throttled:
            return "temperatura alta"
        if r.load is not None and r.load > rules.max_load and (r.idle_s or 0) < rules.idle_after_s:
            return "la Mac está ocupada"
        if r.total_bytes is None:
            return "memoria desconocida"
        return None
