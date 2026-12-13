"""Read the Mac's state with built-in tools. Parsers are pure and tested.

Each probe returns None when its tool is missing or its output is unknown,
and the policy treats an unknown as the safe answer (lend less).
"""
from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass


@dataclass(frozen=True)
class Reading:
    idle_s: float | None  # seconds since the last keyboard or mouse input
    on_ac: bool | None
    battery_pct: int | None
    total_bytes: int | None
    available_bytes: int | None  # free + inactive + speculative pages
    throttled: bool | None  # thermal or power limit below 100 %
    load: float | None  # 1-minute load average per core


def _run(cmd: list[str]) -> str | None:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=5,
                              check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None


def parse_idle(ioreg: str | None) -> float | None:
    """`ioreg -c IOHIDSystem -d 4` -> seconds. HIDIdleTime is in nanoseconds."""
    if not ioreg:
        return None
    match = re.search(r'"HIDIdleTime"\s*=\s*(\d+)', ioreg)
    return int(match[1]) / 1e9 if match else None


def parse_battery(pmset: str | None) -> tuple[bool | None, int | None]:
    """`pmset -g batt` -> (on AC power, battery percent). Desktops have no battery."""
    if not pmset:
        return None, None
    on_ac = "'AC Power'" in pmset if "Power'" in pmset else None
    match = re.search(r"(\d+)%", pmset)
    return on_ac, int(match[1]) if match else None


def parse_vm_stat(vm_stat: str | None) -> int | None:
    """`vm_stat` -> bytes that could be lent without swapping (free + inactive + speculative)."""
    if not vm_stat:
        return None
    page = re.search(r"page size of (\d+) bytes", vm_stat)
    if not page:
        return None
    pages = 0
    for name in ("Pages free", "Pages inactive", "Pages speculative"):
        match = re.search(rf"{name}:\s+(\d+)\.", vm_stat)
        if match:
            pages += int(match[1])
    return pages * int(page[1])


def parse_thermal(pmset: str | None) -> bool | None:
    """`pmset -g therm` -> True if CPU speed or scheduler limits are below 100."""
    if not pmset:
        return None
    limits = [int(x) for x in re.findall(r"(?:CPU_Speed_Limit|CPU_Scheduler_Limit)\s*=\s*(\d+)",
                                         pmset)]
    if limits:
        return min(limits) < 100
    return "No thermal warning level has been recorded" not in pmset if "thermal" in pmset else None


def read() -> Reading:
    on_ac, battery = parse_battery(_run(["pmset", "-g", "batt"]))
    total = _run(["sysctl", "-n", "hw.memsize"])
    try:
        load = os.getloadavg()[0] / (os.cpu_count() or 1)
    except OSError:
        load = None
    return Reading(
        idle_s=parse_idle(_run(["ioreg", "-c", "IOHIDSystem", "-d", "4"])),
        on_ac=on_ac, battery_pct=battery,
        total_bytes=int(total) if total and total.strip().isdigit() else None,
        available_bytes=parse_vm_stat(_run(["vm_stat"])),
        throttled=parse_thermal(_run(["pmset", "-g", "therm"])),
        load=load)
