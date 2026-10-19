"""Known faults of the released sessions: stretches in which the data cannot be used with the labels.

``nerve/data/session_quality.json`` lists, per session and stream, the intervals (seconds after the
first RGB frame, the clock of the labels) in which

* ``labels``    the RGB video is frozen (for 1 s or longer) or shows the same frame six or more times in a row
                (100 ms or longer), so the labels show an earlier scene,
* ``davis``     the DAVIS346 delivered no events for 0.2 s or longer although the scene moved,
* ``ti_radar``  the TI radar lost frames for 0.2 s or longer (its frame sequence numbers jump), so there are
                no radar data.

Dataset generation leaves these stretches out (template key ``skip_invalid_intervals``, default true).
"""

from __future__ import annotations

import json
from importlib.resources import files
from typing import Iterable

_QUALITY: dict | None = None


def _load() -> dict:
    global _QUALITY
    if _QUALITY is None:
        _QUALITY = json.loads(files("nerve.data").joinpath("session_quality.json").read_text(encoding="utf-8"))
    return _QUALITY


def invalid_intervals(session: str, streams: Iterable[str]) -> list[tuple[float, float]]:
    """Sorted intervals ``(start_s, end_s)`` of ``session`` in which the labels or one of ``streams``
    (``"davis"``, ``"prophesee"``, ``"ti_radar"``, ...) cannot be used. Unknown sessions have none."""
    entry = _load()["sessions"].get(session, {})
    out = [tuple(iv) for key in {"labels", *streams} for iv in entry.get(key, [])]
    return sorted(out)


def overlaps(intervals: list[tuple[float, float]], start_s: float, end_s: float) -> bool:
    """True if ``[start_s, end_s]`` touches one of ``intervals``."""
    return any(a < end_s and b > start_s for a, b in intervals)
