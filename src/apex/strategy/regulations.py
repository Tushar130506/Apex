"""Race-specific tyre rules the simulator must respect.

Pirelli sets a maximum stint length at some races for tyre safety. Laps a
set ran earlier in the weekend count towards it.
"""
from __future__ import annotations

# race_id -> most laps one set of tyres may run in the race.
STINT_LIMITS: dict[str, int] = {
    "2025_23": 25,   # Qatar 2025
    "2026_22": 27,   # Qatar 2026
}


def max_stint_laps(race_id: str) -> int | None:
    return STINT_LIMITS.get(race_id)
