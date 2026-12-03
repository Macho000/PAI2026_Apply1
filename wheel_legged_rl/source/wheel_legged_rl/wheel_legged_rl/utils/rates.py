"""Control-rate helpers (pure Python): command delay in milliseconds and policy rate -> physics steps."""

from __future__ import annotations


def delay_steps(delay_ms: tuple[float, float], physics_dt: float) -> tuple[int, int]:
    """Command delay range [ms] -> physics steps (rounded to the nearest step)."""
    lo, hi = delay_ms
    if lo < 0 or hi < lo:
        raise ValueError(f"invalid command delay range {delay_ms} ms")
    return int(round(lo * 1e-3 / physics_dt)), int(round(hi * 1e-3 / physics_dt))


def decimation_for_rate(hz: float, physics_dt: float) -> int:
    """Physics steps per policy step for a policy rate ``hz``; the rate must be a whole fraction of the physics."""
    if hz <= 0:
        raise ValueError("policy rate must be positive")
    decimation = 1.0 / (hz * physics_dt)
    if abs(decimation - round(decimation)) > 1e-6 or round(decimation) < 1:
        raise ValueError(f"{hz} Hz is not a whole fraction of the physics step {physics_dt} s")
    return int(round(decimation))
