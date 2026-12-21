"""Order-independent SplitMix64-style random transforms for M2."""

from __future__ import annotations

import math

_MASK = (1 << 64) - 1
_GAMMA = 0x9E3779B97F4A7C15
_MUL1 = 0xBF58476D1CE4E5B9
_MUL2 = 0x94D049BB133111EB
_UINT64_MAX = _MASK
_UNIFORM_SCALE = 1 << 52


def _uint64(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if not 0 <= value <= _UINT64_MAX:
        raise ValueError(f"{name} must be in [0, 2**64 - 1]")
    return value


def _splitmix64(value: int) -> int:
    z = (value + _GAMMA) & _MASK
    z = ((z ^ (z >> 30)) * _MUL1) & _MASK
    z = ((z ^ (z >> 27)) * _MUL2) & _MASK
    return z ^ (z >> 31)


def noise(seed: int, cell_id: int, step: int, stream_id: int) -> int:
    """Return a deterministic uint64 for a counter tuple."""
    seed = _uint64(seed, "seed")
    cell_id = _uint64(cell_id, "cell_id")
    step = _uint64(step, "step")
    stream_id = _uint64(stream_id, "stream_id")

    value = _splitmix64(seed ^ cell_id)
    value = _splitmix64(value ^ step)
    return _splitmix64(value ^ stream_id)


def uniform(seed: int, cell_id: int, step: int, stream_id: int) -> float:
    """Return an open-interval binary64 uniform value in (0, 1)."""
    mantissa = noise(seed, cell_id, step, stream_id) >> 12
    return (mantissa + 0.5) / _UNIFORM_SCALE


def normal(
    seed: int,
    cell_id: int,
    step: int,
    stream_id_1: int,
    stream_id_2: int,
) -> float:
    """Return one standard normal value using the specified Box-Muller branch."""
    if stream_id_1 == stream_id_2:
        raise ValueError("normal requires two distinct stream IDs")
    u1 = uniform(seed, cell_id, step, stream_id_1)
    u2 = uniform(seed, cell_id, step, stream_id_2)
    return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


def lognormal(
    mu: float,
    sigma: float,
    seed: int,
    cell_id: int,
    step: int,
    stream_id_1: int,
    stream_id_2: int,
) -> float:
    """Return exp(mu + sigma*z), where mu and sigma are in natural-log units."""
    if not math.isfinite(mu):
        raise ValueError("mu must be finite")
    if not math.isfinite(sigma) or sigma < 0.0:
        raise ValueError("sigma must be finite and nonnegative")
    return math.exp(
        mu
        + sigma
        * normal(seed, cell_id, step, stream_id_1, stream_id_2)
    )
