"""Regenerate the static RNG vectors from the written specification."""

import json
import math
from pathlib import Path

MASK = (1 << 64) - 1
GAMMA = 0x9E3779B97F4A7C15
MUL1 = 0xBF58476D1CE4E5B9
MUL2 = 0x94D049BB133111EB
GOLDEN = 0x9E3779B97F4A7C15


def reference_noise(seed: int, cell_id: int, step: int, stream_id: int) -> int:
    def mix(value: int) -> int:
        value = (value + GAMMA) & MASK
        value = ((value ^ (value >> 30)) * MUL1) & MASK
        value = ((value ^ (value >> 27)) * MUL2) & MASK
        return value ^ (value >> 31)

    value = mix(seed ^ cell_id)
    value = mix(value ^ step)
    return mix(value ^ stream_id)


def reference_uniform(seed: int, cell_id: int, step: int, stream_id: int) -> float:
    mantissa = reference_noise(seed, cell_id, step, stream_id) >> 12
    return (mantissa + 0.5) / (1 << 52)


def make_row(index: int) -> dict[str, object]:
    if index == 0:
        seed, cell_id, step, stream_id = 0, 0, 0, 0
    elif index == 1:
        seed, cell_id, step, stream_id = MASK, MASK, MASK, MASK
    else:
        seed = (index * GOLDEN) & MASK
        cell_id = (index * 0xD1342543DE82EF95) & MASK
        step = (index * 0x94D049BB133111EB) & MASK
        stream_id = index & 0xFFFF

    stream_a = 0x10000 + index * 2
    stream_b = stream_a + 1
    mu = ((index % 13) - 6) / 4.0
    sigma = (index % 9) / 10.0
    u1 = reference_uniform(seed, cell_id, step, stream_a)
    u2 = reference_uniform(seed, cell_id, step, stream_b)
    z = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
    value = math.exp(mu + sigma * z)
    return {
        "seed": seed,
        "cell_id": cell_id,
        "step": step,
        "stream_id": stream_id,
        "uint64": reference_noise(seed, cell_id, step, stream_id),
        "uniform_hex": reference_uniform(seed, cell_id, step, stream_id).hex(),
        "normal_streams": [stream_a, stream_b],
        "normal": z,
        "lognormal_mu": mu,
        "lognormal_sigma": sigma,
        "lognormal": value,
    }


def main() -> None:
    destination = Path(__file__).resolve().parents[1] / "spec" / "rng_vectors.json"
    rows = [make_row(index) for index in range(1024)]
    destination.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
