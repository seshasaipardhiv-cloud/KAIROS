"""Mock landscape, weather, scenario, trace, and metrics generators (all tagged simulated)."""

from .mock_runs import (
    DEFAULT_STRATEGIES,
    STRATEGY_EFFECT_DEFAULTS,
    generate_mock_dataset,
    simulate_mock_run,
    splitmix64_noise,
)

__all__ = [
    "DEFAULT_STRATEGIES",
    "STRATEGY_EFFECT_DEFAULTS",
    "generate_mock_dataset",
    "simulate_mock_run",
    "splitmix64_noise",
]
