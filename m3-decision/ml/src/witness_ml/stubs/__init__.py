"""Standalone stubs for m2-physics engine and ArrivalFields until Part C integration."""

from .stub_arrival import generate_stub_arrival_fields
from .stub_engine import StubState, StubWildfireEngine, make_stub_scenario

__all__ = [
    "StubState",
    "StubWildfireEngine",
    "generate_stub_arrival_fields",
    "make_stub_scenario",
]
