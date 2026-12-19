"""Real-event schema loaders and Track A observation-space scorer (S8)."""

from .loaders import EventRecord, load_event_dataset, make_synthetic_event_standins
from .scoring import (
    compute_calibration,
    score_event_track_a,
    split_events_disjoint,
    split_events_forward_in_time,
)

__all__ = [
    "EventRecord",
    "compute_calibration",
    "load_event_dataset",
    "make_synthetic_event_standins",
    "score_event_track_a",
    "split_events_disjoint",
    "split_events_forward_in_time",
]
