"""Single canonical machine-readable definition of contracts/CONTRACT_v0.1.md."""

from __future__ import annotations

CONTRACT_VERSION = "0.1"

PROVENANCE_TAGS = ("observed", "derived", "forecast", "simulated")
ACTION_KINDS = ("move", "build_line", "drop", "direct_attack", "observe", "hold")
SIM_STATE_ENUM = {
    0: "unburned",
    1: "burning",
    2: "burned",
    3: "contained",
    4: "non-burnable",
}

LANDSCAPE_FIELDS: dict[str, tuple[str, str]] = {
    "elevation_m": ("float32", "Terrain elevation (m)"),
    "slope_rad": ("float32", "Slope angle (rad)"),
    "aspect_rad": ("float32", "Downslope azimuth (0=N clockwise, rad)"),
    "fuel_id": ("int16", "Fuel class identifier"),
    "fuel_load_kgm2": ("float32", "Fuel load (kg/m^2)"),
    "canopy_cover": ("float32", "[0, 1]"),
    "m_dead": ("float32", "Dead fuel moisture (fraction of dry weight)"),
    "road_mask": ("uint8", "Road mask"),
    "water_mask": ("uint8", "Water mask"),
    "valid_mask": ("uint8", "Valid cell mask"),
    "asset_value": ("float32", "Asset value per cell"),
    "trust": ("float32", "[0, 1] (1 = fully trusted)"),
}

WEATHER_FIELDS: dict[str, tuple[str, str]] = {
    "t_min": ("float64", "Time in minutes"),
    "wind_speed_ms": ("float32", "Wind speed (m/s)"),
    "wind_to_deg": ("float32", "Direction air moves toward (0=N clockwise)"),
    "temp_c": ("float32", "Temperature (C)"),
    "rh_pct": ("float32", "Relative humidity (%)"),
    "precip_mm": ("float32", "Precipitation (mm)"),
}

SIM_STATE_FIELDS: dict[str, tuple[str, str]] = {
    "state": ("int8", "{0 unburned, 1 burning, 2 burned, 3 contained, 4 non-burnable}"),
    "arrival_min": ("float32", "inf if unburned"),
    "burnout_min": ("float32", "Burnout time (min)"),
    "suppression": ("float32", "[0, 1] (>=1 acts as firebreak)"),
    "ros_mult": ("float32", "Rate-of-spread multiplier"),
    "moist_boost": ("float32", "Moisture boost"),
    "fuel_remaining": ("float32", "Remaining fuel"),
}

ARRIVAL_REQUIRED_FIELDS: dict[str, tuple[str, str]] = {
    "p20_min": ("float32", "20th-percentile arrival time (min)"),
    "p50_min": ("float32", "50th-percentile arrival time (min)"),
    "p80_min": ("float32", "80th-percentile arrival time (min)"),
    "burn_prob": ("float32", "Burn probability"),
}

ARRIVAL_OPTIONAL_FIELDS: dict[str, tuple[str, str]] = {
    "path_betweenness": ("float32", "Path betweenness (optional)"),
}

METRICS_FIELDS: dict[str, tuple[str, str]] = {
    "burned_ha": ("float64", "Total burned area (ha)"),
    "t_contain_min": ("float64|null", "Containment time (min) or null if right-censored"),
    "water_units": ("float64", "Water units expended"),
    "line_cells": ("int64", "Fireline cells constructed"),
    "travel_km": ("float64", "Total unit travel distance (km)"),
    "assets_lost": ("float64", "Assets lost"),
    "J": ("float64", "Composite objective value"),
    "run_hash": ("string", "sha256 of little-endian state_t then arrival_min"),
}

JSON_SCHEMAS: dict[str, dict] = {
    "landscape_meta": {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "witness/v0.1/landscape_meta.schema.json",
        "title": "LandscapeMeta",
        "type": "object",
        "minProperties": 1,
        "additionalProperties": {
            "type": "object",
            "required": ["source", "native_res_m", "timestamp", "quality", "tag"],
            "properties": {
                "source": {"type": "string", "minLength": 1},
                "native_res_m": {"type": "number", "exclusiveMinimum": 0},
                "timestamp": {"type": "string", "minLength": 1},
                "quality": {"type": "string"},
                "tag": {"type": "string", "enum": list(PROVENANCE_TAGS)},
            },
            "additionalProperties": True,
        },
    },
    "scenario": {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "witness/v0.1/scenario.schema.json",
        "title": "Scenario",
        "type": "object",
        "required": ["id", "seed", "config", "ignitions", "landscape_path", "weather_path", "units"],
        "properties": {
            "id": {"type": "string", "minLength": 1},
            "seed": {"type": "integer", "minimum": 0, "maximum": 18446744073709551615},
            "config": {
                "type": "object",
                "required": ["grid"],
                "properties": {
                    "grid": {
                        "type": "object",
                        "required": ["rows", "cols", "cell_m", "dt_min"],
                        "properties": {
                            "rows": {"type": "integer", "minimum": 1},
                            "cols": {"type": "integer", "minimum": 1},
                            "cell_m": {"type": "number", "exclusiveMinimum": 0},
                            "dt_min": {"type": "number", "exclusiveMinimum": 0},
                        },
                        "additionalProperties": True,
                    },
                    "fire": {"type": "object"},
                    "spotting": {"type": "object"},
                    "noise": {"type": "object"},
                    "objective": {"type": "object"},
                },
                "additionalProperties": True,
            },
            "ignitions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["row", "col", "t_min"],
                    "properties": {
                        "row": {"type": "integer", "minimum": 0},
                        "col": {"type": "integer", "minimum": 0},
                        "t_min": {"type": "number", "minimum": 0},
                    },
                    "additionalProperties": False,
                },
            },
            "landscape_path": {"type": "string", "minLength": 1},
            "weather_path": {"type": "string", "minLength": 1},
            "units": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["type", "count", "start_rc"],
                    "properties": {
                        "type": {"type": "string", "minLength": 1},
                        "count": {"type": "integer", "minimum": 1},
                        "start_rc": {
                            "type": "array",
                            "prefixItems": [
                                {"type": "integer", "minimum": 0},
                                {"type": "integer", "minimum": 0},
                            ],
                            "minItems": 2,
                            "maxItems": 2,
                        },
                    },
                    "additionalProperties": True,
                },
            },
        },
        "additionalProperties": True,
    },
    "actions": {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "witness/v0.1/actions.schema.json",
        "title": "Actions",
        "type": "array",
        "items": {
            "type": "object",
            "required": ["unit_id", "kind", "cells", "amount"],
            "properties": {
                "unit_id": {"type": "integer", "minimum": 0},
                "kind": {"type": "string", "enum": list(ACTION_KINDS)},
                "cells": {
                    "type": "array",
                    "items": {
                        "type": "array",
                        "prefixItems": [
                            {"type": "integer", "minimum": 0},
                            {"type": "integer", "minimum": 0},
                        ],
                        "minItems": 2,
                        "maxItems": 2,
                    },
                },
                "amount": {"type": "number", "minimum": 0},
            },
            "additionalProperties": False,
        },
    },
    "trace_meta": {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "witness/v0.1/trace_meta.schema.json",
        "title": "TraceMeta",
        "type": "object",
        "required": ["seed", "config_hash", "run_hash"],
        "properties": {
            "seed": {"type": "integer", "minimum": 0, "maximum": 18446744073709551615},
            "config_hash": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
            "run_hash": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
        },
        "additionalProperties": True,
    },
    "observation": {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "witness/v0.1/observation.schema.json",
        "title": "Observation",
        "type": "object",
        "required": ["sensor", "t_min_acquired", "latency_min", "footprint_m", "mask", "values", "quality"],
        "properties": {
            "sensor": {"type": "string", "minLength": 1},
            "t_min_acquired": {"type": "number"},
            "latency_min": {"type": "number", "minimum": 0},
            "footprint_m": {"type": "number", "exclusiveMinimum": 0},
            "mask": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "array",
                    "minItems": 1,
                    "items": {"type": "integer", "enum": [0, 1]},
                },
            },
            "values": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "array",
                    "minItems": 1,
                    "items": {"type": ["number", "null"]},
                },
            },
            "quality": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "array",
                    "minItems": 1,
                    "items": {"type": "number", "minimum": 0, "maximum": 1},
                },
            },
        },
        "additionalProperties": True,
    },
    "metrics": {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "witness/v0.1/metrics.schema.json",
        "title": "Metrics",
        "type": "object",
        "required": [
            "burned_ha",
            "t_contain_min",
            "water_units",
            "line_cells",
            "travel_km",
            "assets_lost",
            "J",
            "run_hash",
        ],
        "properties": {
            "burned_ha": {"type": "number", "minimum": 0},
            "t_contain_min": {"type": ["number", "null"], "minimum": 0},
            "water_units": {"type": "number", "minimum": 0},
            "line_cells": {"type": "integer", "minimum": 0},
            "travel_km": {"type": "number", "minimum": 0},
            "assets_lost": {"type": "number", "minimum": 0},
            "J": {"type": "number"},
            "run_hash": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
        },
        "additionalProperties": True,
    },
}
