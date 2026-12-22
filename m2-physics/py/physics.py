"""Source-based Rothermel-inspired spread calculations for the M2 reference."""

from __future__ import annotations

import math
from dataclasses import dataclass

_M_TO_FT = 3.280839895
_M2_TO_FT2 = 0.2048161436
_KG_M3_TO_LB_FT3 = 0.0624279606
_M_INV_TO_FT_INV = 0.3048
_KJ_KG_TO_BTU_LB = 0.429922614
_MPS_TO_FT_MIN = 196.8503937008


@dataclass(frozen=True)
class FuelProperties:
    bed_depth_m: float
    surface_area_volume_m_inv: float
    particle_density_kg_m3: float
    low_heat_content_kj_kg: float
    total_mineral_fraction: float
    effective_mineral_fraction: float
    moisture_extinction_fraction: float
    burn_duration_min: float


FUEL_TABLE = {
    1: FuelProperties(0.20, 5000.0, 512.0, 18600.0, 0.055, 0.010, 0.30, 20.0),
    2: FuelProperties(0.50, 3000.0, 512.0, 18600.0, 0.055, 0.010, 0.25, 45.0),
    3: FuelProperties(1.00, 1500.0, 512.0, 18600.0, 0.055, 0.010, 0.20, 90.0),
}


def _validate_finite(**values: float) -> None:
    for name, value in values.items():
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")


def _properties(fuel_id: int) -> FuelProperties:
    if isinstance(fuel_id, bool) or not isinstance(fuel_id, int):
        raise TypeError("fuel_id must be an integer")
    try:
        return FUEL_TABLE[fuel_id]
    except KeyError as error:
        raise ValueError(f"unknown synthetic fuel_id: {fuel_id}") from error


def head_spread(
    fuel_id: int,
    fuel_load_kg_m2: float,
    moisture_fraction: float,
    wind_speed_ms: float,
    wind_to_deg: float,
    slope_rad: float,
    downslope_aspect_rad: float,
) -> tuple[float, float | None]:
    """Return Rothermel-inspired head rate in m/min and heading bearing."""
    fuel = _properties(fuel_id)
    _validate_finite(
        fuel_load_kg_m2=fuel_load_kg_m2,
        moisture_fraction=moisture_fraction,
        wind_speed_ms=wind_speed_ms,
        wind_to_deg=wind_to_deg,
        slope_rad=slope_rad,
        downslope_aspect_rad=downslope_aspect_rad,
    )
    if fuel_load_kg_m2 < 0.0 or moisture_fraction < 0.0 or wind_speed_ms < 0.0:
        raise ValueError("load, moisture, and wind speed must be nonnegative")
    if not 0.0 <= slope_rad < math.pi / 2.0:
        raise ValueError("slope_rad must be in [0, pi/2)")
    if fuel_load_kg_m2 == 0.0 or moisture_fraction >= fuel.moisture_extinction_fraction:
        return 0.0, None

    w0 = fuel_load_kg_m2 * _M2_TO_FT2
    depth = fuel.bed_depth_m * _M_TO_FT
    sigma = fuel.surface_area_volume_m_inv * _M_INV_TO_FT_INV
    rho_p = fuel.particle_density_kg_m3 * _KG_M3_TO_LB_FT3
    heat = fuel.low_heat_content_kj_kg * _KJ_KG_TO_BTU_LB
    moisture = moisture_fraction
    mineral_effective = fuel.effective_mineral_fraction

    rho_b = w0 / depth
    beta = rho_b / rho_p
    beta_opt = 3.348 * sigma ** -0.8189
    reaction_a = 1.0 / (4.774 * sigma**0.1 - 7.27)
    reaction_max = sigma**1.5 / (495.0 + 0.0594 * sigma**1.5)
    reaction_velocity = (
        reaction_max
        * (beta / beta_opt) ** reaction_a
        * math.exp(reaction_a * (1.0 - beta / beta_opt))
    )
    moisture_ratio = moisture / fuel.moisture_extinction_fraction
    moisture_damping = max(
        0.0,
        1.0
        - 2.59 * moisture_ratio
        + 5.11 * moisture_ratio**2
        - 3.52 * moisture_ratio**3,
    )
    mineral_damping = 0.174 * mineral_effective**-0.19
    # Rothermel (1972) Eq. 24: net fuel loading excludes total inorganic mineral content S_T.
    net_load = w0 * (1.0 - fuel.total_mineral_fraction)
    reaction_intensity = reaction_velocity * net_load * heat * moisture_damping * mineral_damping
    propagating_flux = math.exp(
        (0.792 + 0.681 * math.sqrt(sigma)) * (beta + 0.1)
    ) / (192.0 + 0.2595 * sigma)
    effective_heating = math.exp(-138.0 / sigma)
    heat_ignition = 250.0 + 1116.0 * moisture

    wind_c = 7.47 * math.exp(-0.133 * sigma**0.55)
    wind_b = 0.02526 * sigma**0.54
    wind_e = 0.715 * math.exp(-3.59e-4 * sigma)
    wind_ft_min = wind_speed_ms * _MPS_TO_FT_MIN
    wind_factor = (
        wind_c * wind_ft_min**wind_b * (beta / beta_opt) ** (-wind_e)
        if wind_ft_min > 0.0
        else 0.0
    )
    slope_factor = 5.275 * beta**-0.3 * math.tan(slope_rad) ** 2
    rate_ft_min = (
        reaction_intensity
        * propagating_flux
        * (1.0 + wind_factor + slope_factor)
        / (rho_b * effective_heating * heat_ignition)
    )
    rate_m_min = rate_ft_min / _M_TO_FT
    if not math.isfinite(rate_m_min) or rate_m_min < 0.0:
        raise ValueError("fuel/weather inputs produce an invalid spread rate")

    wind_bearing = math.radians(wind_to_deg % 360.0)
    uphill_bearing = downslope_aspect_rad + math.pi
    east = wind_factor * math.sin(wind_bearing) + slope_factor * math.sin(uphill_bearing)
    north = wind_factor * math.cos(wind_bearing) + slope_factor * math.cos(uphill_bearing)
    if math.hypot(east, north) <= 1e-14:
        return rate_m_min, None
    heading = math.degrees(math.atan2(east, north)) % 360.0
    return rate_m_min, heading


def directional_spread_m_min(
    fuel_id: int,
    fuel_load_kg_m2: float,
    moisture_fraction: float,
    wind_speed_ms: float,
    wind_to_deg: float,
    slope_rad: float,
    downslope_aspect_rad: float,
    spread_bearing_deg: float,
    ellipse_lbr: float,
) -> float:
    """Return a direction-specific rate using the documented ellipse adapter."""
    _validate_finite(spread_bearing_deg=spread_bearing_deg, ellipse_lbr=ellipse_lbr)
    if ellipse_lbr < 1.0:
        raise ValueError("ellipse_lbr must be at least 1")
    head_rate, heading = head_spread(
        fuel_id,
        fuel_load_kg_m2,
        moisture_fraction,
        wind_speed_ms,
        wind_to_deg,
        slope_rad,
        downslope_aspect_rad,
    )
    if heading is None:
        return head_rate
    eccentricity = math.sqrt(1.0 - 1.0 / ellipse_lbr**2)
    angle = math.radians(spread_bearing_deg - heading)
    denominator = 1.0 - eccentricity * math.cos(angle)
    return head_rate * (1.0 - eccentricity) / denominator
