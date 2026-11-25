#!/usr/bin/env python3
"""Hourly quasi-steady-state dry-cooler model for data-centre heat rejection.

Derived from the supplied DryCooler_Modelling_Report.tex, Sections 3-9:
* Crossflow (both fluids unmixed) epsilon-NTU model.
* Nominal UA obtained by numerical inversion of the crossflow correlation.
* Buildings-derived water/air heat-transfer conductance corrections.
* Four supervisory modes: off, minimum-speed cycling, variable speed, full speed.
* Fan electricity P_fan = operating_fraction * P_nom * fan_speed**3.

The original notebook's CHILLER and WHR models remain external to this module.
Only the dry cooler is calculated here. No CoolProp dependency is required:
constant fluid heat capacities follow the attached quasi-steady-state report.

Use as a module:
    from dry_cooler_model import DryCoolerConfig, DryCooler, calculate_dry_cooler
    cfg = DryCoolerConfig(nominal_heat_rejection_kw=5400.0, cp_water_j_kgk=4178.7)
    df = calculate_dry_cooler(df, config=cfg)

Run as a command-line program:
    python dry_cooler_model.py --demo
    python dry_cooler_model.py --input hourly_input.csv --output hourly_results.csv

Input DataFrame columns:
    Heat Load after WHR (kW)
    Facility Water Mass Flow (kg/s)
    FWS Temperature after WHR (C)
    Ambient Temperature (C)

Produced columns:
    Dry Cooler Fan Speed Fraction
    Dry Cooler Heat Rejection (kW)
    Dry Cooler Outlet Temperature (C)
    Dry Cooler Fan Power (kW)
    Dry Cooler Fan Operating Fraction [extra diagnostic; fractional on-time]
    Dry Cooler Operating Mode [extra diagnostic]
    Dry Cooler Full-Speed Capacity (kW) [extra diagnostic]

All heat rates and fan power are *hourly-average* kW. The outlet temperature
is an equivalent hourly-average coolant outlet temperature in cycling mode;
instantaneous temperatures are not resolved in this hourly model.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DryCoolerConfig:
    """Design parameters from the attached dry-cooler modelling report."""

    nominal_heat_rejection_kw: float = 5400.0
    nominal_water_inlet_c: float = 40.0
    nominal_water_outlet_c: float = 30.0
    nominal_air_inlet_c: float = 15.0
    nominal_air_outlet_c: float = 25.0
    cp_water_j_kgk: float = 4178.7
    cp_air_j_kgk: float = 1010.6
    nominal_fan_power_kw: float = 120.0
    minimum_fan_speed: float = 0.30
    air_to_water_conductance_ratio: float = 0.50
    water_flow_exponent: float = 0.85
    air_flow_exponent: float = 0.80
    water_temperature_coefficient_per_k: float = 0.014
    air_temperature_coefficient_per_k: float = 0.00078532
    fan_power_exponent: float = 3.0
    bisection_iterations: int = 25

    def __post_init__(self) -> None:
        if self.nominal_heat_rejection_kw <= 0:
            raise ValueError("Nominal heat rejection must be positive")
        if self.nominal_water_inlet_c <= self.nominal_water_outlet_c:
            raise ValueError("Nominal water inlet must be warmer than outlet")
        if self.nominal_air_outlet_c <= self.nominal_air_inlet_c:
            raise ValueError("Nominal air outlet must be warmer than inlet")
        if self.nominal_water_inlet_c <= self.nominal_air_inlet_c:
            raise ValueError("Nominal water inlet must be warmer than air inlet")
        if min(self.cp_water_j_kgk, self.cp_air_j_kgk) <= 0:
            raise ValueError("Heat capacities must be positive")
        if self.nominal_fan_power_kw < 0:
            raise ValueError("Nominal fan power must be nonnegative")
        if not (0 < self.minimum_fan_speed <= 1):
            raise ValueError("Minimum fan speed must be in (0, 1]")
        if self.air_to_water_conductance_ratio <= 0:
            raise ValueError("Conductance ratio must be positive")
        if min(self.water_flow_exponent, self.air_flow_exponent, self.fan_power_exponent) <= 0:
            raise ValueError("Flow and fan power exponents must be positive")
        if self.bisection_iterations < 1:
            raise ValueError("Bisection iterations must be at least 1")


@dataclass(frozen=True)
class DryCoolerHour:
    """Hourly mean thermal/electrical outputs, plus operating diagnostics."""

    fan_speed_fraction: float
    heat_rejection_kw: float
    outlet_temperature_c: float
    fan_power_kw: float
    operating_fraction: float
    operating_mode: str
    full_speed_capacity_kw: float


class DryCooler:
    """Sized dry cooler providing capacity and hourly supervisory control."""

    def __init__(self, config: DryCoolerConfig | None = None) -> None:
        self.config = config if config is not None else DryCoolerConfig()
        c = self.config
        design_w = c.nominal_heat_rejection_kw * 1000.0
        self.nominal_water_mass_flow_kg_s = design_w / (c.cp_water_j_kgk * (c.nominal_water_inlet_c - c.nominal_water_outlet_c))
        self.nominal_air_mass_flow_kg_s = design_w / (c.cp_air_j_kgk * (c.nominal_air_outlet_c - c.nominal_air_inlet_c))
        self.nominal_water_heat_capacity_rate_w_k = self.nominal_water_mass_flow_kg_s * c.cp_water_j_kgk
        self.nominal_air_heat_capacity_rate_w_k = self.nominal_air_mass_flow_kg_s * c.cp_air_j_kgk
        c_min = min(self.nominal_water_heat_capacity_rate_w_k, self.nominal_air_heat_capacity_rate_w_k)
        c_max = max(self.nominal_water_heat_capacity_rate_w_k, self.nominal_air_heat_capacity_rate_w_k)
        self.nominal_capacity_rate_ratio = c_min / c_max
        self.nominal_effectiveness = design_w / (c_min * (c.nominal_water_inlet_c - c.nominal_air_inlet_c))
        if not (0.0 < self.nominal_effectiveness < 1.0):
            raise ValueError("Inconsistent design: nominal effectiveness must be strictly between 0 and 1")
        self.nominal_ntu = self._inverse_crossflow_effectiveness(self.nominal_effectiveness, self.nominal_capacity_rate_ratio)
        self.nominal_ua_w_k = self.nominal_ntu * c_min

    @staticmethod
    def crossflow_effectiveness(ntu: float, capacity_rate_ratio: float) -> float:
        """Both-fluid-unmixed crossflow effectiveness, numerically stable for Z->0."""
        if ntu <= 0.0:
            return 0.0
        if not (0.0 <= capacity_rate_ratio <= 1.0):
            raise ValueError("Heat capacity-rate ratio must lie in [0, 1]")
        v = capacity_rate_ratio * ntu**0.78
        if abs(v) < 1e-5:
            factor = 1.0 - v / 2.0 + v**2 / 6.0 - v**3 / 24.0
        else:
            factor = -math.expm1(-v) / v
        return min(1.0, max(0.0, -math.expm1(-ntu * factor)))

    @classmethod
    def _inverse_crossflow_effectiveness(cls, eps_target: float, capacity_rate_ratio: float) -> float:
        lo, hi = 0.0, 1.0
        while cls.crossflow_effectiveness(hi, capacity_rate_ratio) < eps_target:
            hi *= 2.0
            if hi > 1e8:
                raise ValueError("Could not bracket nominal crossflow NTU")
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if cls.crossflow_effectiveness(mid, capacity_rate_ratio) >= eps_target:
                hi = mid
            else:
                lo = mid
        return 0.5 * (lo + hi)

    def capacity_kw(self, water_mass_flow_kg_s: float, water_inlet_c: float, ambient_c: float, fan_speed: float) -> float:
        """Available positive heat rejection in kW at the specified *on* fan speed."""
        c = self.config
        if not (0.0 <= fan_speed <= 1.0):
            raise ValueError("Fan speed must lie in [0, 1]")
        if water_mass_flow_kg_s <= 0.0 or fan_speed == 0.0 or water_inlet_c <= ambient_c:
            return 0.0

        # Report equations (Fw, Fa): separate coolant/air-side conductances.
        fw_t = (1.0 + c.water_temperature_coefficient_per_k * water_inlet_c) / (1.0 + c.water_temperature_coefficient_per_k * c.nominal_water_inlet_c)
        fa_t = 1.0 + c.air_temperature_coefficient_per_k * (ambient_c - c.nominal_air_inlet_c)
        if fw_t <= 0.0 or fa_t <= 0.0:
            raise ValueError("Temperature outside valid range for empirical UA correction")
        fw = (water_mass_flow_kg_s / self.nominal_water_mass_flow_kg_s)**c.water_flow_exponent * fw_t
        fa = fan_speed**c.air_flow_exponent * fa_t
        r = c.air_to_water_conductance_ratio
        ua = self.nominal_ua_w_k * (1.0 + r) * fw * fa / (r * fa + fw)

        c_water = water_mass_flow_kg_s * c.cp_water_j_kgk
        c_air = fan_speed * self.nominal_air_mass_flow_kg_s * c.cp_air_j_kgk
        c_min, c_max = min(c_water, c_air), max(c_water, c_air)
        ntu = ua / c_min
        z = c_min / c_max
        effectiveness = self.crossflow_effectiveness(ntu, z)
        return effectiveness * c_min * (water_inlet_c - ambient_c) / 1000.0

    def simulate_hour(self, required_cooling_kw: float, water_mass_flow_kg_s: float, water_inlet_c: float, ambient_c: float, enabled: bool = True) -> DryCoolerHour:
        """Choose the report's four operating modes for a representative hour."""
        values = (required_cooling_kw, water_mass_flow_kg_s, water_inlet_c, ambient_c)
        if not all(math.isfinite(v) for v in values):
            raise ValueError("Dry-cooler inputs must all be finite")
        if required_cooling_kw < 0.0 or water_mass_flow_kg_s < 0.0:
            raise ValueError("Cooling demand and water flow cannot be negative")

        if not enabled or required_cooling_kw == 0.0 or water_mass_flow_kg_s == 0.0 or water_inlet_c <= ambient_c:
            return DryCoolerHour(0.0, 0.0, water_inlet_c, 0.0, 0.0, "off", 0.0)

        c = self.config
        q_max = self.capacity_kw(water_mass_flow_kg_s, water_inlet_c, ambient_c, 1.0)
        q_min = self.capacity_kw(water_mass_flow_kg_s, water_inlet_c, ambient_c, c.minimum_fan_speed)

        if required_cooling_kw < q_min:
            # Minimum-speed on/off cycling: electricity is time-weighted.
            y = c.minimum_fan_speed
            phi = required_cooling_kw / q_min
            q_dry = required_cooling_kw
            mode = "minimum_speed_cycling"
        elif required_cooling_kw <= q_max:
            y = c.minimum_fan_speed
            if required_cooling_kw > q_min:
                lo, hi = c.minimum_fan_speed, 1.0
                for _ in range(c.bisection_iterations):
                    mid = 0.5 * (lo + hi)
                    if self.capacity_kw(water_mass_flow_kg_s, water_inlet_c, ambient_c, mid) >= required_cooling_kw:
                        hi = mid
                    else:
                        lo = mid
                y = hi
            phi = 1.0
            q_dry = required_cooling_kw
            mode = "variable_speed"
        else:
            y, phi = 1.0, 1.0
            q_dry = q_max
            mode = "full_speed_with_chiller"

        p_fan = phi * c.nominal_fan_power_kw * y**c.fan_power_exponent
        t_out = water_inlet_c - 1000.0 * q_dry / (water_mass_flow_kg_s * c.cp_water_j_kgk)
        return DryCoolerHour(y, q_dry, t_out, p_fan, phi, mode, q_max)


REQUIRED_COLUMNS = (
    "Heat Load after WHR (kW)",
    "Facility Water Mass Flow (kg/s)",
    "FWS Temperature after WHR (C)",
    "Ambient Temperature (C)",
)

OUTPUT_COLUMNS = (
    "Dry Cooler Fan Speed Fraction",
    "Dry Cooler Heat Rejection (kW)",
    "Dry Cooler Outlet Temperature (C)",
    "Dry Cooler Fan Power (kW)",
    "Dry Cooler Fan Operating Fraction",
    "Dry Cooler Operating Mode",
    "Dry Cooler Full-Speed Capacity (kW)",
)


def calculate_dry_cooler(df: pd.DataFrame, *, config: DryCoolerConfig | None = None, enabled: bool = True, inplace: bool = False) -> pd.DataFrame:
    """Calculate dry-cooler outputs for all hours of an existing DataFrame.

    Parameters
    ----------
    df : pandas.DataFrame
        Inputs in ``REQUIRED_COLUMNS`` in the notebook's original units.
    config : DryCoolerConfig, optional
        Default values are from the supplied modelling report. Passing
        ``cp_water_j_kgk=CP_FWS`` ensures the same fluid properties as the
        notebook's facility-water balance.
    enabled : bool
        False explicitly switches off dry-cooling, preserving input
        temperature (including the temperature *after* WHR).
    inplace : bool
        If True, attach output columns to the original DataFrame.

    Returns
    -------
    pandas.DataFrame
        The input DataFrame plus the four requested output columns and three
        control diagnostics. Chiller and WHR data are not modified.
    """
    missing = [col for col in REQUIRED_COLUMNS if col not in df]
    if missing:
        raise KeyError(f"Missing dry-cooler input columns: {missing}")
    inputs = df.loc[:, REQUIRED_COLUMNS].to_numpy(dtype=float)
    if not np.isfinite(inputs).all():
        raise ValueError("Dry-cooler input columns contain NaN or infinite values")
    if (inputs[:, :2] < 0.0).any():
        raise ValueError("Negative cooling demand or water mass flow in dry-cooler inputs")

    cooler = DryCooler(config)
    rows = [cooler.simulate_hour(float(q), float(m), float(tw), float(ta), enabled=enabled) for q, m, tw, ta in inputs]
    out = df if inplace else df.copy()
    # Assign by order (not by index) so non-default DataFrame indices also work.
    out[OUTPUT_COLUMNS[0]] = [r.fan_speed_fraction for r in rows]
    out[OUTPUT_COLUMNS[1]] = [r.heat_rejection_kw for r in rows]
    out[OUTPUT_COLUMNS[2]] = [r.outlet_temperature_c for r in rows]
    out[OUTPUT_COLUMNS[3]] = [r.fan_power_kw for r in rows]
    out[OUTPUT_COLUMNS[4]] = [r.operating_fraction for r in rows]
    out[OUTPUT_COLUMNS[5]] = [r.operating_mode for r in rows]
    out[OUTPUT_COLUMNS[6]] = [r.full_speed_capacity_kw for r in rows]
    return out


def _demo() -> None:
    cooler = DryCooler()
    c = cooler.config
    m = cooler.nominal_water_mass_flow_kg_s
    q = c.nominal_heat_rejection_kw
    print(f"Nominal water flow: {m:.3f} kg/s")
    print(f"Nominal air flow:   {cooler.nominal_air_mass_flow_kg_s:.3f} kg/s")
    print(f"Nominal NTU:        {cooler.nominal_ntu:.5f}")
    print(f"Nominal UA:         {cooler.nominal_ua_w_k / 1000.0:.2f} kW/K")
    print(f"Design heat duty:   {cooler.capacity_kw(m, 40.0, 15.0, 1.0):.2f} kW (target {q:g} kW)")
    examples = pd.DataFrame({
        "Heat Load after WHR (kW)": [0.0, 100.0, 3000.0, 5400.0, 5400.0],
        "Facility Water Mass Flow (kg/s)": [m] * 5,
        "FWS Temperature after WHR (C)": [30.0, 30.0 + 100.0 * 1000 / (m * c.cp_water_j_kgk), 30.0 + 3000.0 * 1000 / (m * c.cp_water_j_kgk), 40.0, 40.0],
        "Ambient Temperature (C)": [15.0, 10.0, 15.0, 15.0, 37.0],
    })
    result = calculate_dry_cooler(examples)
    print(result[list(OUTPUT_COLUMNS)].to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Calculate hourly dry-cooler heat rejection and fan power")
    parser.add_argument("--demo", action="store_true", help="Print nominal calibration and representative hour examples")
    parser.add_argument("--input", type=Path, help="Input CSV with the four columns listed in the module documentation")
    parser.add_argument("--output", type=Path, help="Output CSV; required when --input is supplied")
    parser.add_argument("--cp-water", type=float, default=4178.7, help="Facility-water specific heat (J/kg/K), default 4178.7")
    parser.add_argument("--disable", action="store_true", help="Switch off the dry cooler for a baseline")
    args = parser.parse_args()
    if args.demo:
        _demo()
    if args.input is not None:
        if args.output is None:
            parser.error("--output is required with --input")
        frame = pd.read_csv(args.input)
        result = calculate_dry_cooler(frame, config=DryCoolerConfig(cp_water_j_kgk=args.cp_water), enabled=not args.disable)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(args.output, index=False)
        print(f"Saved {len(result):,} hourly rows to {args.output}")
    elif not args.demo:
        parser.print_help()


if __name__ == "__main__":
    main()
