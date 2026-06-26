"""
Fuel Gas Dynamic PSV Screening Model
-----------------------------------
Dynamic simulation model for total power failure / blocked outlet scenario.

Engineering basis:
- Two lumped gas control volumes: KOD vapour section and HRSG downstream section.
- Ideal / pseudo-real gas relation with constant Z.
- Compressible gas flow through equivalent effective areas.
- Simplified PSV lift model with proportional opening between set pressure and full lift.

IMPORTANT:
This tool is for engineering screening and sensitivity studies only.
It is not a certified PSV sizing program and shall not replace API 520/521,
company standards, vendor data or formal process safety review.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

PA_PER_KGCM2 = 98066.5
ATM_KGCM2 = 1.03323
R_UNIVERSAL = 8.314462618  # J/mol/K


def kgcm2g_to_pa_abs(p_kgcm2g: float) -> float:
    """Convert kg/cm2(g) to Pa(abs)."""
    return (float(p_kgcm2g) + ATM_KGCM2) * PA_PER_KGCM2


def pa_abs_to_kgcm2g(p_pa_abs: float | np.ndarray) -> float | np.ndarray:
    """Convert Pa(abs) to kg/cm2(g)."""
    return (np.asarray(p_pa_abs) / PA_PER_KGCM2) - ATM_KGCM2


def r_specific_from_mw(mw_kg_per_kmol: float) -> float:
    """Specific gas constant in J/kg/K from molecular weight kg/kmol."""
    return R_UNIVERSAL / (mw_kg_per_kmol / 1000.0)


def gas_mass_flow(
    p_up_abs: float,
    p_down_abs: float,
    temperature_k: float,
    mw_kg_per_kmol: float,
    k: float,
    cd: float,
    area_m2: float,
) -> float:
    """
    Compressible gas flow through equivalent orifice/valve area.

    Returns kg/s. Reverse flow is blocked in this simplified model.
    """
    if area_m2 <= 0.0 or p_up_abs <= p_down_abs or p_up_abs <= 0.0:
        return 0.0

    r_specific = r_specific_from_mw(mw_kg_per_kmol)
    pressure_ratio = max(min(p_down_abs / p_up_abs, 1.0), 0.0)
    critical_ratio = (2.0 / (k + 1.0)) ** (k / (k - 1.0))

    if pressure_ratio <= critical_ratio:
        flow_factor = np.sqrt(
            k / (r_specific * temperature_k)
            * (2.0 / (k + 1.0)) ** ((k + 1.0) / (k - 1.0))
        )
        mdot = cd * area_m2 * p_up_abs * flow_factor
    else:
        term = pressure_ratio ** (2.0 / k) - pressure_ratio ** ((k + 1.0) / k)
        term = max(term, 0.0)
        mdot = cd * area_m2 * p_up_abs * np.sqrt(
            (2.0 * k) / (r_specific * temperature_k * (k - 1.0)) * term
        )

    return float(max(mdot, 0.0))


def linear_closure_factor(t: float, closure_time_s: float, final_fraction: float = 0.0) -> float:
    """
    Simple linear valve movement after failure.
    final_fraction = 0 means fail closed, 1 means fail open.
    """
    final_fraction = float(np.clip(final_fraction, 0.0, 1.0))
    if closure_time_s <= 0.0:
        return final_fraction
    if t >= closure_time_s:
        return final_fraction
    return final_fraction + (1.0 - final_fraction) * (1.0 - t / closure_time_s)


def psv_lift_fraction(p_abs: float, pset_abs: float, overpressure_fraction: float) -> float:
    """Simplified proportional PSV lift fraction."""
    if p_abs <= pset_abs:
        return 0.0
    if overpressure_fraction <= 0.0:
        return 1.0
    return float(np.clip((p_abs - pset_abs) / (pset_abs * overpressure_fraction), 0.0, 1.0))


def psv_relief_flow(
    p_vessel_abs: float,
    p_back_abs: float,
    pset_abs: float,
    overpressure_fraction: float,
    temperature_k: float,
    mw_kg_per_kmol: float,
    k: float,
    cd: float,
    area_m2: float,
) -> float:
    """Simplified PSV relief flow, kg/s."""
    lift = psv_lift_fraction(p_vessel_abs, pset_abs, overpressure_fraction)
    return gas_mass_flow(
        p_up_abs=p_vessel_abs,
        p_down_abs=p_back_abs,
        temperature_k=temperature_k,
        mw_kg_per_kmol=mw_kg_per_kmol,
        k=k,
        cd=cd,
        area_m2=area_m2 * lift,
    )


def fuel_gas_odes(t, y, params):
    """ODE state vector y = [m_KOD, m_HRSG], kg."""
    m1, m2 = y
    T = params["temperature_k"]
    z = params["z"]
    mw = params["mw_kg_per_kmol"]
    k = params["k"]
    r_spec = r_specific_from_mw(mw)

    p1 = max(m1 * z * r_spec * T / params["kod_volume_m3"], 1.0)
    p2 = max(m2 * z * r_spec * T / params["hrsg_volume_m3"], 1.0)

    inlet_open = linear_closure_factor(t, params["inlet_closure_time_s"], params["inlet_final_fraction"])
    hrsg_open = linear_closure_factor(t, params["hrsg_cv_closure_time_s"], params["hrsg_cv_final_fraction"])

    mdot_in = gas_mass_flow(
        params["p_osbl_abs"], p1, T, mw, k, params["valve_cd"], params["inlet_valve_area_m2"] * inlet_open
    )
    mdot_12 = gas_mass_flow(
        p1, p2, T, mw, k, params["valve_cd"], params["hrsg_valve_area_m2"] * hrsg_open
    )
    mdot_psv1 = psv_relief_flow(
        p1, params["psv_backpressure_abs"], params["psv1_set_abs"], params["psv_overpressure_fraction"],
        T, mw, k, params["psv_cd"], params["psv1_area_m2"]
    )
    mdot_psv2 = psv_relief_flow(
        p2, params["psv_backpressure_abs"], params["psv2_set_abs"], params["psv_overpressure_fraction"],
        T, mw, k, params["psv_cd"], params["psv2_area_m2"]
    )

    return [mdot_in - mdot_12 - mdot_psv1, mdot_12 - mdot_psv2]


def run_simulation(params: dict) -> dict:
    """Run simulation and return arrays/results dictionary."""
    T = params["temperature_k"]
    z = params["z"]
    mw = params["mw_kg_per_kmol"]
    r_spec = r_specific_from_mw(mw)

    m1_initial = params["p1_initial_abs"] * params["kod_volume_m3"] / (z * r_spec * T)
    m2_initial = params["p2_initial_abs"] * params["hrsg_volume_m3"] / (z * r_spec * T)

    t_eval = np.linspace(0.0, params["simulation_time_s"], int(params["n_points"]))

    sol = solve_ivp(
        fun=lambda t, y: fuel_gas_odes(t, y, params),
        t_span=(0.0, params["simulation_time_s"]),
        y0=[m1_initial, m2_initial],
        t_eval=t_eval,
        method="LSODA",
        rtol=1e-7,
        atol=1e-9,
    )
    if not sol.success:
        raise RuntimeError(f"ODE solver failed: {sol.message}")

    time_s = sol.t
    m1 = sol.y[0]
    m2 = sol.y[1]
    p1_abs = m1 * z * r_spec * T / params["kod_volume_m3"]
    p2_abs = m2 * z * r_spec * T / params["hrsg_volume_m3"]

    mdot_in, mdot_12, mdot_psv1, mdot_psv2 = [], [], [], []
    lift_psv1, lift_psv2 = [], []

    for ti, p1, p2 in zip(time_s, p1_abs, p2_abs):
        inlet_open = linear_closure_factor(ti, params["inlet_closure_time_s"], params["inlet_final_fraction"])
        hrsg_open = linear_closure_factor(ti, params["hrsg_cv_closure_time_s"], params["hrsg_cv_final_fraction"])

        mdot_in.append(gas_mass_flow(params["p_osbl_abs"], p1, T, mw, params["k"], params["valve_cd"], params["inlet_valve_area_m2"] * inlet_open))
        mdot_12.append(gas_mass_flow(p1, p2, T, mw, params["k"], params["valve_cd"], params["hrsg_valve_area_m2"] * hrsg_open))
        mdot_psv1.append(psv_relief_flow(p1, params["psv_backpressure_abs"], params["psv1_set_abs"], params["psv_overpressure_fraction"], T, mw, params["k"], params["psv_cd"], params["psv1_area_m2"]))
        mdot_psv2.append(psv_relief_flow(p2, params["psv_backpressure_abs"], params["psv2_set_abs"], params["psv_overpressure_fraction"], T, mw, params["k"], params["psv_cd"], params["psv2_area_m2"]))
        lift_psv1.append(psv_lift_fraction(p1, params["psv1_set_abs"], params["psv_overpressure_fraction"]))
        lift_psv2.append(psv_lift_fraction(p2, params["psv2_set_abs"], params["psv_overpressure_fraction"]))

    return {
        "time_s": time_s,
        "p1_abs_pa": p1_abs,
        "p2_abs_pa": p2_abs,
        "p1_kgcm2g": pa_abs_to_kgcm2g(p1_abs),
        "p2_kgcm2g": pa_abs_to_kgcm2g(p2_abs),
        "mdot_in_kg_s": np.asarray(mdot_in),
        "mdot_12_kg_s": np.asarray(mdot_12),
        "mdot_psv1_kg_s": np.asarray(mdot_psv1),
        "mdot_psv2_kg_s": np.asarray(mdot_psv2),
        "mdot_psv1_kg_h": np.asarray(mdot_psv1) * 3600.0,
        "mdot_psv2_kg_h": np.asarray(mdot_psv2) * 3600.0,
        "psv1_lift_fraction": np.asarray(lift_psv1),
        "psv2_lift_fraction": np.asarray(lift_psv2),
    }


def get_activation_time(time_s, mdot_kg_s, threshold=1e-6):
    indices = np.where(np.asarray(mdot_kg_s) > threshold)[0]
    if len(indices) == 0:
        return None
    return float(np.asarray(time_s)[indices[0]])
