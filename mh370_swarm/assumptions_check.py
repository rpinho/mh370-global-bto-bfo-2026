"""Executable proofs and concrete numerical counterexamples for ASSUMPTIONS.md (strictly synthetic/blinded).

Uses winning continuous Solver B (tempered_smc) so results are immune to grid discretization drift.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np

from .likelihood import NuisanceConfig, predict_observations_batch
from .physics import PhysicsContext, geodetic_to_ecef_km, predict_bfo_components_hz, predict_bto_us
from .raw_data import (
    BFO_CRUISE_SIGMAS_HZ,
    BFO_CRUISE_TIMES_SEC,
    BTO_ARC_SIGMAS_US,
    BTO_ARC_TIMES_SEC,
    C_LIGHT_KM_S,
    GES_PERTH_ECEF_KM,
    NOMINAL_BTO_BIAS_US,
    ObservationSet,
    hms_to_sec,
)
from .solvers import solve_tempered_smc
from .trajectory import PerturbationConfig, WindConfig, simulate_batch


def run_assumptions_audit(out_path: Path | None = None) -> Dict[str, Any]:
    ctx = PhysicsContext.load()
    base_params = np.array([[0.81, 35000.0, 184.0, hms_to_sec(18, 36, 0)]])
    mode = "const_true_heading"

    def make_obs(sim_res, nuis=NuisanceConfig(), label="synth"):
        bp, fp = predict_observations_batch(ctx, sim_res, BTO_ARC_TIMES_SEC, BFO_CRUISE_TIMES_SEC, nuisance=nuis)
        return ObservationSet(
            bto_times=BTO_ARC_TIMES_SEC,
            bto_obs_us=bp[0],
            bto_sigmas_us=BTO_ARC_SIGMAS_US,
            bfo_times=BFO_CRUISE_TIMES_SEC,
            bfo_obs_hz=fp[0],
            bfo_sigmas_hz=BFO_CRUISE_SIGMAS_HZ,
            label=label,
        )

    def invert_smc(obs: ObservationSet, seed: int):
        return solve_tempered_smc(ctx, mode, obs, n_particles=600, n_mh_steps=4, seed=seed)

    results: Dict[str, Any] = {"solver": "tempered_smc", "n_particles": 600, "n_mh_steps": 4}

    # A1: Constant Mach vs mid-flight Mach step (-0.04 Mach at 21:41 UTC)
    sim_step = simulate_batch(
        ctx, mode, base_params,
        perturb=PerturbationConfig(mach_step=-0.04, t_mach_step_sec=hms_to_sec(21, 41, 27)),
    )
    obs_step = make_obs(sim_step, label="counterexample_mach_step")
    res_step = invert_smc(obs_step, seed=101)
    true_lat_step = float(sim_step.arc7_lat[0])
    results["A1_constant_mach_counterexample"] = {
        "true_mach_step": -0.04,
        "true_arc7_lat": round(true_lat_step, 3),
        "inferred_lat_p50": round(res_step.arc7_lat_p50, 3),
        "inferred_ci90": [round(res_step.arc7_lat_p05, 3), round(res_step.arc7_lat_p95, 3)],
        "lat_error_deg": round(res_step.arc7_lat_p50 - true_lat_step, 3),
        "ci90_covers_truth": bool(res_step.arc7_lat_p05 <= true_lat_step <= res_step.arc7_lat_p95),
        "chi2_min": round(res_step.chi2_min, 3),
        "chi2_red": round(res_step.chi2_red, 3),
    }

    # A2: Unobserved late turn (+25 deg at 22:41 UTC)
    sim_turn = simulate_batch(
        ctx, mode, base_params,
        perturb=PerturbationConfig(late_turn_deg=+25.0, t_late_turn_sec=hms_to_sec(22, 41, 22)),
    )
    obs_turn = make_obs(sim_turn, label="counterexample_late_turn")
    res_turn = invert_smc(obs_turn, seed=102)
    true_lat_turn = float(sim_turn.arc7_lat[0])
    results["A2_unobserved_late_turn_counterexample"] = {
        "late_turn_deg": +25.0,
        "t_late_turn_utc": "22:41:22",
        "true_arc7_lat": round(true_lat_turn, 3),
        "inferred_lat_p50": round(res_turn.arc7_lat_p50, 3),
        "inferred_ci90": [round(res_turn.arc7_lat_p05, 3), round(res_turn.arc7_lat_p95, 3)],
        "lat_error_deg": round(res_turn.arc7_lat_p50 - true_lat_turn, 3),
        "ci90_covers_truth": bool(res_turn.arc7_lat_p05 <= true_lat_turn <= res_turn.arc7_lat_p95),
        "chi2_min": round(res_turn.chi2_min, 3),
        "chi2_red": round(res_turn.chi2_red, 3),
    }

    # A3: Wind-field bias (+10 kt zonal & +10 kt meridional)
    sim_wind = simulate_batch(
        ctx, mode, base_params,
        wind_cfg=WindConfig(scale=1.0, u_bias_ms=+5.144, v_bias_ms=+5.144),
    )
    obs_wind = make_obs(sim_wind, label="counterexample_wind_bias")
    res_wind = invert_smc(obs_wind, seed=103)
    true_lat_wind = float(sim_wind.arc7_lat[0])
    results["A3_wind_field_error_counterexample"] = {
        "u_bias_kt": +10.0,
        "v_bias_kt": +10.0,
        "true_arc7_lat": round(true_lat_wind, 3),
        "inferred_lat_p50": round(res_wind.arc7_lat_p50, 3),
        "inferred_ci90": [round(res_wind.arc7_lat_p05, 3), round(res_wind.arc7_lat_p95, 3)],
        "lat_error_deg": round(res_wind.arc7_lat_p50 - true_lat_wind, 3),
        "ci90_covers_truth": bool(res_wind.arc7_lat_p05 <= true_lat_wind <= res_wind.arc7_lat_p95),
        "chi2_min": round(res_wind.chi2_min, 3),
    }

    # A4: Correlated BTO bias (+45 us) + OCXO linear drift (+2.0 Hz/hr)
    sim_nom = simulate_batch(ctx, mode, base_params)
    true_lat_nom = float(sim_nom.arc7_lat[0])
    obs_corr = make_obs(
        sim_nom,
        nuis=NuisanceConfig(bto_bias_offset_us=+45.0, ocxo_drift_hz_hr=+2.0),
        label="counterexample_correlated_bias",
    )
    res_corr = invert_smc(obs_corr, seed=104)
    results["A4_correlated_bto_ocxo_counterexample"] = {
        "bto_bias_offset_us": +45.0,
        "ocxo_drift_hz_hr": +2.0,
        "true_arc7_lat": round(true_lat_nom, 3),
        "inferred_lat_p50": round(res_corr.arc7_lat_p50, 3),
        "inferred_ci90": [round(res_corr.arc7_lat_p05, 3), round(res_corr.arc7_lat_p95, 3)],
        "lat_error_deg": round(res_corr.arc7_lat_p50 - true_lat_nom, 3),
        "ci90_covers_truth": bool(res_corr.arc7_lat_p05 <= true_lat_nom <= res_corr.arc7_lat_p95),
        "chi2_min": round(res_corr.chi2_min, 3),
    }

    # A5: Vertical velocity BFO sensitivity proof at 00:19:29 (-35S, 92E)
    t7 = hms_to_sec(0, 19, 29, True)
    bfo_lvl = float(predict_bfo_components_hz(ctx.ephem, t7, -35.0, 92.0, 10668.0, 0.0, -230.0, v_up_ms=0.0)["bfo_hz"])
    bfo_m100 = float(predict_bfo_components_hz(ctx.ephem, t7, -35.0, 92.0, 10668.0, 0.0, -230.0, v_up_ms=-0.508)["bfo_hz"])
    bfo_m4000 = float(predict_bfo_components_hz(ctx.ephem, t7, -35.0, 92.0, 10668.0, 0.0, -230.0, v_up_ms=-20.32)["bfo_hz"])
    results["A5_vertical_velocity_bfo_proof"] = {
        "hz_per_100fpm_at_arc7": round(bfo_m100 - bfo_lvl, 3),
        "hz_for_4000fpm_descent": round(bfo_m4000 - bfo_lvl, 2),
    }

    # A6: Inclined satellite ephemeris vs static equatorial (0N, 64.5E) proof
    pos_s_actual, _ = ctx.ephem.pos_vel_km(t7)
    pos_s_nom = ctx.ephem.nominal_ecef_km
    sat_disp_km = float(np.linalg.norm(pos_s_actual - pos_s_nom))
    bto_actual = float(predict_bto_us(ctx.ephem, t7, -35.0, 92.0, 10668.0))
    px, py, pz = geodetic_to_ecef_km(-35.0, 92.0, 10668.0)
    r_nom_aes = float(np.linalg.norm(np.array([px, py, pz]) - pos_s_nom))
    r_nom_ges = float(np.linalg.norm(GES_PERTH_ECEF_KM - pos_s_nom))
    bto_static = (2.0 * (r_nom_aes + r_nom_ges) / C_LIGHT_KM_S) * 1e6 + NOMINAL_BTO_BIAS_US
    results["A6_inclined_satellite_ephemeris_proof"] = {
        "sat_displacement_from_nominal_km_at_0019": round(sat_disp_km, 1),
        "bto_error_if_static_sat_us": round(bto_static - bto_actual, 1),
    }

    # A7: 18:22:12 initial radar anchor perturbation (+0.25 deg N, -0.25 deg E)
    sim_anchor = simulate_batch(ctx, mode, base_params, lat0_deg=6.75, lon0_deg=96.25)
    obs_anchor = make_obs(sim_anchor, label="radar_anchor_shift")
    res_anchor = invert_smc(obs_anchor, seed=107)
    true_lat_anchor = float(sim_anchor.arc7_lat[0])
    results["A7_radar_anchor_sensitivity"] = {
        "anchor_shift_deg": [+0.25, -0.25],
        "true_arc7_lat": round(true_lat_anchor, 3),
        "inferred_lat_p50": round(res_anchor.arc7_lat_p50, 3),
        "inferred_ci90": [round(res_anchor.arc7_lat_p05, 3), round(res_anchor.arc7_lat_p95, 3)],
        "lat_error_deg": round(res_anchor.arc7_lat_p50 - true_lat_anchor, 3),
        "ci90_covers_truth": bool(res_anchor.arc7_lat_p05 <= true_lat_anchor <= res_anchor.arc7_lat_p95),
        "chi2_min": round(res_anchor.chi2_min, 3),
    }

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    r = run_assumptions_audit(Path("results/assumptions_audit.json"))
    print(json.dumps(r, indent=2))
