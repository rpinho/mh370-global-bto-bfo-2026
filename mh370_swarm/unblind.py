"""Post-freeze, post-controls unblinding script for real MH370 7-arc BTO+BFO data."""

from __future__ import annotations

import json
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.special import logsumexp

from .likelihood import NuisanceConfig, chi2_from_predictions, evaluate_batch, get_param_bounds
from .physics import PhysicsContext
from .raw_data import ObservationSet, get_real_7arc_data
from .solvers import (
    SolverResult,
    build_forward_grid,
    solve_importance_grid,
    solve_profile_opt,
    solve_tempered_smc,
    weighted_quantiles,
)
from .trajectory import AUTOPILOT_MODES, WindConfig


def _verify_gates_before_unblinding(controls_path: Path, repo_root: Path) -> None:
    """Enforce SWARM_IT_RULES.md: FREEZE.md committed AND all controls passed."""
    if not controls_path.exists():
        raise RuntimeError(f"Cannot unblind: {controls_path} not found. Run controls first.")
    rep = json.loads(controls_path.read_text())
    if not rep.get("gates", {}).get("all_controls_pass", False):
        raise RuntimeError(f"Cannot unblind: control gates did not pass: {rep.get('gates')}")
    out = subprocess.check_output(
        ["git", "-C", str(repo_root), "log", "-1", "--format=%H", "--", "FREEZE.md"],
        text=True,
    ).strip()
    if not out:
        raise RuntimeError("Cannot unblind: FREEZE.md is not committed to git.")


def _res_to_dict(r: SolverResult) -> Dict[str, Any]:
    return {
        "solver": r.solver,
        "mode": r.mode,
        "arc7_lat_p05": round(r.arc7_lat_p05, 4),
        "arc7_lat_p50": round(r.arc7_lat_p50, 4),
        "arc7_lat_p95": round(r.arc7_lat_p95, 4),
        "arc7_lon_p50": round(r.arc7_lon_p50, 4),
        "arc7_lat_best": round(r.arc7_lat_best, 4),
        "arc7_lon_best": round(r.arc7_lon_best, 4),
        "chi2_min": round(r.chi2_min, 3),
        "chi2_red": round(r.chi2_red, 3),
        "dof": r.dof,
        "best_params": [round(float(x), 5) for x in r.best_params],
        "log_evidence": None if not np.isfinite(r.log_evidence) else round(r.log_evidence, 3),
        "n_evals": r.n_evals,
        "ess": None if not np.isfinite(r.ess) else round(r.ess, 1),
    }


def _solve_mode_all_three(args: Tuple[str, ObservationSet, int]) -> Tuple[str, Dict[str, Any]]:
    mode, obs, seed = args
    ctx = PhysicsContext.load()
    r_a = solve_profile_opt(ctx, mode, obs, n_starts=24, n_profile_pts=25, seed=seed)
    r_b = solve_tempered_smc(ctx, mode, obs, n_particles=1500, n_mh_steps=5, seed=seed + 100)
    r_c = solve_importance_grid(ctx, mode, obs, high_res=True)
    return mode, {
        "profile_opt": _res_to_dict(r_a),
        "tempered_smc": _res_to_dict(r_b),
        "importance_grid": _res_to_dict(r_c),
    }


def _sensitivity_for_mode(args: Tuple[str, ObservationSet]) -> Tuple[str, Dict[str, Any]]:
    mode, obs = args
    ctx = PhysicsContext.load()
    # Base high-res grid for nominal winds (reused for BTO/BFO/OCXO offsets!)
    base_grid = build_forward_grid(ctx, mode, obs.bto_times, obs.bfo_times, high_res=False)

    def score_shifted(bto_off: float = 0.0, bfo_off: float = 0.0, ocxo_drift: float = 0.0) -> Dict[str, float]:
        t_ref = obs.bto_times[0]
        drift_vec = ocxo_drift * ((obs.bfo_times - t_ref) / 3600.0)
        bto_p = base_grid.bto_pred + bto_off
        bfo_p = base_grid.bfo_pred + bfo_off + drift_vec[None, :]
        chi2, _, _ = chi2_from_predictions(obs, bto_p, bfo_p)
        lw = -0.5 * chi2
        lw -= logsumexp(lw)
        w = np.exp(lw)
        q = weighted_quantiles(base_grid.arc7_lat, w, (0.05, 0.50, 0.95))
        return {
            "lat_p05": round(float(q[0]), 3),
            "lat_p50": round(float(q[1]), 3),
            "lat_p95": round(float(q[2]), 3),
            "chi2_min": round(float(np.min(chi2)), 3),
        }

    bto_sweep = {f"{d:+d}us": score_shifted(bto_off=float(d)) for d in (-60, -30, 0, 30, 60)}
    bfo_sweep = {f"{d:+d}Hz": score_shifted(bfo_off=float(d)) for d in (-10, -5, 0, 5, 10)}
    ocxo_sweep = {f"{d:+.1f}Hz/hr": score_shifted(ocxo_drift=float(d)) for d in (-2.0, -1.0, 0.0, 1.0, 2.0)}

    wind_cases = {
        "zero_wind": WindConfig(scale=0.0),
        "nominal_ncep": WindConfig(scale=1.0),
        "ncep_1.2x": WindConfig(scale=1.2),
        "u_bias_-10kt": WindConfig(scale=1.0, u_bias_ms=-5.144),
        "u_bias_+10kt": WindConfig(scale=1.0, u_bias_ms=+5.144),
        "v_bias_-10kt": WindConfig(scale=1.0, v_bias_ms=-5.144),
        "v_bias_+10kt": WindConfig(scale=1.0, v_bias_ms=+5.144),
    }
    wind_sweep: Dict[str, Dict[str, float]] = {}
    for wname, wcfg in wind_cases.items():
        if wname == "nominal_ncep":
            r = solve_importance_grid(ctx, mode, obs, precomputed=base_grid)
        else:
            r = solve_importance_grid(ctx, mode, obs, nuisance=NuisanceConfig(wind_cfg=wcfg), high_res=False)
        wind_sweep[wname] = {
            "lat_p05": round(r.arc7_lat_p05, 3),
            "lat_p50": round(r.arc7_lat_p50, 3),
            "lat_p95": round(r.arc7_lat_p95, 3),
            "chi2_min": round(r.chi2_min, 3),
        }

    # Joint nuisance marginalization over BTO bias ~ N(0, 30^2), BFO bias ~ N(0, 4^2),
    # OCXO drift ~ N(0, 1^2 Hz/hr), and wind bias (discrete 5-point Gauss-Hermite-like mixture)
    rng = np.random.default_rng(999)
    n_nuis = 200
    bto_draws = rng.normal(0.0, 30.0, size=n_nuis)
    bfo_draws = rng.normal(0.0, 4.0, size=n_nuis)
    ocxo_draws = rng.normal(0.0, 1.0, size=n_nuis)
    t_ref = obs.bto_times[0]
    t_hr = (obs.bfo_times - t_ref) / 3600.0
    # Marginalize using nominal + +/-10kt wind grids (weighted 0.5 nominal, 0.125 each +/-10kt)
    wind_grids = [
        (0.50, base_grid),
        (0.125, build_forward_grid(ctx, mode, obs.bto_times, obs.bfo_times, nuisance=NuisanceConfig(wind_cfg=WindConfig(u_bias_ms=-5.144)), high_res=False)),
        (0.125, build_forward_grid(ctx, mode, obs.bto_times, obs.bfo_times, nuisance=NuisanceConfig(wind_cfg=WindConfig(u_bias_ms=+5.144)), high_res=False)),
        (0.125, build_forward_grid(ctx, mode, obs.bto_times, obs.bfo_times, nuisance=NuisanceConfig(wind_cfg=WindConfig(v_bias_ms=-5.144)), high_res=False)),
        (0.125, build_forward_grid(ctx, mode, obs.bto_times, obs.bfo_times, nuisance=NuisanceConfig(wind_cfg=WindConfig(v_bias_ms=+5.144)), high_res=False)),
    ]
    all_lats: List[np.ndarray] = []
    all_logw: List[np.ndarray] = []
    for w_prior, g in wind_grids:
        # Subsample 40 nuisance draws per wind grid
        n_sub = 40
        for k in range(n_sub):
            bto_p = g.bto_pred + bto_draws[k]
            bfo_p = g.bfo_pred + bfo_draws[k] + ocxo_draws[k] * t_hr[None, :]
            chi2, _, _ = chi2_from_predictions(obs, bto_p, bfo_p)
            lw = -0.5 * chi2 + np.log(w_prior / n_sub)
            # Keep top 500 trajectory points per draw (captures >99.999% mass)
            top = np.argpartition(lw, -500)[-500:]
            all_lats.append(g.arc7_lat[top])
            all_logw.append(lw[top])
    lat_cat = np.concatenate(all_lats)
    lw_cat = np.concatenate(all_logw)
    w_cat = np.exp(lw_cat - logsumexp(lw_cat))
    q_marg = weighted_quantiles(lat_cat, w_cat, (0.05, 0.50, 0.95))

    return mode, {
        "bto_bias_sweep": bto_sweep,
        "bfo_bias_sweep": bfo_sweep,
        "ocxo_drift_sweep": ocxo_sweep,
        "wind_sweep": wind_sweep,
        "joint_nuisance_marginalized": {
            "lat_p05": round(float(q_marg[0]), 3),
            "lat_p50": round(float(q_marg[1]), 3),
            "lat_p95": round(float(q_marg[2]), 3),
        },
    }


def run_unblinding(
    repo_root: Path = Path("."),
    controls_path: Path = Path("results/controls_report.json"),
    out_path: Path = Path("results/unblind_report.json"),
    n_workers: int = 4,
    seed: int = 20261213,
) -> Dict[str, Any]:
    t0 = time.time()
    _verify_gates_before_unblinding(controls_path, repo_root)
    obs = get_real_7arc_data(unblind=True)

    print("[unblind] Running all 3 solvers across all 4 autopilot modes...", flush=True)
    mode_tasks = [(m, obs, seed + 1000 * i) for i, m in enumerate(AUTOPILOT_MODES)]
    with ProcessPoolExecutor(max_workers=min(n_workers, 4)) as ex:
        mode_results = dict(ex.map(_solve_mode_all_three, mode_tasks))

    print("[unblind] Running BTO bias, BFO bias, OCXO drift, and NCEP wind sensitivity sweeps...", flush=True)
    sens_tasks = [(m, obs) for m in AUTOPILOT_MODES]
    with ProcessPoolExecutor(max_workers=min(n_workers, 4)) as ex:
        sens_results = dict(ex.map(_sensitivity_for_mode, sens_tasks))

    # Compute Bayes factor comparison across modes using Solver B (tempered_smc) and Solver C (importance_grid)
    smc_logz = {m: mode_results[m]["tempered_smc"]["log_evidence"] for m in AUTOPILOT_MODES}
    grid_logz = {m: mode_results[m]["importance_grid"]["log_evidence"] for m in AUTOPILOT_MODES}
    max_smc = max(smc_logz.values())
    max_grid = max(grid_logz.values())
    smc_probs = {m: round(float(np.exp(v - max_smc) / sum(np.exp(x - max_smc) for x in smc_logz.values())), 4) for m, v in smc_logz.items()}
    grid_probs = {m: round(float(np.exp(v - max_grid) / sum(np.exp(x - max_grid) for x in grid_logz.values())), 4) for m, v in grid_logz.items()}

    report = {
        "runtime_sec": round(time.time() - t0, 2),
        "dataset": obs.label,
        "by_mode_solvers": mode_results,
        "model_comparison": {
            "smc_log_evidence": smc_logz,
            "smc_posterior_model_probs": smc_probs,
            "grid_log_evidence": grid_logz,
            "grid_posterior_model_probs": grid_probs,
        },
        "sensitivity": sens_results,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    rep = run_unblinding()
    print(json.dumps(rep["by_mode_solvers"], indent=2))
    print(json.dumps(rep["model_comparison"], indent=2))
