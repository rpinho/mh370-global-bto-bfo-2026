"""Pre-unblinding control swarm: >=2,000 synthetic planted-flight injections & >=2,000 scrambled nulls."""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from .likelihood import (
    NuisanceConfig,
    chi2_from_predictions,
    dof_for_mode,
    get_param_bounds,
    predict_observations_batch,
)
from .physics import PhysicsContext
from .raw_data import (
    BFO_CRUISE_SIGMAS_HZ,
    BFO_CRUISE_TIMES_SEC,
    BTO_ARC_SIGMAS_US,
    BTO_ARC_TIMES_SEC,
    ObservationSet,
)
from .solvers import (
    PrecomputedForwardGrid,
    build_forward_grid,
    solve_importance_grid,
    solve_profile_opt,
    solve_tempered_smc,
)
from .trajectory import (
    AUTOPILOT_MODES,
    PerturbationConfig,
    WindConfig,
    simulate_batch,
)


def _sample_planted_flights(
    ctx: PhysicsContext,
    mode: str,
    n_flights: int,
    rng: np.random.Generator,
    lat_range: Tuple[float, float] = (-39.0, -25.0),
    perturb_kind: str = "well_specified",
) -> Tuple[np.ndarray, np.ndarray, List[ObservationSet], List[dict]]:
    """Sample n_flights synthetic trajectories whose true 7th-arc lat lies in [lat_min, lat_max]."""
    lo, hi, _ = get_param_bounds(mode)
    # Keep slightly inside prior boundaries so true flights aren't clipped at edges
    margin = 0.06 * (hi - lo)
    lo_s, hi_s = lo + margin, hi - margin

    accepted_params: List[np.ndarray] = []
    accepted_lats: List[float] = []
    accepted_obs: List[ObservationSet] = []
    accepted_meta: List[dict] = []

    while len(accepted_params) < n_flights:
        batch_n = max(64, (n_flights - len(accepted_params)) * 3)
        cand = rng.uniform(lo_s, hi_s, size=(batch_n, len(lo)))

        if perturb_kind == "well_specified":
            sim = simulate_batch(ctx, mode, cand)
            bto_clean, bfo_clean = predict_observations_batch(ctx, sim, BTO_ARC_TIMES_SEC, BFO_CRUISE_TIMES_SEC)
            meta_list = [{"perturb": "well_specified"} for _ in range(batch_n)]
        elif perturb_kind == "speed_step":
            # Evaluate each with its own random Mach step in [-0.03, +0.03]
            steps = rng.uniform(-0.03, 0.03, size=batch_n)
            # Discretize into 7 bins for fast batched simulation
            bins = np.linspace(-0.03, 0.03, 7)
            bto_clean = np.empty((batch_n, len(BTO_ARC_TIMES_SEC)))
            bfo_clean = np.empty((batch_n, len(BFO_CRUISE_TIMES_SEC)))
            arc7_lats = np.empty(batch_n)
            meta_list = [{} for _ in range(batch_n)]
            bin_idx = np.argmin(np.abs(steps[:, None] - bins[None, :]), axis=1)
            for bi, ms in enumerate(bins):
                mask = bin_idx == bi
                if not np.any(mask):
                    continue
                pert = PerturbationConfig(mach_step=float(ms))
                s_sub = simulate_batch(ctx, mode, cand[mask], perturb=pert)
                bp, fp = predict_observations_batch(ctx, s_sub, BTO_ARC_TIMES_SEC, BFO_CRUISE_TIMES_SEC)
                bto_clean[mask] = bp
                bfo_clean[mask] = fp
                arc7_lats[mask] = s_sub.arc7_lat
                for idx in np.where(mask)[0]:
                    meta_list[idx] = {"perturb": "speed_step", "mach_step": float(ms)}
            sim = type("SimProxy", (), {"arc7_lat": arc7_lats})()
        elif perturb_kind == "wind_bias":
            # Random wind bias in [-10, +10] kt (~5.144 m/s) in u and v (binned for fast batching)
            u_vals = np.array([-5.144, -2.572, 2.572, 5.144])
            v_vals = np.array([-5.144, -2.572, 2.572, 5.144])
            ui = rng.integers(0, len(u_vals), size=batch_n)
            vi = rng.integers(0, len(v_vals), size=batch_n)
            bto_clean = np.empty((batch_n, len(BTO_ARC_TIMES_SEC)))
            bfo_clean = np.empty((batch_n, len(BFO_CRUISE_TIMES_SEC)))
            arc7_lats = np.empty(batch_n)
            meta_list = [{} for _ in range(batch_n)]
            for a_i, ub in enumerate(u_vals):
                for b_i, vb in enumerate(v_vals):
                    mask = (ui == a_i) & (vi == b_i)
                    if not np.any(mask):
                        continue
                    wcfg = WindConfig(scale=1.0, u_bias_ms=float(ub), v_bias_ms=float(vb))
                    s_sub = simulate_batch(ctx, mode, cand[mask], wind_cfg=wcfg)
                    bp, fp = predict_observations_batch(ctx, s_sub, BTO_ARC_TIMES_SEC, BFO_CRUISE_TIMES_SEC)
                    bto_clean[mask] = bp
                    bfo_clean[mask] = fp
                    arc7_lats[mask] = s_sub.arc7_lat
                    for idx in np.where(mask)[0]:
                        meta_list[idx] = {"perturb": "wind_bias", "u_bias_ms": float(ub), "v_bias_ms": float(vb)}
            sim = type("SimProxy", (), {"arc7_lat": arc7_lats})()
        else:
            raise ValueError(f"Unknown perturb_kind: {perturb_kind}")

        in_range = (sim.arc7_lat >= lat_range[0]) & (sim.arc7_lat <= lat_range[1])
        for idx in np.where(in_range)[0]:
            if len(accepted_params) >= n_flights:
                break
            bto_noisy = bto_clean[idx] + rng.normal(0.0, BTO_ARC_SIGMAS_US)
            bfo_noisy = bfo_clean[idx] + rng.normal(0.0, BFO_CRUISE_SIGMAS_HZ)
            obs = ObservationSet(
                bto_times=BTO_ARC_TIMES_SEC,
                bto_obs_us=bto_noisy,
                bto_sigmas_us=BTO_ARC_SIGMAS_US,
                bfo_times=BFO_CRUISE_TIMES_SEC,
                bfo_obs_hz=bfo_noisy,
                bfo_sigmas_hz=BFO_CRUISE_SIGMAS_HZ,
                label=f"synth_{mode}_{perturb_kind}_{len(accepted_params)}",
            )
            accepted_params.append(cand[idx])
            accepted_lats.append(float(sim.arc7_lat[idx]))
            accepted_obs.append(obs)
            accepted_meta.append(meta_list[idx])

    return np.asarray(accepted_params), np.asarray(accepted_lats), accepted_obs, accepted_meta


def _score_grid_worker(args: Tuple[PrecomputedForwardGrid, List[ObservationSet]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    grid, obs_chunk = args
    ctx = PhysicsContext.load()
    n = len(obs_chunk)
    p05 = np.empty(n)
    p50 = np.empty(n)
    p95 = np.empty(n)
    chi2_red = np.empty(n)
    for i, obs in enumerate(obs_chunk):
        r = solve_importance_grid(ctx, grid.mode, obs, precomputed=grid, refine=True)
        p05[i] = r.arc7_lat_p05
        p50[i] = r.arc7_lat_p50
        p95[i] = r.arc7_lat_p95
        chi2_red[i] = r.chi2_red
    return p05, p50, p95, chi2_red


def _score_grid_batch(
    grid: PrecomputedForwardGrid,
    obs_list: List[ObservationSet],
    n_workers: int = 4,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Score a list of ObservationSets against a PrecomputedForwardGrid (exact two-stage Solver C)."""
    n = len(obs_list)
    if n_workers <= 1 or n < 16:
        return _score_grid_worker((grid, obs_list))
    chunks = [obs_list[i::n_workers] for i in range(n_workers)]
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        parts = list(ex.map(_score_grid_worker, [(grid, c) for c in chunks]))
    p05 = np.empty(n)
    p50 = np.empty(n)
    p95 = np.empty(n)
    chi2_red = np.empty(n)
    for w_idx, (c05, c50, c95, cchi) in enumerate(parts):
        p05[w_idx::n_workers] = c05
        p50[w_idx::n_workers] = c50
        p95[w_idx::n_workers] = c95
        chi2_red[w_idx::n_workers] = cchi
    return p05, p50, p95, chi2_red


def _cross_solver_worker(args: Tuple[str, ObservationSet, float, int]) -> Dict[str, Any]:
    """Worker for parallel cross-solver (A, B, C) benchmark on M4."""
    mode, obs, true_lat, seed = args
    ctx = PhysicsContext.load()
    res_a = solve_profile_opt(ctx, mode, obs, n_starts=16, n_profile_pts=17, seed=seed)
    res_b = solve_tempered_smc(ctx, mode, obs, n_particles=500, n_mh_steps=3, seed=seed + 1000)
    return {
        "mode": mode,
        "true_lat": true_lat,
        "a_p05": res_a.arc7_lat_p05,
        "a_p50": res_a.arc7_lat_p50,
        "a_p95": res_a.arc7_lat_p95,
        "a_chi2_red": res_a.chi2_red,
        "b_p05": res_b.arc7_lat_p05,
        "b_p50": res_b.arc7_lat_p50,
        "b_p95": res_b.arc7_lat_p95,
        "b_chi2_red": res_b.chi2_red,
        "b_log_z": res_b.log_evidence,
    }


def _null_solver_worker(args: Tuple[str, ObservationSet, int]) -> Dict[str, Any]:
    """Worker for independent Solver A & B scrambled-null verification."""
    mode, obs, seed = args
    ctx = PhysicsContext.load()
    res_a = solve_profile_opt(ctx, mode, obs, n_starts=12, n_profile_pts=5, seed=seed)
    res_b = solve_tempered_smc(ctx, mode, obs, n_particles=300, n_mh_steps=2, seed=seed + 2000)
    return {
        "mode": mode,
        "a_chi2_red": res_a.chi2_red,
        "b_chi2_red": res_b.chi2_red,
    }


def run_all_controls(
    n_well_per_mode: int = 250,
    n_step_per_mode: int = 125,
    n_wind_per_mode: int = 125,
    n_null_per_mode: int = 500,
    n_cross_per_mode: int = 10,
    n_null_cross_per_mode: int = 8,
    n_workers: int = 4,
    seed: int = 20261213,
    out_path: Path | None = None,
) -> Dict[str, Any]:
    """Execute the full pre-unblinding control swarm (>=2,400 injections + >=2,400 nulls)."""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    ctx = PhysicsContext.load()

    injection_summary: Dict[str, Any] = {}
    null_summary: Dict[str, Any] = {}
    cross_tasks: List[Tuple[str, ObservationSet, float, int]] = []
    cross_c_results: List[Dict[str, float]] = []
    null_cross_tasks: List[Tuple[str, ObservationSet, int]] = []

    all_well_err: List[np.ndarray] = []
    all_well_cov: List[np.ndarray] = []
    all_step_err: List[np.ndarray] = []
    all_step_cov: List[np.ndarray] = []
    all_wind_err: List[np.ndarray] = []
    all_wind_cov: List[np.ndarray] = []
    all_null_chi2_red: List[np.ndarray] = []

    for m_idx, mode in enumerate(AUTOPILOT_MODES):
        tm = time.time()
        grid = build_forward_grid(ctx, mode, BTO_ARC_TIMES_SEC, BFO_CRUISE_TIMES_SEC, high_res=False)
        mode_inj: Dict[str, Any] = {}

        for kind, count, err_acc, cov_acc in [
            ("well_specified", n_well_per_mode, all_well_err, all_well_cov),
            ("speed_step", n_step_per_mode, all_step_err, all_step_cov),
            ("wind_bias", n_wind_per_mode, all_wind_err, all_wind_cov),
        ]:
            _, true_lats, obs_list, _ = _sample_planted_flights(
                ctx, mode, count, rng, lat_range=(-39.0, -25.0), perturb_kind=kind
            )
            p05, p50, p95, chi2_red = _score_grid_batch(grid, obs_list, n_workers=n_workers)
            err = p50 - true_lats
            covered = (true_lats >= p05) & (true_lats <= p95)
            err_acc.append(err)
            cov_acc.append(covered)
            mode_inj[kind] = {
                "n": count,
                "rmse_deg": float(np.sqrt(np.mean(err ** 2))),
                "mae_deg": float(np.mean(np.abs(err))),
                "bias_deg": float(np.mean(err)),
                "ci90_coverage": float(np.mean(covered)),
                "median_ci90_width_deg": float(np.median(p95 - p05)),
                "median_chi2_red": float(np.median(chi2_red)),
            }

            if kind == "well_specified":
                for j in range(min(n_cross_per_mode, count)):
                    cross_tasks.append((mode, obs_list[j], float(true_lats[j]), seed + 100 * m_idx + j))
                    cross_c_results.append({
                        "c_p05": float(p05[j]),
                        "c_p50": float(p50[j]),
                        "c_p95": float(p95[j]),
                        "c_chi2_red": float(chi2_red[j]),
                    })

        injection_summary[mode] = mode_inj

        # Scrambled-BTO/BFO null controls (50% arc-permuted, 50% random uniform)
        n_perm = n_null_per_mode // 2
        n_rand = n_null_per_mode - n_perm
        _, _, base_obs, _ = _sample_planted_flights(ctx, mode, n_perm, rng, perturb_kind="well_specified")
        null_obs_list: List[ObservationSet] = []
        for i in range(n_perm):
            bto_p = base_obs[i].bto_obs_us.copy()
            bfo_p = base_obs[i].bfo_obs_hz.copy()
            # Ensure non-identity permutation
            perm_bto = rng.permutation(len(bto_p))
            while np.all(perm_bto == np.arange(len(bto_p))):
                perm_bto = rng.permutation(len(bto_p))
            perm_bfo = rng.permutation(len(bfo_p))
            while np.all(perm_bfo == np.arange(len(bfo_p))):
                perm_bfo = rng.permutation(len(bfo_p))
            null_obs_list.append(ObservationSet(
                bto_times=BTO_ARC_TIMES_SEC,
                bto_obs_us=bto_p[perm_bto],
                bto_sigmas_us=BTO_ARC_SIGMAS_US,
                bfo_times=BFO_CRUISE_TIMES_SEC,
                bfo_obs_hz=bfo_p[perm_bfo],
                bfo_sigmas_hz=BFO_CRUISE_SIGMAS_HZ,
                label=f"null_perm_{mode}_{i}",
            ))
        for i in range(n_rand):
            null_obs_list.append(ObservationSet(
                bto_times=BTO_ARC_TIMES_SEC,
                bto_obs_us=rng.uniform(11000.0, 19500.0, size=len(BTO_ARC_TIMES_SEC)),
                bto_sigmas_us=BTO_ARC_SIGMAS_US,
                bfo_times=BFO_CRUISE_TIMES_SEC,
                bfo_obs_hz=rng.uniform(70.0, 270.0, size=len(BFO_CRUISE_TIMES_SEC)),
                bfo_sigmas_hz=BFO_CRUISE_SIGMAS_HZ,
                label=f"null_rand_{mode}_{i}",
            ))

        _, _, _, null_chi2_red = _score_grid_batch(grid, null_obs_list, n_workers=n_workers)
        all_null_chi2_red.append(null_chi2_red)
        null_summary[mode] = {
            "n": n_null_per_mode,
            "fpr_chi2_red_le_2": float(np.mean(null_chi2_red <= 2.0)),
            "median_chi2_red": float(np.median(null_chi2_red)),
            "p01_chi2_red": float(np.percentile(null_chi2_red, 1.0)),
            "min_chi2_red": float(np.min(null_chi2_red)),
        }
        for j in range(min(n_null_cross_per_mode, len(null_obs_list))):
            null_cross_tasks.append((mode, null_obs_list[j], seed + 5000 + 100 * m_idx + j))

        print(
            f"[controls] mode={mode:18s} done in {time.time()-tm:.1f}s | "
            f"well RMSE={mode_inj['well_specified']['rmse_deg']:.2f} deg, "
            f"cov90={mode_inj['well_specified']['ci90_coverage']:.3f} | "
            f"null FPR={null_summary[mode]['fpr_chi2_red_le_2']:.4f}",
            flush=True,
        )

    # Parallel cross-solver verification (Solver A & Solver B vs Solver C)
    print(f"[controls] Running cross-solver A/B verification ({len(cross_tasks)} inj + {len(null_cross_tasks)} nulls) on {n_workers} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        ab_inj = list(ex.map(_cross_solver_worker, cross_tasks))
        ab_null = list(ex.map(_null_solver_worker, null_cross_tasks))

    # Aggregate cross-solver metrics
    diff_ab = np.array([abs(r["a_p50"] - r["b_p50"]) for r in ab_inj])
    diff_bc = np.array([abs(r["b_p50"] - c["c_p50"]) for r, c in zip(ab_inj, cross_c_results)])
    diff_ac = np.array([abs(r["a_p50"] - c["c_p50"]) for r, c in zip(ab_inj, cross_c_results)])
    a_err = np.array([r["a_p50"] - r["true_lat"] for r in ab_inj])
    b_err = np.array([r["b_p50"] - r["true_lat"] for r in ab_inj])
    a_cov = np.array([r["a_p05"] <= r["true_lat"] <= r["a_p95"] for r in ab_inj])
    b_cov = np.array([r["b_p05"] <= r["true_lat"] <= r["b_p95"] for r in ab_inj])

    well_err_all = np.concatenate(all_well_err)
    well_cov_all = np.concatenate(all_well_cov)
    step_err_all = np.concatenate(all_step_err)
    step_cov_all = np.concatenate(all_step_cov)
    wind_err_all = np.concatenate(all_wind_err)
    wind_cov_all = np.concatenate(all_wind_cov)
    null_chi2_all = np.concatenate(all_null_chi2_red)

    overall_well_rmse = float(np.sqrt(np.mean(well_err_all ** 2)))
    overall_well_cov = float(np.mean(well_cov_all))
    overall_null_fpr = float(np.mean(null_chi2_all <= 2.0))

    gate2_pass = (overall_well_rmse <= 1.5) and (0.80 <= overall_well_cov <= 0.98)
    gate3_pass = overall_null_fpr < 0.01

    report = {
        "runtime_sec": round(time.time() - t0, 2),
        "n_injections_total": int(len(well_err_all) + len(step_err_all) + len(wind_err_all)),
        "n_nulls_total": int(len(null_chi2_all)),
        "overall_injections": {
            "well_specified": {
                "n": int(len(well_err_all)),
                "rmse_deg": overall_well_rmse,
                "mae_deg": float(np.mean(np.abs(well_err_all))),
                "bias_deg": float(np.mean(well_err_all)),
                "ci90_coverage": overall_well_cov,
            },
            "speed_step": {
                "n": int(len(step_err_all)),
                "rmse_deg": float(np.sqrt(np.mean(step_err_all ** 2))),
                "mae_deg": float(np.mean(np.abs(step_err_all))),
                "bias_deg": float(np.mean(step_err_all)),
                "ci90_coverage": float(np.mean(step_cov_all)),
            },
            "wind_bias": {
                "n": int(len(wind_err_all)),
                "rmse_deg": float(np.sqrt(np.mean(wind_err_all ** 2))),
                "mae_deg": float(np.mean(np.abs(wind_err_all))),
                "bias_deg": float(np.mean(wind_err_all)),
                "ci90_coverage": float(np.mean(wind_cov_all)),
            },
        },
        "overall_nulls": {
            "n": int(len(null_chi2_all)),
            "fpr_chi2_red_le_2": overall_null_fpr,
            "median_chi2_red": float(np.median(null_chi2_all)),
            "p01_chi2_red": float(np.percentile(null_chi2_all, 1.0)),
            "min_chi2_red": float(np.min(null_chi2_all)),
        },
        "cross_solver_benchmark": {
            "n_inj": len(ab_inj),
            "solver_a_rmse_deg": float(np.sqrt(np.mean(a_err ** 2))),
            "solver_a_ci90_cov": float(np.mean(a_cov)),
            "solver_b_rmse_deg": float(np.sqrt(np.mean(b_err ** 2))),
            "solver_b_ci90_cov": float(np.mean(b_cov)),
            "median_abs_diff_ab_deg": float(np.median(diff_ab)),
            "median_abs_diff_bc_deg": float(np.median(diff_bc)),
            "median_abs_diff_ac_deg": float(np.median(diff_ac)),
            "n_nulls_ab": len(ab_null),
            "solver_a_null_fpr": float(np.mean([r["a_chi2_red"] <= 2.0 for r in ab_null])),
            "solver_b_null_fpr": float(np.mean([r["b_chi2_red"] <= 2.0 for r in ab_null])),
        },
        "by_mode_injections": injection_summary,
        "by_mode_nulls": null_summary,
        "gates": {
            "gate2_injections_pass": gate2_pass,
            "gate3_nulls_pass": gate3_pass,
            "all_controls_pass": gate2_pass and gate3_pass,
        },
    }

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    rep = run_all_controls(out_path=Path("results/controls_report.json"))
    print(json.dumps(rep["overall_injections"], indent=2))
    print(json.dumps(rep["overall_nulls"], indent=2))
    print(json.dumps(rep["cross_solver_benchmark"], indent=2))
    print("GATES:", rep["gates"])
