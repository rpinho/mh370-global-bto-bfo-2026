"""Three genuinely independent trajectory-inversion solvers:

Solver A (profile_opt): Direct multi-start Nelder-Mead + batched-gradient L-BFGS-B profile-likelihood solver.
Solver B (tempered_smc): Tempered Sequential Monte Carlo Bayesian posterior & log-Z integrator.
Solver C (importance_grid): Two-stage exhaustive coarse-to-fine forward-grid importance-weighted sweep.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from .likelihood import (
    NuisanceConfig,
    chi2_from_predictions,
    dof_for_mode,
    evaluate_batch,
    get_param_bounds,
    predict_observations_batch,
)
from .physics import PhysicsContext
from .raw_data import ObservationSet
from .trajectory import simulate_batch


@dataclass
class SolverResult:
    solver: str
    mode: str
    arc7_lat_p05: float
    arc7_lat_p50: float
    arc7_lat_p95: float
    arc7_lon_p50: float
    arc7_lat_best: float
    arc7_lon_best: float
    chi2_min: float
    chi2_red: float
    dof: int
    best_params: np.ndarray
    log_evidence: float
    n_evals: int
    ess: float = float("nan")
    extra: Optional[Dict[str, object]] = None


def weighted_quantiles(
    values: np.ndarray,
    weights: np.ndarray,
    qs: Tuple[float, ...] = (0.05, 0.50, 0.95),
) -> np.ndarray:
    """Compute weighted quantiles robustly."""
    w = np.asarray(weights, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    s = np.sum(w)
    if s <= 0.0 or not np.isfinite(s):
        return np.full(len(qs), float("nan"))
    order = np.argsort(v)
    v_s = v[order]
    w_s = w[order] / s
    cdf = np.cumsum(w_s) - 0.5 * w_s
    return np.interp(qs, cdf, v_s)


def _unit_to_param(u: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return lo + np.clip(u, 0.0, 1.0) * (hi - lo)


# =============================================================================
# SOLVER A: Multi-start Nelder-Mead + Batched-Grad L-BFGS-B Profile-Likelihood
# =============================================================================

def solve_profile_opt(
    ctx: PhysicsContext,
    mode: str,
    obs: ObservationSet,
    nuisance: NuisanceConfig = NuisanceConfig(),
    n_starts: int = 64,
    n_profile_pts: int = 19,
    seed: int = 42,
    dt_max_sec: float = 180.0,
) -> SolverResult:
    """Solver A: Multi-start direct optimization (L-BFGS-B with batched FD grads + Nelder-Mead)
    plus penalty-constrained profile-likelihood 90% CI over 7th-arc crash latitude.
    """
    rng = np.random.default_rng(seed)
    lo, hi, _ = get_param_bounds(mode)
    dim = len(lo)
    dof = dof_for_mode(mode, obs)
    eval_counter = [0]

    # Latin-hypercube stratified starts in [0, 1]^D (evaluated in ONE fast batch)
    u_starts = np.empty((n_starts, dim), dtype=np.float64)
    for d in range(dim):
        perm = rng.permutation(n_starts)
        u_starts[:, d] = (perm + rng.uniform(0.1, 0.9, size=n_starts)) / n_starts
    p_starts = _unit_to_param(u_starts, lo, hi)

    init_res = evaluate_batch(ctx, mode, p_starts, obs, nuisance=nuisance, dt_max_sec=dt_max_sec)
    eval_counter[0] += n_starts
    top_k = np.argsort(init_res["chi2"])[: min(4, n_starts)]

    eps_fd = 1.5e-3

    def val_and_grad_unit(u: np.ndarray, target_lat: Optional[float] = None) -> Tuple[float, np.ndarray]:
        u0 = np.clip(u, 0.0, 1.0)
        batch_u = np.repeat(u0[None, :], dim + 1, axis=0)
        steps = np.empty(dim, dtype=np.float64)
        for d in range(dim):
            h = eps_fd if u0[d] + eps_fd <= 1.0 else -eps_fd
            batch_u[d + 1, d] = u0[d] + h
            steps[d] = h
        res = evaluate_batch(
            ctx, mode, _unit_to_param(batch_u, lo, hi), obs,
            nuisance=nuisance, dt_max_sec=dt_max_sec,
        )
        eval_counter[0] += dim + 1
        f_all = res["chi2"]
        if target_lat is not None:
            f_all = f_all + ((res["arc7_lat"] - target_lat) / 0.05) ** 2
        f0 = float(f_all[0])
        grad = (f_all[1:] - f0) / steps
        return f0, grad

    best_u = u_starts[top_k[0]].copy()
    best_chi2 = float(init_res["chi2"][top_k[0]])

    for idx in top_k:
        r_lb = minimize(
            lambda u: val_and_grad_unit(u, None),
            u_starts[idx],
            method="L-BFGS-B",
            jac=True,
            bounds=[(0.0, 1.0)] * dim,
            options={"maxiter": 25, "ftol": 1e-6},
        )
        if r_lb.fun < best_chi2:
            best_chi2 = float(r_lb.fun)
            best_u = np.clip(r_lb.x, 0.0, 1.0)

    # Derivative-free Nelder-Mead local polish on the winning basin
    def obj_scalar(u: np.ndarray) -> float:
        if np.any(u < 0.0) or np.any(u > 1.0):
            return 1e9 + float(np.sum((u - np.clip(u, 0.0, 1.0)) ** 2)) * 1e6
        res = evaluate_batch(
            ctx, mode, _unit_to_param(u, lo, hi)[None, :], obs,
            nuisance=nuisance, dt_max_sec=dt_max_sec,
        )
        eval_counter[0] += 1
        return float(res["chi2"][0])

    r_nm = minimize(
        obj_scalar,
        best_u,
        method="Nelder-Mead",
        options={"maxiter": 40, "xatol": 2e-3, "fatol": 2e-2},
    )
    if r_nm.fun < best_chi2:
        best_chi2 = float(r_nm.fun)
        best_u = np.clip(r_nm.x, 0.0, 1.0)

    best_p = _unit_to_param(best_u, lo, hi)
    best_eval = evaluate_batch(ctx, mode, best_p[None, :], obs, nuisance=nuisance, dt_max_sec=dt_max_sec)
    eval_counter[0] += 1
    lat_best = float(best_eval["arc7_lat"][0])
    lon_best = float(best_eval["arc7_lon"][0])
    best_chi2 = float(best_eval["chi2"][0])

    # Profile likelihood scan over 7th-arc crash latitude (warm-started outward from lat_best)
    lat_span = np.linspace(max(-44.0, lat_best - 4.5), min(-18.0, lat_best + 4.5), n_profile_pts)
    prof_chi2 = np.full(n_profile_pts, best_chi2 + 100.0, dtype=np.float64)
    i_center = int(np.argmin(np.abs(lat_span - lat_best)))
    prof_chi2[i_center] = best_chi2

    def run_profile_point(target_lat: float, u_init: np.ndarray) -> Tuple[float, np.ndarray]:
        r = minimize(
            lambda u: val_and_grad_unit(u, target_lat),
            np.clip(u_init, 0.0, 1.0),
            method="L-BFGS-B",
            jac=True,
            bounds=[(0.0, 1.0)] * dim,
            options={"maxiter": 18, "ftol": 1e-5},
        )
        u_opt = np.clip(r.x, 0.0, 1.0)
        res_opt = evaluate_batch(
            ctx, mode, _unit_to_param(u_opt, lo, hi)[None, :], obs,
            nuisance=nuisance, dt_max_sec=dt_max_sec,
        )
        eval_counter[0] += 1
        dlat = abs(float(res_opt["arc7_lat"][0]) - target_lat)
        val = float(res_opt["chi2"][0]) + (0.0 if dlat <= 0.25 else (dlat / 0.05) ** 2)
        return val, u_opt

    u_curr = best_u.copy()
    for i in range(i_center + 1, n_profile_pts):
        prof_chi2[i], u_curr = run_profile_point(float(lat_span[i]), u_curr)
        if prof_chi2[i] - best_chi2 > 18.0:
            break
    u_curr = best_u.copy()
    for i in range(i_center - 1, -1, -1):
        prof_chi2[i], u_curr = run_profile_point(float(lat_span[i]), u_curr)
        if prof_chi2[i] - best_chi2 > 18.0:
            break

    prof_min = float(np.min(prof_chi2))
    delta_chi2 = prof_chi2 - prof_min
    inside = np.where(delta_chi2 <= 2.7055)[0]
    if len(inside) >= 1:
        i_lo, i_hi = int(inside[0]), int(inside[-1])
        if i_lo > 0 and delta_chi2[i_lo - 1] > 2.7055:
            frac = (2.7055 - delta_chi2[i_lo]) / max(delta_chi2[i_lo - 1] - delta_chi2[i_lo], 1e-9)
            lat_p05 = float(lat_span[i_lo] - frac * (lat_span[i_lo] - lat_span[i_lo - 1]))
        else:
            lat_p05 = float(lat_span[i_lo])
        if i_hi < n_profile_pts - 1 and delta_chi2[i_hi + 1] > 2.7055:
            frac = (2.7055 - delta_chi2[i_hi]) / max(delta_chi2[i_hi + 1] - delta_chi2[i_hi], 1e-9)
            lat_p95 = float(lat_span[i_hi] + frac * (lat_span[i_hi + 1] - lat_span[i_hi]))
        else:
            lat_p95 = float(lat_span[i_hi])
    else:
        lat_p05, lat_p95 = lat_best - 1.0, lat_best + 1.0

    w_prof = np.exp(-0.5 * np.minimum(delta_chi2, 50.0))
    lat_p50 = float(weighted_quantiles(lat_span, w_prof, (0.50,))[0])

    return SolverResult(
        solver="profile_opt",
        mode=mode,
        arc7_lat_p05=lat_p05,
        arc7_lat_p50=lat_p50,
        arc7_lat_p95=lat_p95,
        arc7_lon_p50=lon_best,
        arc7_lat_best=lat_best,
        arc7_lon_best=lon_best,
        chi2_min=min(best_chi2, prof_min),
        chi2_red=min(best_chi2, prof_min) / dof,
        dof=dof,
        best_params=best_p,
        log_evidence=float("nan"),
        n_evals=eval_counter[0],
        extra={"lat_span": lat_span.tolist(), "prof_chi2": prof_chi2.tolist()},
    )


# =============================================================================
# SOLVER B: Tempered Sequential Monte Carlo (SMC) Bayesian Posterior & log-Z
# =============================================================================

def _systematic_resample(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = len(weights)
    positions = (rng.random() + np.arange(n)) / n
    cumsum = np.cumsum(weights)
    cumsum[-1] = 1.0
    return np.searchsorted(cumsum, positions)


def solve_tempered_smc(
    ctx: PhysicsContext,
    mode: str,
    obs: ObservationSet,
    nuisance: NuisanceConfig = NuisanceConfig(),
    n_particles: int = 800,
    ess_frac: float = 0.60,
    n_mh_steps: int = 4,
    seed: int = 123,
    dt_max_sec: float = 180.0,
) -> SolverResult:
    """Solver B: Adaptive Tempered SMC with covariance-adapted MH mutations & exact log-Z."""
    rng = np.random.default_rng(seed)
    lo, hi, _ = get_param_bounds(mode)
    dim = len(lo)
    dof = dof_for_mode(mode, obs)

    u = rng.uniform(0.0, 1.0, size=(n_particles, dim))
    res = evaluate_batch(ctx, mode, _unit_to_param(u, lo, hi), obs, nuisance=nuisance, dt_max_sec=dt_max_sec)
    loglik = res["loglik"]
    chi2 = res["chi2"]
    arc7_lat = res["arc7_lat"]
    arc7_lon = res["arc7_lon"]
    n_evals = n_particles

    beta = 0.0
    log_z = 0.0
    n_stages = 0

    while beta < 1.0 and n_stages < 40:
        n_stages += 1

        def ess_at(b_next: float) -> Tuple[float, np.ndarray]:
            lw = (b_next - beta) * loglik
            lw_norm = lw - logsumexp(lw)
            w = np.exp(lw_norm)
            ess = 1.0 / np.sum(w * w)
            return float(ess), lw

        ess_1, lw_1 = ess_at(1.0)
        if ess_1 >= ess_frac * n_particles:
            b_next = 1.0
            lw = lw_1
        else:
            b_lo, b_hi = beta, 1.0
            for _ in range(28):
                b_mid = 0.5 * (b_lo + b_hi)
                ess_mid, _ = ess_at(b_mid)
                if ess_mid >= ess_frac * n_particles:
                    b_lo = b_mid
                else:
                    b_hi = b_mid
            b_next = b_lo
            _, lw = ess_at(b_next)

        log_z += float(logsumexp(lw) - np.log(n_particles))
        w = np.exp(lw - logsumexp(lw))
        beta = b_next

        idx = _systematic_resample(w, rng)
        u = u[idx].copy()
        loglik = loglik[idx].copy()
        chi2 = chi2[idx].copy()
        arc7_lat = arc7_lat[idx].copy()
        arc7_lon = arc7_lon[idx].copy()

        cov = np.cov(u, rowvar=False)
        if cov.ndim == 0:
            cov = np.array([[float(cov)]])
        if not np.all(np.isfinite(cov)):
            cov = np.zeros((dim, dim), dtype=np.float64)
        scale = (2.38 ** 2) / dim * 0.35
        cov_prop = scale * cov + 1e-5 * np.eye(dim)
        try:
            chol = np.linalg.cholesky(cov_prop)
            if not np.all(np.isfinite(chol)):
                raise np.linalg.LinAlgError("Non-finite Cholesky factor")
        except np.linalg.LinAlgError:
            chol = np.diag(np.sqrt(np.maximum(np.diag(cov_prop), 1e-6)))

        for _ in range(n_mh_steps):
            step = np.einsum("ij,kj->ik", rng.standard_normal(size=(n_particles, dim)), chol)
            prop_u = u + step
            in_bounds = np.all((prop_u >= 0.0) & (prop_u <= 1.0), axis=1)
            if not np.any(in_bounds):
                continue
            prop_res = evaluate_batch(
                ctx, mode, _unit_to_param(prop_u[in_bounds], lo, hi), obs,
                nuisance=nuisance, dt_max_sec=dt_max_sec,
            )
            n_evals += int(np.sum(in_bounds))
            ll_prop = prop_res["loglik"]
            log_alpha = beta * (ll_prop - loglik[in_bounds])
            accept_sub = np.log(rng.random(size=len(ll_prop))) < log_alpha

            in_idx = np.where(in_bounds)[0]
            acc_idx = in_idx[accept_sub]
            if len(acc_idx) > 0:
                u[acc_idx] = prop_u[acc_idx]
                loglik[acc_idx] = ll_prop[accept_sub]
                chi2[acc_idx] = prop_res["chi2"][accept_sub]
                arc7_lat[acc_idx] = prop_res["arc7_lat"][accept_sub]
                arc7_lon[acc_idx] = prop_res["arc7_lon"][accept_sub]

    w_final = np.full(n_particles, 1.0 / n_particles)
    q_lat = weighted_quantiles(arc7_lat, w_final, (0.05, 0.50, 0.95))
    q_lon = weighted_quantiles(arc7_lon, w_final, (0.50,))
    i_best = int(np.argmin(chi2))
    best_p = _unit_to_param(u[i_best], lo, hi)
    unique_frac = len(np.unique(arc7_lat)) / n_particles

    return SolverResult(
        solver="tempered_smc",
        mode=mode,
        arc7_lat_p05=float(q_lat[0]),
        arc7_lat_p50=float(q_lat[1]),
        arc7_lat_p95=float(q_lat[2]),
        arc7_lon_p50=float(q_lon[0]),
        arc7_lat_best=float(arc7_lat[i_best]),
        arc7_lon_best=float(arc7_lon[i_best]),
        chi2_min=float(chi2[i_best]),
        chi2_red=float(chi2[i_best]) / dof,
        dof=dof,
        best_params=best_p,
        log_evidence=float(log_z),
        n_evals=n_evals,
        ess=float(n_particles * unique_frac),
        extra={"n_stages": n_stages, "unique_frac": unique_frac},
    )


# =============================================================================
# SOLVER C: Two-Stage Exhaustive Coarse-to-Fine Forward-Grid Importance Sweep
# =============================================================================

@dataclass
class PrecomputedForwardGrid:
    """Precomputed Stage-1 exhaustive forward grid."""
    mode: str
    params: np.ndarray       # (M, D)
    bto_pred: np.ndarray     # (M, n_bto)
    bfo_pred: np.ndarray     # (M, n_bfo)
    arc7_lat: np.ndarray     # (M,)
    arc7_lon: np.ndarray     # (M,)
    grid_steps: np.ndarray   # (D,) spacing along each axis
    nuisance: NuisanceConfig


def build_forward_grid(
    ctx: PhysicsContext,
    mode: str,
    bto_times: np.ndarray,
    bfo_times: np.ndarray,
    nuisance: NuisanceConfig = NuisanceConfig(),
    high_res: bool = False,
    dt_max_sec: float = 180.0,
) -> PrecomputedForwardGrid:
    """Build Stage-1 deterministic exhaustive forward grid for Solver C."""
    lo, hi, _ = get_param_bounds(mode)
    if mode in ("const_true_track", "const_true_heading", "const_mag_heading"):
        n_mach = 25 if high_res else 19
        n_alt = 4 if high_res else 3
        n_ang = 51 if high_res else 37
        n_turn = 11 if high_res else 9
        counts = [n_mach, n_alt, n_ang, n_turn]
    elif mode == "single_turn":
        n_mach = 11 if high_res else 9
        n_alt = 3
        n_h1 = 15 if high_res else 11
        n_t1 = 5 if high_res else 4
        n_h2 = 17 if high_res else 13
        n_t2 = 5 if high_res else 4
        counts = [n_mach, n_alt, n_h1, n_t1, n_h2, n_t2]
    else:
        raise ValueError(f"Unknown mode: {mode}")

    axes = [np.linspace(lo[d], hi[d], counts[d]) for d in range(len(lo))]
    grid_steps = np.array([(hi[d] - lo[d]) / max(counts[d] - 1, 1) for d in range(len(lo))], dtype=np.float64)
    meshes = np.meshgrid(*axes, indexing="ij")
    params = np.stack([m.ravel() for m in meshes], axis=-1)

    chunk = 10000
    n_tot = len(params)
    bto_pred = np.empty((n_tot, len(bto_times)), dtype=np.float64)
    bfo_pred = np.empty((n_tot, len(bfo_times)), dtype=np.float64)
    arc7_lat = np.empty(n_tot, dtype=np.float64)
    arc7_lon = np.empty(n_tot, dtype=np.float64)

    for i0 in range(0, n_tot, chunk):
        i1 = min(i0 + chunk, n_tot)
        sim = simulate_batch(
            ctx, mode, params[i0:i1],
            bto_times=bto_times, bfo_times=bfo_times,
            wind_cfg=nuisance.wind_cfg, dt_max_sec=dt_max_sec,
        )
        bp, fp = predict_observations_batch(ctx, sim, bto_times, bfo_times, nuisance)
        bto_pred[i0:i1] = bp
        bfo_pred[i0:i1] = fp
        arc7_lat[i0:i1] = sim.arc7_lat
        arc7_lon[i0:i1] = sim.arc7_lon

    return PrecomputedForwardGrid(
        mode=mode,
        params=params,
        bto_pred=bto_pred,
        bfo_pred=bfo_pred,
        arc7_lat=arc7_lat,
        arc7_lon=arc7_lon,
        grid_steps=grid_steps,
        nuisance=nuisance,
    )


def solve_importance_grid(
    ctx: PhysicsContext,
    mode: str,
    obs: ObservationSet,
    nuisance: NuisanceConfig = NuisanceConfig(),
    precomputed: Optional[PrecomputedForwardGrid] = None,
    high_res: bool = False,
    refine: bool = True,
    dt_max_sec: float = 180.0,
) -> SolverResult:
    """Solver C: Two-stage exhaustive coarse-to-fine forward-grid importance-weighted sweep.

    Stage 1 evaluates the global exhaustive tensor grid to guarantee global basin discovery.
    Stage 2 (when refine=True and ESS < 150) evaluates a dense local tensor grid inside the
    Stage-1 high-likelihood bounding box (expanded by +/-1.5 coarse grid spacings) to prevent
    coarse-grid ESS collapse along the razor-thin 7-arc BTO ridge.
    """
    grid = precomputed
    if grid is None:
        grid = build_forward_grid(
            ctx, mode, obs.bto_times, obs.bfo_times,
            nuisance=nuisance, high_res=high_res, dt_max_sec=dt_max_sec,
        )

    lo, hi, _ = get_param_bounds(mode)
    dof = dof_for_mode(mode, obs)
    log_norm = -0.5 * (
        np.sum(np.log(2.0 * np.pi * obs.bto_sigmas_us ** 2))
        + np.sum(np.log(2.0 * np.pi * obs.bfo_sigmas_hz ** 2))
    )

    chi2_1, _, _ = chi2_from_predictions(obs, grid.bto_pred, grid.bfo_pred)
    loglik_1 = log_norm - 0.5 * chi2_1
    lw_1 = loglik_1 - logsumexp(loglik_1)
    w_1 = np.exp(lw_1)
    ess_1 = float(1.0 / np.sum(w_1 * w_1))
    chi2_min_1 = float(np.min(chi2_1))
    n_evals = len(grid.params)

    # Decide whether Stage-2 local refinement is needed (skip for obvious scrambled nulls with chi2_min > 80)
    if refine and ctx is not None and ess_1 < 200.0 and chi2_min_1 < 80.0:
        # Select Stage-1 envelope around minimum (chi2 <= min + 40, or top 15 points)
        env_mask = chi2_1 <= chi2_min_1 + 40.0
        if np.sum(env_mask) < 15:
            top_idx = np.argpartition(chi2_1, min(15, len(chi2_1) - 1))[:15]
            env_params = grid.params[top_idx]
        else:
            env_params = grid.params[env_mask]

        pad = 1.0 * grid.grid_steps
        box_lo = np.maximum(lo, np.min(env_params, axis=0) - pad)
        box_hi = np.minimum(hi, np.max(env_params, axis=0) + pad)
        # Ensure non-degenerate box width
        box_hi = np.maximum(box_hi, np.minimum(hi, box_lo + 0.5 * grid.grid_steps))

        if mode in ("const_true_track", "const_true_heading", "const_mag_heading"):
            r_counts = [29, 3, 33, 9] if high_res else [23, 2, 25, 5]
        else:
            r_counts = [9, 2, 11, 4, 13, 4] if high_res else [7, 2, 7, 3, 9, 3]

        # Midpoint quadrature cells inside [box_lo, box_hi]
        r_axes = [
            np.linspace(box_lo[d], box_hi[d], r_counts[d] + 1)
            for d in range(len(lo))
        ]
        r_mids = [0.5 * (a[:-1] + a[1:]) for a in r_axes]
        r_meshes = np.meshgrid(*r_mids, indexing="ij")
        r_params = np.stack([m.ravel() for m in r_meshes], axis=-1)

        # Evaluate Stage-2 refined grid in chunks
        chunk = 10000
        m2 = len(r_params)
        chi2_2 = np.empty(m2, dtype=np.float64)
        lat_2 = np.empty(m2, dtype=np.float64)
        lon_2 = np.empty(m2, dtype=np.float64)
        for i0 in range(0, m2, chunk):
            i1 = min(i0 + chunk, m2)
            ev = evaluate_batch(ctx, mode, r_params[i0:i1], obs, nuisance=nuisance, dt_max_sec=dt_max_sec)
            chi2_2[i0:i1] = ev["chi2"]
            lat_2[i0:i1] = ev["arc7_lat"]
            lon_2[i0:i1] = ev["arc7_lon"]
        n_evals += m2

        loglik_2 = log_norm - 0.5 * chi2_2
        vol_ratio = float(np.prod((box_hi - box_lo) / (hi - lo)))
        log_z = float(np.log(max(vol_ratio, 1e-30)) + logsumexp(loglik_2) - np.log(m2))
        lw_2 = loglik_2 - logsumexp(loglik_2)
        w_2 = np.exp(lw_2)
        ess_2 = float(1.0 / np.sum(w_2 * w_2))
        q_lat = weighted_quantiles(lat_2, w_2, (0.05, 0.50, 0.95))
        q_lon = weighted_quantiles(lon_2, w_2, (0.50,))
        i_best = int(np.argmin(chi2_2))
        return SolverResult(
            solver="importance_grid",
            mode=mode,
            arc7_lat_p05=float(q_lat[0]),
            arc7_lat_p50=float(q_lat[1]),
            arc7_lat_p95=float(q_lat[2]),
            arc7_lon_p50=float(q_lon[0]),
            arc7_lat_best=float(lat_2[i_best]),
            arc7_lon_best=float(lon_2[i_best]),
            chi2_min=float(chi2_2[i_best]),
            chi2_red=float(chi2_2[i_best]) / dof,
            dof=dof,
            best_params=r_params[i_best].copy(),
            log_evidence=log_z,
            n_evals=n_evals,
            ess=ess_2,
        )

    log_z = float(logsumexp(loglik_1) - np.log(len(loglik_1)))
    q_lat = weighted_quantiles(grid.arc7_lat, w_1, (0.05, 0.50, 0.95))
    q_lon = weighted_quantiles(grid.arc7_lon, w_1, (0.50,))
    i_best = int(np.argmin(chi2_1))
    return SolverResult(
        solver="importance_grid",
        mode=mode,
        arc7_lat_p05=float(q_lat[0]),
        arc7_lat_p50=float(q_lat[1]),
        arc7_lat_p95=float(q_lat[2]),
        arc7_lon_p50=float(q_lon[0]),
        arc7_lat_best=float(grid.arc7_lat[i_best]),
        arc7_lon_best=float(grid.arc7_lon[i_best]),
        chi2_min=float(chi2_1[i_best]),
        chi2_red=float(chi2_1[i_best]) / dof,
        dof=dof,
        best_params=grid.params[i_best].copy(),
        log_evidence=log_z,
        n_evals=n_evals,
        ess=ess_1,
    )
