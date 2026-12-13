"""Vectorized BTO+BFO likelihood, prior bounds, and chi-squared diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .physics import PhysicsContext, predict_bfo_hz, predict_bto_us
from .raw_data import (
    NOMINAL_BFO_BIAS_HZ,
    NOMINAL_BTO_BIAS_US,
    ObservationSet,
    hms_to_sec,
)
from .trajectory import PerturbationConfig, TrajectoryBatchResult, WindConfig, simulate_batch


@dataclass(frozen=True)
class NuisanceConfig:
    """Nuisance parameters for sensitivity and robustness sweeps."""
    bto_bias_offset_us: float = 0.0
    bfo_bias_offset_hz: float = 0.0
    ocxo_drift_hz_hr: float = 0.0
    wind_cfg: WindConfig = WindConfig()


def get_param_bounds(mode: str) -> Tuple[np.ndarray, np.ndarray, Tuple[str, ...]]:
    """Return (lower, upper, names) for the parameter vector of each autopilot mode.

    Frozen in FREEZE.md before unblinding.
    """
    t1_lo = hms_to_sec(18, 26, 0)
    t1_hi = hms_to_sec(18, 45, 0)
    if mode in ("const_true_track", "const_true_heading"):
        lo = np.array([0.72, 29000.0, 155.0, t1_lo], dtype=np.float64)
        hi = np.array([0.86, 41000.0, 215.0, t1_hi], dtype=np.float64)
        names = ("mach", "alt_ft", "angle_deg", "t_turn_sec")
        return lo, hi, names
    if mode == "const_mag_heading":
        lo = np.array([0.72, 29000.0, 155.0, t1_lo], dtype=np.float64)
        hi = np.array([0.86, 41000.0, 225.0, t1_hi], dtype=np.float64)
        names = ("mach", "alt_ft", "mag_hdg_deg", "t_turn_sec")
        return lo, hi, names
    if mode == "single_turn":
        t2_lo = hms_to_sec(19, 20, 0)
        t2_hi = hms_to_sec(19, 55, 0)
        lo = np.array([0.72, 29000.0, 150.0, t1_lo, 150.0, t2_lo], dtype=np.float64)
        hi = np.array([0.86, 41000.0, 220.0, t1_hi, 220.0, t2_hi], dtype=np.float64)
        names = ("mach", "alt_ft", "hdg1_deg", "t_turn1_sec", "hdg2_deg", "t_turn2_sec")
        return lo, hi, names
    raise ValueError(f"Unknown mode: {mode}")


def predict_observations_batch(
    ctx: PhysicsContext,
    sim: TrajectoryBatchResult,
    bto_times: np.ndarray,
    bfo_times: np.ndarray,
    nuisance: NuisanceConfig = NuisanceConfig(),
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute predicted (bto_us, bfo_hz) arrays of shapes (N, n_bto), (N, n_bfo)."""
    bto_pred = predict_bto_us(
        ctx.ephem,
        bto_times[None, :],
        sim.bto_lat,
        sim.bto_lon,
        sim.bto_alt_m,
        bto_bias_us=NOMINAL_BTO_BIAS_US + nuisance.bto_bias_offset_us,
    )
    bfo_pred = predict_bfo_hz(
        ctx.ephem,
        bfo_times[None, :],
        sim.bfo_lat,
        sim.bfo_lon,
        sim.bfo_alt_m,
        sim.bfo_ve_ms,
        sim.bfo_vn_ms,
        v_up_ms=0.0,
        bfo_bias_hz=NOMINAL_BFO_BIAS_HZ + nuisance.bfo_bias_offset_hz,
        ocxo_drift_hz_hr=nuisance.ocxo_drift_hz_hr,
    )
    return bto_pred, bfo_pred


def chi2_from_predictions(
    obs: ObservationSet,
    bto_pred: np.ndarray,
    bfo_pred: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (chi2_total, chi2_bto, chi2_bfo) for batched predictions."""
    r_bto = (bto_pred - obs.bto_obs_us[None, :]) / obs.bto_sigmas_us[None, :]
    r_bfo = (bfo_pred - obs.bfo_obs_hz[None, :]) / obs.bfo_sigmas_hz[None, :]
    chi2_bto = np.sum(r_bto * r_bto, axis=-1)
    chi2_bfo = np.sum(r_bfo * r_bfo, axis=-1)
    return chi2_bto + chi2_bfo, chi2_bto, chi2_bfo


def evaluate_batch(
    ctx: PhysicsContext,
    mode: str,
    params: np.ndarray,
    obs: ObservationSet,
    nuisance: NuisanceConfig = NuisanceConfig(),
    perturb: PerturbationConfig | None = None,
    dt_max_sec: float = 120.0,
) -> dict[str, np.ndarray]:
    """Simulate a batch of trajectories and compute log-likelihood, chi2, and 7th-arc endpoints."""
    sim = simulate_batch(
        ctx=ctx,
        mode=mode,
        params=params,
        bto_times=obs.bto_times,
        bfo_times=obs.bfo_times,
        wind_cfg=nuisance.wind_cfg,
        perturb=perturb,
        dt_max_sec=dt_max_sec,
    )
    bto_pred, bfo_pred = predict_observations_batch(ctx, sim, obs.bto_times, obs.bfo_times, nuisance)
    chi2_tot, chi2_bto, chi2_bfo = chi2_from_predictions(obs, bto_pred, bfo_pred)
    # Gaussian log-likelihood (constant normalization dropped for ratios, kept exact here)
    log_norm = -0.5 * (
        np.sum(np.log(2.0 * np.pi * obs.bto_sigmas_us ** 2))
        + np.sum(np.log(2.0 * np.pi * obs.bfo_sigmas_hz ** 2))
    )
    loglik = log_norm - 0.5 * chi2_tot
    return {
        "loglik": loglik,
        "chi2": chi2_tot,
        "chi2_bto": chi2_bto,
        "chi2_bfo": chi2_bfo,
        "arc7_lat": sim.arc7_lat,
        "arc7_lon": sim.arc7_lon,
        "bto_pred": bto_pred,
        "bfo_pred": bfo_pred,
    }


def dof_for_mode(mode: str, obs: ObservationSet) -> int:
    lo, _, _ = get_param_bounds(mode)
    n_obs = len(obs.bto_obs_us) + len(obs.bfo_obs_hz)
    return max(1, n_obs - len(lo))
