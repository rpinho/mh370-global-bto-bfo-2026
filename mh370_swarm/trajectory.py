"""Vectorized WGS-84 RK2 trajectory integrator for 4 MH370 autopilot modes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence

import numpy as np

from .physics import (
    PhysicsContext,
    WGS84_A_KM,
    WGS84_E2,
    isa_speed_of_sound_ms,
)
from .raw_data import (
    BFO_CRUISE_TIMES_SEC,
    BTO_ARC_TIMES_SEC,
    RADAR_INIT_TRACK_DEG,
    RADAR_LAT_DEG,
    RADAR_LON_DEG,
    RADAR_T_SEC,
)

AUTOPILOT_MODES = (
    "const_true_track",
    "const_true_heading",
    "const_mag_heading",
    "single_turn",
)

FT_TO_M = 0.3048
WGS84_A_M = WGS84_A_KM * 1000.0


@dataclass(frozen=True)
class WindConfig:
    scale: float = 1.0
    u_bias_ms: float = 0.0
    v_bias_ms: float = 0.0


@dataclass(frozen=True)
class PerturbationConfig:
    """Optional trajectory perturbations for synthetic injection & assumption tests."""
    mach_step: float = 0.0
    t_mach_step_sec: float = 21 * 3600.0 + 41 * 60.0
    late_turn_deg: float = 0.0
    t_late_turn_sec: float = 22 * 3600.0 + 41 * 60.0 + 22.0


@dataclass
class TrajectoryBatchResult:
    """State vectors evaluated at all requested BTO and BFO timestamps."""
    bto_lat: np.ndarray     # (N, n_bto)
    bto_lon: np.ndarray     # (N, n_bto)
    bto_alt_m: np.ndarray   # (N, n_bto)
    bfo_lat: np.ndarray     # (N, n_bfo)
    bfo_lon: np.ndarray     # (N, n_bfo)
    bfo_alt_m: np.ndarray   # (N, n_bfo)
    bfo_ve_ms: np.ndarray   # (N, n_bfo)
    bfo_vn_ms: np.ndarray   # (N, n_bfo)

    @property
    def arc7_lat(self) -> np.ndarray:
        return self.bto_lat[:, -1]

    @property
    def arc7_lon(self) -> np.ndarray:
        return self.bto_lon[:, -1]


def _dlat_dlon_deg_per_s(
    lat_deg: np.ndarray,
    ve_ms: np.ndarray,
    vn_ms: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """WGS-84 exact local geodetic rates (deg/s) from ENU ground velocity (m/s)."""
    lat_rad = np.deg2rad(lat_deg)
    sin_lat = np.sin(lat_rad)
    cos_lat = np.maximum(np.cos(lat_rad), 1e-6)
    denom = 1.0 - WGS84_E2 * sin_lat * sin_lat
    # Meridional radius of curvature M and prime vertical radius N
    R_N = WGS84_A_M / np.sqrt(denom)
    R_M = WGS84_A_M * (1.0 - WGS84_E2) / (denom * np.sqrt(denom))
    dlat_deg = np.rad2deg(vn_ms / R_M)
    dlon_deg = np.rad2deg(ve_ms / (R_N * cos_lat))
    return dlat_deg, dlon_deg


def _velocity_ms(
    ctx: PhysicsContext,
    mode: str,
    t_sec: float,
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    mach: np.ndarray,
    alt_m: np.ndarray,
    angle1_deg: np.ndarray,
    t_turn1_sec: np.ndarray,
    angle2_deg: np.ndarray | None,
    t_turn2_sec: np.ndarray | None,
    wind_cfg: WindConfig,
    perturb: PerturbationConfig | None,
    dt_step: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute ground velocity (ve_ms, vn_ms) for a batch of N aircraft at scalar time t_sec.

    When dt_step > 0 (during an integration step over [t_sec, t_sec + dt_step]),
    uses exact continuous sub-step fractions for turn transitions so the trajectory
    is both O(dt^2)-accurate and continuously differentiable in t_turn1 / t_turn2.
    """
    eff_mach = mach
    if perturb is not None and perturb.mach_step != 0.0 and t_sec >= perturb.t_mach_step_sec:
        eff_mach = mach + perturb.mach_step

    tas_ms = eff_mach * isa_speed_of_sound_ms(alt_m)
    u_w, v_w = ctx.wind.uv_ms(
        t_sec, lat_deg, lon_deg,
        scale=wind_cfg.scale,
        u_bias_ms=wind_cfg.u_bias_ms,
        v_bias_ms=wind_cfg.v_bias_ms,
    )

    if dt_step > 0.0:
        f_pre = np.clip((t_turn1_sec - t_sec) / dt_step, 0.0, 1.0)
    else:
        f_pre = (t_sec < t_turn1_sec).astype(np.float64)

    late_delta = 0.0
    if perturb is not None and perturb.late_turn_deg != 0.0 and t_sec >= perturb.t_late_turn_sec:
        late_delta = perturb.late_turn_deg

    if mode == "const_true_track":
        trk_rad = np.deg2rad(angle1_deg + late_delta)
        ux = np.sin(trk_rad)
        uy = np.cos(trk_rad)
        w_along = u_w * ux + v_w * uy
        w_sq = u_w * u_w + v_w * v_w
        disc = np.maximum(w_along * w_along - w_sq + tas_ms * tas_ms, 1.0)
        gs = w_along + np.sqrt(disc)
        ve_post = gs * ux
        vn_post = gs * uy
    elif mode == "const_true_heading":
        hdg_rad = np.deg2rad(angle1_deg + late_delta)
        ve_post = tas_ms * np.sin(hdg_rad) + u_w
        vn_post = tas_ms * np.cos(hdg_rad) + v_w
    elif mode == "const_mag_heading":
        decl_deg = ctx.igrf(lat_deg, lon_deg)
        # True Heading = Magnetic Heading + Declination (East positive, West negative)
        hdg_true_rad = np.deg2rad(angle1_deg + decl_deg + late_delta)
        ve_post = tas_ms * np.sin(hdg_true_rad) + u_w
        vn_post = tas_ms * np.cos(hdg_true_rad) + v_w
    elif mode == "single_turn":
        assert angle2_deg is not None and t_turn2_sec is not None
        h1_rad = np.deg2rad(angle1_deg + late_delta)
        h2_rad = np.deg2rad(angle2_deg + late_delta)
        ve1_leg = tas_ms * np.sin(h1_rad) + u_w
        vn1_leg = tas_ms * np.cos(h1_rad) + v_w
        ve2_leg = tas_ms * np.sin(h2_rad) + u_w
        vn2_leg = tas_ms * np.cos(h2_rad) + v_w
        if dt_step > 0.0:
            f_leg1 = np.clip((t_turn2_sec - t_sec) / dt_step, 0.0, 1.0)
        else:
            f_leg1 = (t_sec < t_turn2_sec).astype(np.float64)
        ve_post = f_leg1 * ve1_leg + (1.0 - f_leg1) * ve2_leg
        vn_post = f_leg1 * vn1_leg + (1.0 - f_leg1) * vn2_leg
    else:
        raise ValueError(f"Unknown autopilot mode: {mode}")

    if np.any(f_pre > 0.0):
        trk0_rad = np.deg2rad(RADAR_INIT_TRACK_DEG)
        ux0 = np.sin(trk0_rad)
        uy0 = np.cos(trk0_rad)
        w_along0 = u_w * ux0 + v_w * uy0
        w_sq = u_w * u_w + v_w * v_w
        disc0 = np.maximum(w_along0 * w_along0 - w_sq + tas_ms * tas_ms, 1.0)
        gs0 = w_along0 + np.sqrt(disc0)
        ve_pre = gs0 * ux0
        vn_pre = gs0 * uy0
        ve = f_pre * ve_pre + (1.0 - f_pre) * ve_post
        vn = f_pre * vn_pre + (1.0 - f_pre) * vn_post
        return ve, vn
    return ve_post, vn_post


def simulate_batch(
    ctx: PhysicsContext,
    mode: str,
    params: np.ndarray,
    bto_times: np.ndarray = BTO_ARC_TIMES_SEC,
    bfo_times: np.ndarray = BFO_CRUISE_TIMES_SEC,
    wind_cfg: WindConfig = WindConfig(),
    perturb: PerturbationConfig | None = None,
    dt_max_sec: float = 120.0,
    lat0_deg: float = RADAR_LAT_DEG,
    lon0_deg: float = RADAR_LON_DEG,
) -> TrajectoryBatchResult:
    """Propagate a batch of N trajectories from 18:22:12 UTC to 00:19:29 UTC.

    params shape: (N, D) where:
      - For const_true_track / const_true_heading / const_mag_heading (D=4):
          [mach, alt_ft, angle_deg, t_turn_sec]
      - For single_turn (D=6):
          [mach, alt_ft, hdg1_deg, t_turn1_sec, hdg2_deg, t_turn2_sec]
    """
    p = np.atleast_2d(np.asarray(params, dtype=np.float64))
    n = p.shape[0]
    mach = p[:, 0]
    alt_m = p[:, 1] * FT_TO_M
    angle1 = p[:, 2]
    t_turn1 = p[:, 3]
    if mode == "single_turn":
        angle2 = p[:, 4]
        t_turn2 = p[:, 5]
    else:
        angle2 = None
        t_turn2 = None

    # Build sorted integration time grid including all exact observation timestamps
    obs_all = np.unique(np.concatenate(([RADAR_T_SEC], bto_times, bfo_times)))
    grid_pts = [RADAR_T_SEC]
    for t_next in obs_all[1:]:
        t_prev = grid_pts[-1]
        n_steps = max(1, int(np.ceil((t_next - t_prev) / dt_max_sec)))
        sub = np.linspace(t_prev, t_next, n_steps + 1)[1:]
        grid_pts.extend(sub.tolist())
    t_grid = np.asarray(grid_pts, dtype=np.float64)

    # Map observation timestamps to exact grid indices
    bto_idx = np.searchsorted(t_grid, bto_times)
    bfo_idx = np.searchsorted(t_grid, bfo_times)
    bto_lookup: Dict[int, int] = {int(idx): i for i, idx in enumerate(bto_idx)}
    bfo_lookup: Dict[int, int] = {int(idx): i for i, idx in enumerate(bfo_idx)}

    bto_lat = np.empty((n, len(bto_times)), dtype=np.float64)
    bto_lon = np.empty((n, len(bto_times)), dtype=np.float64)
    bto_alt = np.repeat(alt_m[:, None], len(bto_times), axis=1)

    bfo_lat = np.empty((n, len(bfo_times)), dtype=np.float64)
    bfo_lon = np.empty((n, len(bfo_times)), dtype=np.float64)
    bfo_alt = np.repeat(alt_m[:, None], len(bfo_times), axis=1)
    bfo_ve = np.empty((n, len(bfo_times)), dtype=np.float64)
    bfo_vn = np.empty((n, len(bfo_times)), dtype=np.float64)

    lat = np.full(n, lat0_deg, dtype=np.float64)
    lon = np.full(n, lon0_deg, dtype=np.float64)

    for k in range(len(t_grid)):
        tk = float(t_grid[k])
        if k in bto_lookup:
            j = bto_lookup[k]
            bto_lat[:, j] = lat
            bto_lon[:, j] = lon
        if k in bfo_lookup:
            j = bfo_lookup[k]
            ve_k, vn_k = _velocity_ms(
                ctx, mode, tk, lat, lon, mach, alt_m,
                angle1, t_turn1, angle2, t_turn2, wind_cfg, perturb
            )
            bfo_lat[:, j] = lat
            bfo_lon[:, j] = lon
            bfo_ve[:, j] = ve_k
            bfo_vn[:, j] = vn_k

        if k + 1 < len(t_grid):
            dt = float(t_grid[k + 1] - tk)
            # RK2 midpoint step with exact sub-step fractional turn blending
            ve1, vn1 = _velocity_ms(
                ctx, mode, tk, lat, lon, mach, alt_m,
                angle1, t_turn1, angle2, t_turn2, wind_cfg, perturb, dt_step=dt
            )
            dlat1, dlon1 = _dlat_dlon_deg_per_s(lat, ve1, vn1)
            lat_mid = lat + 0.5 * dt * dlat1
            lon_mid = lon + 0.5 * dt * dlon1

            ve2, vn2 = _velocity_ms(
                ctx, mode, tk, lat_mid, lon_mid, mach, alt_m,
                angle1, t_turn1, angle2, t_turn2, wind_cfg, perturb, dt_step=dt
            )
            dlat2, dlon2 = _dlat_dlon_deg_per_s(lat_mid, ve2, vn2)
            lat = lat + dt * dlat2
            lon = lon + dt * dlon2

    return TrajectoryBatchResult(
        bto_lat=bto_lat,
        bto_lon=bto_lon,
        bto_alt_m=bto_alt,
        bfo_lat=bfo_lat,
        bfo_lon=bfo_lon,
        bfo_alt_m=bfo_alt,
        bfo_ve_ms=bfo_ve,
        bfo_vn_ms=bfo_vn,
    )
