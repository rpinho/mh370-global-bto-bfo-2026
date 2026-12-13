"""WGS-84 geometry, satellite ephemeris, BTO/BFO physics, IGRF & NCEP fields."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
from scipy.interpolate import CubicHermiteSpline, CubicSpline

from .raw_data import (
    C_LIGHT_KM_S,
    F_DOWN_HZ,
    F_UP_HZ,
    GES_PERTH_ECEF_KM,
    NOMINAL_BFO_BIAS_HZ,
    NOMINAL_BTO_BIAS_US,
    NOMINAL_SAT_LON_DEG,
    NOMINAL_SAT_R_KM,
    SAT_AFC_TABLE,
    SAT_TABLE2_POS,
    SAT_TABLE4,
    load_igrf_grid,
    load_ncep_winds,
)

# WGS-84 ellipsoid constants (km)
WGS84_A_KM = 6378.137
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)


def geodetic_to_ecef_km(
    lat_deg: np.ndarray | float,
    lon_deg: np.ndarray | float,
    alt_m: np.ndarray | float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert WGS-84 geodetic (lat_deg, lon_deg, alt_m) to ECEF (x, y, z) in km."""
    lat = np.deg2rad(lat_deg)
    lon = np.deg2rad(lon_deg)
    h_km = np.asarray(alt_m, dtype=np.float64) * 1e-3
    sin_lat = np.sin(lat)
    cos_lat = np.cos(lat)
    N = WGS84_A_KM / np.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
    x = (N + h_km) * cos_lat * np.cos(lon)
    y = (N + h_km) * cos_lat * np.sin(lon)
    z = (N * (1.0 - WGS84_E2) + h_km) * sin_lat
    return x, y, z


def enu_vel_to_ecef_kms(
    lat_deg: np.ndarray | float,
    lon_deg: np.ndarray | float,
    v_east_ms: np.ndarray | float,
    v_north_ms: np.ndarray | float,
    v_up_ms: np.ndarray | float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert local ENU velocity (m/s) to ECEF velocity (km/s)."""
    lat = np.deg2rad(lat_deg)
    lon = np.deg2rad(lon_deg)
    sin_lat = np.sin(lat)
    cos_lat = np.cos(lat)
    sin_lon = np.sin(lon)
    cos_lon = np.cos(lon)

    ve = np.asarray(v_east_ms, dtype=np.float64) * 1e-3
    vn = np.asarray(v_north_ms, dtype=np.float64) * 1e-3
    vu = np.asarray(v_up_ms, dtype=np.float64) * 1e-3

    vx = -sin_lon * ve - sin_lat * cos_lon * vn + cos_lat * cos_lon * vu
    vy = cos_lon * ve - sin_lat * sin_lon * vn + cos_lat * sin_lon * vu
    vz = cos_lat * vn + sin_lat * vu
    return vx, vy, vz


def isa_speed_of_sound_ms(alt_m: np.ndarray | float) -> np.ndarray:
    """ISA speed of sound (m/s) as a function of geometric altitude (m)."""
    h = np.asarray(alt_m, dtype=np.float64)
    # Troposphere up to 11,000 m: T = 288.15 - 0.0065 * h; lower stratosphere: 216.65 K
    T = np.where(h <= 11000.0, 288.15 - 0.0065 * h, 216.65)
    # gamma = 1.4, R = 287.05287 J/(kg K)
    return np.sqrt(1.4 * 287.05287 * T)


class SatelliteEphemeris:
    """Hermite-spline satellite ECEF ephemeris from Ashton (2015) Table 4 & Table 2."""

    def __init__(self) -> None:
        t4 = SAT_TABLE4[:, 0]
        p4 = SAT_TABLE4[:, 1:4]
        v4 = SAT_TABLE4[:, 4:7]
        self._hermite = CubicHermiteSpline(t4, p4, v4, axis=0)
        self._vel_spline = self._hermite.derivative(1)

        # Early KLIA calibration spline (16:00-16:30) from Table 2
        t2 = SAT_TABLE2_POS[:, 0]
        p2 = SAT_TABLE2_POS[:, 1:4]
        self._early_pos = CubicSpline(t2, p2, axis=0)

        # Nominal satellite ECEF (0 deg N, 64.5 deg E, R = 42164 km)
        lon_nom = np.deg2rad(NOMINAL_SAT_LON_DEG)
        self.nominal_ecef_km = np.array([
            NOMINAL_SAT_R_KM * np.cos(lon_nom),
            NOMINAL_SAT_R_KM * np.sin(lon_nom),
            0.0,
        ], dtype=np.float64)

        # Precompute Table 9 sat+AFC interpolator
        self._afc_t = SAT_AFC_TABLE[:, 0]
        self._afc_v = SAT_AFC_TABLE[:, 1]

    def pos_vel_km(self, t_sec: np.ndarray | float) -> Tuple[np.ndarray, np.ndarray]:
        """Return (pos_km, vel_kms) of shape (..., 3) at t_sec (s since 2014-03-07 00:00Z)."""
        t = np.asarray(t_sec, dtype=np.float64)
        scalar = t.ndim == 0
        t1d = np.atleast_1d(t)
        pos = self._hermite(t1d)
        vel = self._vel_spline(t1d)
        early_mask = t1d < SAT_TABLE4[0, 0]
        if np.any(early_mask):
            pos[early_mask] = self._early_pos(t1d[early_mask])
            vel[early_mask] = self._early_pos.derivative(1)(t1d[early_mask])
        if scalar:
            return pos[0], vel[0]
        return pos.reshape(t.shape + (3,)), vel.reshape(t.shape + (3,))

    def sat_afc_hz(self, t_sec: np.ndarray | float) -> np.ndarray:
        """Interpolate delta_f_sat + delta_f_AFC (Hz) from Ashton (2015) Table 9."""
        return np.interp(t_sec, self._afc_t, self._afc_v)

    def downlink_doppler_hz(self, t_sec: np.ndarray | float) -> np.ndarray:
        """Compute satellite-to-Perth-GES downlink Doppler (Hz)."""
        pos_s, vel_s = self.pos_vel_km(t_sec)
        diff = GES_PERTH_ECEF_KM - pos_s  # vector from sat to GES
        dist = np.linalg.norm(diff, axis=-1)
        # Positive when sat moves toward GES (diff dot vel_s > 0)
        radial_v = np.sum(vel_s * diff, axis=-1) / dist
        return (F_DOWN_HZ / C_LIGHT_KM_S) * radial_v


class IGRFDeclination:
    """Fast vectorized bilinear interpolator for IGRF-2014 declination (deg)."""

    def __init__(self, raw_dir: Path | None = None) -> None:
        lat, lon, decl = load_igrf_grid(raw_dir)
        self.lat0 = float(lat[0])
        self.dlat = float(lat[1] - lat[0])
        self.nlat = len(lat)
        self.lon0 = float(lon[0])
        self.dlon = float(lon[1] - lon[0])
        self.nlon = len(lon)
        self.decl = decl

    def __call__(self, lat_deg: np.ndarray | float, lon_deg: np.ndarray | float) -> np.ndarray:
        fi = np.clip((np.asarray(lat_deg, dtype=np.float64) - self.lat0) / self.dlat, 0.0, self.nlat - 1.000001)
        fj = np.clip((np.asarray(lon_deg, dtype=np.float64) - self.lon0) / self.dlon, 0.0, self.nlon - 1.000001)
        i0 = fi.astype(np.int64)
        j0 = fj.astype(np.int64)
        wi = fi - i0
        wj = fj - j0
        d00 = self.decl[i0, j0]
        d01 = self.decl[i0, j0 + 1]
        d10 = self.decl[i0 + 1, j0]
        d11 = self.decl[i0 + 1, j0 + 1]
        return (1.0 - wi) * ((1.0 - wj) * d00 + wj * d01) + wi * ((1.0 - wj) * d10 + wj * d11)


class NCEPWindField:
    """Fast vectorized trilinear interpolator for NCEP 250 hPa (u, v) winds (m/s)."""

    def __init__(self, raw_dir: Path | None = None) -> None:
        w = load_ncep_winds(raw_dir)
        self.t0 = float(w["t_sec"][0])
        self.dt = float(w["t_sec"][1] - w["t_sec"][0])
        self.nt = len(w["t_sec"])
        self.lat0 = float(w["lat"][0])
        self.dlat = float(w["lat"][1] - w["lat"][0])
        self.nlat = len(w["lat"])
        self.lon0 = float(w["lon"][0])
        self.dlon = float(w["lon"][1] - w["lon"][0])
        self.nlon = len(w["lon"])
        self.u = w["u"]
        self.v = w["v"]

    def uv_ms(
        self,
        t_sec: float,
        lat_deg: np.ndarray | float,
        lon_deg: np.ndarray | float,
        scale: float = 1.0,
        u_bias_ms: float = 0.0,
        v_bias_ms: float = 0.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (u_east_ms, v_north_ms) at scalar time t_sec and array (lat, lon)."""
        if scale == 0.0 and u_bias_ms == 0.0 and v_bias_ms == 0.0:
            z = np.zeros_like(np.asarray(lat_deg, dtype=np.float64))
            return z, z
        ft = float(np.clip((t_sec - self.t0) / self.dt, 0.0, self.nt - 1.000001))
        it = int(ft)
        wt = ft - it

        fi = np.clip((np.asarray(lat_deg, dtype=np.float64) - self.lat0) / self.dlat, 0.0, self.nlat - 1.000001)
        fj = np.clip((np.asarray(lon_deg, dtype=np.float64) - self.lon0) / self.dlon, 0.0, self.nlon - 1.000001)
        i0 = fi.astype(np.int64)
        j0 = fj.astype(np.int64)
        wi = fi - i0
        wj = fj - j0

        u_t0 = (
            (1.0 - wi) * ((1.0 - wj) * self.u[it, i0, j0] + wj * self.u[it, i0, j0 + 1])
            + wi * ((1.0 - wj) * self.u[it, i0 + 1, j0] + wj * self.u[it, i0 + 1, j0 + 1])
        )
        u_t1 = (
            (1.0 - wi) * ((1.0 - wj) * self.u[it + 1, i0, j0] + wj * self.u[it + 1, i0, j0 + 1])
            + wi * ((1.0 - wj) * self.u[it + 1, i0 + 1, j0] + wj * self.u[it + 1, i0 + 1, j0 + 1])
        )
        v_t0 = (
            (1.0 - wi) * ((1.0 - wj) * self.v[it, i0, j0] + wj * self.v[it, i0, j0 + 1])
            + wi * ((1.0 - wj) * self.v[it, i0 + 1, j0] + wj * self.v[it, i0 + 1, j0 + 1])
        )
        v_t1 = (
            (1.0 - wi) * ((1.0 - wj) * self.v[it + 1, i0, j0] + wj * self.v[it + 1, i0, j0 + 1])
            + wi * ((1.0 - wj) * self.v[it + 1, i0 + 1, j0] + wj * self.v[it + 1, i0 + 1, j0 + 1])
        )
        u_val = scale * ((1.0 - wt) * u_t0 + wt * u_t1) + u_bias_ms
        v_val = scale * ((1.0 - wt) * v_t0 + wt * v_t1) + v_bias_ms
        return u_val, v_val


@dataclass
class PhysicsContext:
    """Shared preloaded physical models (ephemeris, IGRF, NCEP)."""
    ephem: SatelliteEphemeris
    igrf: IGRFDeclination
    wind: NCEPWindField

    @classmethod
    def load(cls, raw_dir: Path | None = None) -> "PhysicsContext":
        return cls(
            ephem=SatelliteEphemeris(),
            igrf=IGRFDeclination(raw_dir),
            wind=NCEPWindField(raw_dir),
        )


def predict_bto_us(
    ephem: SatelliteEphemeris,
    t_sec: np.ndarray | float,
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    alt_m: np.ndarray | float = 10000.0,
    bto_bias_us: float = NOMINAL_BTO_BIAS_US,
) -> np.ndarray:
    """Predict BTO (us) for aircraft at (lat_deg, lon_deg, alt_m) at time t_sec.

    Supports broadcasting: e.g., t_sec shape (K,) and lat_deg shape (N, K) or (K,).
    """
    pos_s, _ = ephem.pos_vel_km(t_sec)  # (..., 3)
    px, py, pz = geodetic_to_ecef_km(lat_deg, lon_deg, alt_m)
    dx = px - pos_s[..., 0]
    dy = py - pos_s[..., 1]
    dz = pz - pos_s[..., 2]
    r_sat_aes = np.sqrt(dx * dx + dy * dy + dz * dz)

    gx = GES_PERTH_ECEF_KM[0] - pos_s[..., 0]
    gy = GES_PERTH_ECEF_KM[1] - pos_s[..., 1]
    gz = GES_PERTH_ECEF_KM[2] - pos_s[..., 2]
    r_sat_ges = np.sqrt(gx * gx + gy * gy + gz * gz)

    # Round-trip time in microseconds
    return (2.0 * (r_sat_aes + r_sat_ges) / C_LIGHT_KM_S) * 1e6 + bto_bias_us


def predict_bfo_components_hz(
    ephem: SatelliteEphemeris,
    t_sec: np.ndarray | float,
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    alt_m: np.ndarray | float,
    v_east_ms: np.ndarray,
    v_north_ms: np.ndarray,
    v_up_ms: np.ndarray | float = 0.0,
    bfo_bias_hz: float = NOMINAL_BFO_BIAS_HZ,
    ocxo_drift_hz_hr: float = 0.0,
    t_ref_sec: float = 18 * 3600.0 + 25 * 60.0 + 27.0,
) -> dict[str, np.ndarray]:
    """Compute exact BFO components (Hz) per Ashton (2015) Eq. 2 & Holland (2017) Eqs. 2-4."""
    pos_s, vel_s = ephem.pos_vel_km(t_sec)
    px, py, pz = geodetic_to_ecef_km(lat_deg, lon_deg, alt_m)
    vx, vy, vz = enu_vel_to_ecef_kms(lat_deg, lon_deg, v_east_ms, v_north_ms, v_up_ms)

    # Vector from aircraft to satellite: (p_s - p_x)
    rx = pos_s[..., 0] - px
    ry = pos_s[..., 1] - py
    rz = pos_s[..., 2] - pz
    r_norm = np.sqrt(rx * rx + ry * ry + rz * rz)
    ux, uy, uz = rx / r_norm, ry / r_norm, rz / r_norm

    # Uplink Doppler: positive when aircraft & satellite approach each other:
    # (v_x - v_s) dot u_{x->s} = (v_s - v_x) dot u_{s->x}
    df_up_ac = (F_UP_HZ / C_LIGHT_KM_S) * (vx * ux + vy * uy + vz * uz)
    df_up_sat = -(F_UP_HZ / C_LIGHT_KM_S) * (
        vel_s[..., 0] * ux + vel_s[..., 1] * uy + vel_s[..., 2] * uz
    )
    df_up = df_up_ac + df_up_sat

    # SDU Doppler pre-compensation: assumes sea level, v_up=0, nominal sat at (0N, 64.5E)
    px0, py0, pz0 = geodetic_to_ecef_km(lat_deg, lon_deg, 0.0)
    vx0, vy0, vz0 = enu_vel_to_ecef_kms(lat_deg, lon_deg, v_east_ms, v_north_ms, 0.0)
    p_nom = ephem.nominal_ecef_km
    rnx = p_nom[0] - px0
    rny = p_nom[1] - py0
    rnz = p_nom[2] - pz0
    rn_norm = np.sqrt(rnx * rnx + rny * rny + rnz * rnz)
    # Pre-compensation subtracts predicted aircraft uplink Doppler
    df_comp = -(F_UP_HZ / C_LIGHT_KM_S) * (vx0 * rnx + vy0 * rny + vz0 * rnz) / rn_norm

    df_down = ephem.downlink_doppler_hz(t_sec)
    df_sat_afc = ephem.sat_afc_hz(t_sec)
    df_bias = bfo_bias_hz + ocxo_drift_hz_hr * ((np.asarray(t_sec, dtype=np.float64) - t_ref_sec) / 3600.0)

    total = df_up + df_down + df_comp + df_sat_afc + df_bias
    return {
        "df_up_ac": df_up_ac,
        "df_up_sat": df_up_sat,
        "df_up": df_up,
        "df_down": df_down,
        "df_comp": df_comp,
        "df_sat_afc": df_sat_afc,
        "df_bias": df_bias,
        "bfo_hz": total,
    }


def predict_bfo_hz(
    ephem: SatelliteEphemeris,
    t_sec: np.ndarray | float,
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    alt_m: np.ndarray | float,
    v_east_ms: np.ndarray,
    v_north_ms: np.ndarray,
    v_up_ms: np.ndarray | float = 0.0,
    bfo_bias_hz: float = NOMINAL_BFO_BIAS_HZ,
    ocxo_drift_hz_hr: float = 0.0,
) -> np.ndarray:
    """Return total predicted BFO (Hz)."""
    return predict_bfo_components_hz(
        ephem=ephem,
        t_sec=t_sec,
        lat_deg=lat_deg,
        lon_deg=lon_deg,
        alt_m=alt_m,
        v_east_ms=v_east_ms,
        v_north_ms=v_north_ms,
        v_up_ms=v_up_ms,
        bfo_bias_hz=bfo_bias_hz,
        ocxo_drift_hz_hr=ocxo_drift_hz_hr,
    )["bfo_hz"]
