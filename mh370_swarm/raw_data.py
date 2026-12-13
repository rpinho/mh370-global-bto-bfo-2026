"""Raw public data loaders (strictly blinded for 7-arc MH370 endpoints).

Allowed raw inputs ONLY:
- Ashton et al. (2015), Journal of Navigation 68, 1-22 (Tables 2-9)
- Holland (2017/2018), arXiv:1702.02432 (BFO noise statistics)
- IGRF-2014 magnetic declination grid (igrf_decl_2014-03-08.npz)
- NCEP Reanalysis 250 hPa 4xDaily winds (ncep/uwnd.nc, ncep/vwnd.nc)
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from scipy.io import netcdf_file

DEFAULT_RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

# Reference epoch: 2014-03-07 00:00:00 UTC in seconds.
# Times on 2014-03-08 have +86400 s.
def hms_to_sec(h: int, m: int, s: float, next_day: bool = False) -> float:
    return (86400.0 if next_day else 0.0) + h * 3600.0 + m * 60.0 + float(s)


# Constants from Ashton et al. (2015)
C_LIGHT_KM_S = 299792.458
F_UP_HZ = 1646.6525e6
F_DOWN_HZ = 3615.1525e6
NOMINAL_BTO_BIAS_US = -495679.0
R600_LOGON_OFFSET_US = 4600.0
NOMINAL_BFO_BIAS_HZ = 150.0
NOMINAL_SAT_LON_DEG = 64.5
NOMINAL_SAT_R_KM = 42164.0  # Nominal geostationary radius

# Noise parameters (KLIA Table 3 & Holland 2017 Sec. III.A)
SIGMA_BTO_R1200_US = 29.0
SIGMA_BTO_R600_US = 43.0
SIGMA_BFO_HZ = 4.3

# Perth GES ECEF from Ashton (2015) Table 2 (km)
GES_PERTH_ECEF_KM = np.array([-2368.8, 4881.1, -3342.0], dtype=np.float64)
# KLIA AES ECEF from Ashton (2015) Table 2 (km)
AES_KLIA_ECEF_KM = np.array([-1293.0, 6238.3, 303.5], dtype=np.float64)

# Last Malaysian military radar fix near MEKAR (Ashton 2015 Sec. 6.1, Holland 2017 Table I)
RADAR_T_SEC = hms_to_sec(18, 22, 12)
RADAR_LAT_DEG = 6.50
RADAR_LON_DEG = 96.50
RADAR_INIT_TRACK_DEG = 300.0

# Satellite ECEF position (km) and velocity (km/s) from Ashton (2015) Table 4
# Columns: t_sec, x, y, z, vx, vy, vz
SAT_TABLE4 = np.array([
    [hms_to_sec(16, 30, 0), 18122.9, 38080.0,  828.5, 0.00216, -0.00107,  0.06390],
    [hms_to_sec(16, 45, 0), 18124.8, 38079.0,  884.2, 0.00212, -0.00114,  0.05980],
    [hms_to_sec(16, 55, 0), 18126.1, 38078.3,  919.2, 0.00209, -0.00118,  0.05693],
    [hms_to_sec(17,  5, 0), 18127.3, 38077.6,  952.5, 0.00206, -0.00120,  0.05395],
    [hms_to_sec(18, 25, 0), 18136.7, 38071.8, 1148.5, 0.00188, -0.00117,  0.02690],
    [hms_to_sec(19, 40, 0), 18145.1, 38067.0, 1206.3, 0.00189, -0.00092, -0.00148],
    [hms_to_sec(20, 40, 0), 18152.1, 38064.0, 1159.7, 0.00200, -0.00077, -0.02422],
    [hms_to_sec(21, 40, 0), 18159.5, 38061.3, 1033.8, 0.00212, -0.00076, -0.04531],
    [hms_to_sec(22, 40, 0), 18167.2, 38058.3,  837.2, 0.00211, -0.00096, -0.06331],
    [hms_to_sec( 0, 10, 0, True), 18177.5, 38051.7, 440.0, 0.00160, -0.00151, -0.08188],
    [hms_to_sec( 0, 20, 0, True), 18178.4, 38050.8, 390.5, 0.00150, -0.00158, -0.08321],
], dtype=np.float64)

# Additional early satellite positions from Table 2 (16:00-16:25) for KLIA calibration
SAT_TABLE2_POS = np.array([
    [hms_to_sec(16,  0, 0), 18118.9, 38081.8, 706.7],
    [hms_to_sec(16,  5, 0), 18119.6, 38081.5, 727.9],
    [hms_to_sec(16, 10, 0), 18120.3, 38081.2, 748.7],
    [hms_to_sec(16, 15, 0), 18120.9, 38080.9, 769.2],
    [hms_to_sec(16, 20, 0), 18121.6, 38080.6, 789.4],
    [hms_to_sec(16, 25, 0), 18122.2, 38080.3, 809.1],
    [hms_to_sec(16, 30, 0), 18122.9, 38080.0, 828.5],
], dtype=np.float64)

# Satellite + GES AFC frequency offset (Hz) from Ashton (2015) Table 7 & Table 9
SAT_AFC_TABLE = np.array([
    [hms_to_sec(16, 30,  0),  29.0],
    [hms_to_sec(16, 42, 31),  27.0],
    [hms_to_sec(16, 55, 53),  26.0],
    [hms_to_sec(17,  7, 19),  24.2],
    [hms_to_sec(18, 25, 27),  11.0],
    [hms_to_sec(18, 39, 58),   8.0],
    [hms_to_sec(19, 41,  3),  -1.0],
    [hms_to_sec(20, 41,  5),  -1.0],
    [hms_to_sec(21, 41, 27), -18.0],
    [hms_to_sec(22, 41, 22), -29.0],
    [hms_to_sec(23, 14,  3), -33.0],
    [hms_to_sec( 0, 11,  0, True), -38.0],
    [hms_to_sec( 0, 19, 29, True), -38.0],
], dtype=np.float64)

# KLIA tarmac BTO calibration observations (Ashton 2015 Table 3)
KLIA_BTO_TABLE3 = np.array([
    [hms_to_sec(16,  0, 13), 14820.0],
    [hms_to_sec(16,  0, 17), 14740.0],
    [hms_to_sec(16,  0, 18), 14780.0],
    [hms_to_sec(16,  0, 18), 14820.0],
    [hms_to_sec(16,  0, 23), 14740.0],
    [hms_to_sec(16,  0, 23), 14820.0],
    [hms_to_sec(16,  0, 32), 14820.0],
    [hms_to_sec(16,  9, 37), 14840.0],
    [hms_to_sec(16,  9, 47), 14840.0],
    [hms_to_sec(16, 11,  4), 14840.0],
    [hms_to_sec(16, 11, 13), 14860.0],
    [hms_to_sec(16, 27, 59), 14920.0],
    [hms_to_sec(16, 28, 16), 14860.0],
    [hms_to_sec(16, 29, 17), 14860.0],
    [hms_to_sec(16, 29, 42), 14920.0],
    [hms_to_sec(16, 29, 50), 14940.0],
    [hms_to_sec(16, 29, 52), 14920.0],
], dtype=np.float64)

# Observation schedule timestamps (public schedule, independent of real values)
BTO_ARC_TIMES_SEC = np.array([
    hms_to_sec(18, 25, 27),        # Arc 1 (R600)
    hms_to_sec(19, 41,  3),        # Arc 2
    hms_to_sec(20, 41,  5),        # Arc 3
    hms_to_sec(21, 41, 27),        # Arc 4
    hms_to_sec(22, 41, 22),        # Arc 5
    hms_to_sec( 0, 11,  0, True),  # Arc 6
    hms_to_sec( 0, 19, 29, True),  # Arc 7 (R600)
], dtype=np.float64)

BTO_ARC_SIGMAS_US = np.array([
    SIGMA_BTO_R600_US,
    SIGMA_BTO_R1200_US,
    SIGMA_BTO_R1200_US,
    SIGMA_BTO_R1200_US,
    SIGMA_BTO_R1200_US,
    SIGMA_BTO_R1200_US,
    SIGMA_BTO_R600_US,
], dtype=np.float64)

BFO_CRUISE_TIMES_SEC = np.array([
    hms_to_sec(18, 39, 58),        # Voice call 1 avg
    hms_to_sec(19, 41,  3),        # Arc 2
    hms_to_sec(20, 41,  5),        # Arc 3
    hms_to_sec(21, 41, 27),        # Arc 4
    hms_to_sec(22, 41, 22),        # Arc 5
    hms_to_sec(23, 14,  3),        # Voice call 2 avg
    hms_to_sec( 0, 11,  0, True),  # Arc 6
], dtype=np.float64)

BFO_CRUISE_SIGMAS_HZ = np.full(len(BFO_CRUISE_TIMES_SEC), SIGMA_BFO_HZ, dtype=np.float64)


@dataclass(frozen=True)
class ObservationSet:
    """Container for a 7-arc BTO + cruise BFO observation vector."""
    bto_times: np.ndarray
    bto_obs_us: np.ndarray
    bto_sigmas_us: np.ndarray
    bfo_times: np.ndarray
    bfo_obs_hz: np.ndarray
    bfo_sigmas_hz: np.ndarray
    label: str = "synthetic"


def get_raw_dir() -> Path:
    return Path(os.environ.get("MH370_RAW_DIR", str(DEFAULT_RAW_DIR))).expanduser()


def load_igrf_grid(raw_dir: Path | None = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load IGRF-2014 declination grid (lat ascending, lon ascending, D in degrees)."""
    root = raw_dir or get_raw_dir()
    d = np.load(root / "igrf_decl_2014-03-08.npz")
    lat = np.asarray(d["lat"], dtype=np.float64)
    lon = np.asarray(d["lon"], dtype=np.float64)
    decl = np.asarray(d["D"], dtype=np.float64)
    if lat[0] > lat[-1]:
        lat = lat[::-1].copy()
        decl = decl[::-1, :].copy()
    return lat, lon, decl


def load_ncep_winds(raw_dir: Path | None = None) -> Dict[str, np.ndarray]:
    """Load NCEP 250 hPa 4xDaily u,v winds with strictly ascending time, lat, lon."""
    root = raw_dir or get_raw_dir()
    # Hours since 1800-01-01 00:00:00 UTC; 2014-03-07 00:00:00 UTC is 1877448.0 hours
    t0_hours_20140307 = 1877448.0
    out: Dict[str, np.ndarray] = {}
    for var_name, fname in [("u", "uwnd.nc"), ("v", "vwnd.nc")]:
        with netcdf_file(str(root / "ncep" / fname), "r", mmap=False) as f:
            t_hr = np.asarray(f.variables["time"].data, dtype=np.float64)
            t_sec = (t_hr - t0_hours_20140307) * 3600.0
            lat = np.asarray(f.variables["lat"].data, dtype=np.float64)
            lon = np.asarray(f.variables["lon"].data, dtype=np.float64)
            arr = np.asarray(f.variables[f"{var_name}wnd"].data[:, 0, :, :], dtype=np.float64)
            if lat[0] > lat[-1]:
                lat = lat[::-1].copy()
                arr = arr[:, ::-1, :].copy()
            out["t_sec"] = t_sec
            out["lat"] = lat
            out["lon"] = lon
            out[var_name] = arr
    return out


def get_real_7arc_data(unblind: bool = False) -> ObservationSet:
    """Return real MH370 7-arc BTO + cruise BFO values from Ashton (2015) Table 6.

    Strictly raises RuntimeError unless unblind=True is explicitly passed
    AFTER FREEZE.md is committed and all control gates pass.
    """
    if not unblind:
        raise RuntimeError(
            "BLINDED: Real MH370 7-arc data cannot be accessed until FREEZE.md is "
            "committed and all synthetic/null control gates pass."
        )
    # Ashton (2015) Table 6 (R600 corrected by -4600 us at 18:25:27 and 00:19:29)
    bto_obs = np.array([
        12520.0,  # 18:25:27 (17120 - 4600)
        11500.0,  # 19:41:03
        11740.0,  # 20:41:05
        12780.0,  # 21:41:27
        14540.0,  # 22:41:22
        18040.0,  # 00:11:00
        18400.0,  # 00:19:29 (23000 - 4600)
    ], dtype=np.float64)
    bfo_obs = np.array([
         88.0,    # 18:39:58 (avg of 51 voice call values)
        111.0,    # 19:41:03
        141.0,    # 20:41:05
        168.0,    # 21:41:27
        204.0,    # 22:41:22
        217.0,    # 23:14:03 (avg of 29 voice call values)
        252.0,    # 00:11:00
    ], dtype=np.float64)
    return ObservationSet(
        bto_times=BTO_ARC_TIMES_SEC.copy(),
        bto_obs_us=bto_obs,
        bto_sigmas_us=BTO_ARC_SIGMAS_US.copy(),
        bfo_times=BFO_CRUISE_TIMES_SEC.copy(),
        bfo_obs_hz=bfo_obs,
        bfo_sigmas_hz=BFO_CRUISE_SIGMAS_HZ.copy(),
        label="MH370_real_7arc_Ashton2015_Table6",
    )
