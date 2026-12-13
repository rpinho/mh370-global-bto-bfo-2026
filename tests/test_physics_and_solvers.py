"""Unit and regression tests for MH370 forward physics, blinding guard, and 3 solvers."""

from __future__ import annotations

import numpy as np
import pytest

from mh370_swarm.likelihood import NuisanceConfig, predict_observations_batch
from mh370_swarm.physics import (
    PhysicsContext,
    SatelliteEphemeris,
    predict_bfo_components_hz,
    predict_bto_us,
)
from mh370_swarm.raw_data import (
    BFO_CRUISE_SIGMAS_HZ,
    BFO_CRUISE_TIMES_SEC,
    BTO_ARC_SIGMAS_US,
    BTO_ARC_TIMES_SEC,
    KLIA_BTO_TABLE3,
    NOMINAL_BTO_BIAS_US,
    ObservationSet,
    get_real_7arc_data,
    hms_to_sec,
    load_igrf_grid,
    load_ncep_winds,
)
from mh370_swarm.solvers import (
    solve_importance_grid,
    solve_profile_opt,
    solve_tempered_smc,
)
from mh370_swarm.trajectory import AUTOPILOT_MODES, simulate_batch


def test_blinding_guard_raises_by_default():
    with pytest.raises(RuntimeError, match="BLINDED"):
        get_real_7arc_data()
    with pytest.raises(RuntimeError, match="BLINDED"):
        get_real_7arc_data(unblind=False)


def test_raw_dir_expands_tilde(monkeypatch):
    """Regression test: MH370_RAW_DIR with leading '~' must expand to user home."""
    from mh370_swarm.raw_data import get_raw_dir
    monkeypatch.setenv("MH370_RAW_DIR", "~/some_raw_dir")
    p = get_raw_dir()
    assert not str(p).startswith("~")
    assert str(p).endswith("some_raw_dir")


def test_ncep_latitude_axis_normalized_ascending():
    """Regression test: NCEP raw NetCDF stores lat descending [20..-60]; loader must flip."""
    w = load_ncep_winds()
    assert np.all(np.diff(w["lat"]) > 0), "NCEP lat must be strictly ascending"
    assert np.all(np.diff(w["lon"]) > 0), "NCEP lon must be strictly ascending"
    assert np.all(np.diff(w["t_sec"]) > 0), "NCEP time must be strictly ascending"
    # Verify 18:00Z Mar 7 is index 1 (64800 s) and 00:00Z Mar 8 is index 2 (86400 s)
    assert w["t_sec"][1] == pytest.approx(18 * 3600.0)
    assert w["t_sec"][2] == pytest.approx(24 * 3600.0)


def test_igrf_declination_sign_southern_indian_ocean():
    """Southern Indian Ocean near (-35, 92) has ~-22 deg (West) declination."""
    lat, lon, decl = load_igrf_grid()
    assert np.all(np.diff(lat) > 0)
    ctx = PhysicsContext.load()
    d = float(ctx.igrf(-35.0, 92.0))
    assert -25.0 < d < -18.0


def test_gate1_klia_bto_calibration():
    """Gate 1a: KLIA Table 3 BTO bias mean within 5 us of -495679 us."""
    ephem = SatelliteEphemeris()
    t = KLIA_BTO_TABLE3[:, 0]
    bto_obs = KLIA_BTO_TABLE3[:, 1]
    bto_zero = predict_bto_us(
        ephem, t, np.full_like(t, 2.745), np.full_like(t, 101.709), 21.0, bto_bias_us=0.0
    )
    bias_mean = float(np.mean(bto_obs - bto_zero))
    assert abs(bias_mean - NOMINAL_BTO_BIAS_US) < 5.0


def test_gate1_ashton_table7_table8_bfo():
    """Gate 1b: 17:07 UTC BFO sensitivity (Tables 7 & 8) within 2.0 Hz."""
    ephem = SatelliteEphemeris()
    t_1707 = hms_to_sec(17, 7, 19)
    gs_ms = 867.0 / 3.6

    for trk, expected in [(0.0, 132.6), (25.0, 129.7), (50.0, 121.1)]:
        ve = gs_ms * np.sin(np.deg2rad(trk))
        vn = gs_ms * np.cos(np.deg2rad(trk))
        pred = float(predict_bfo_components_hz(ephem, t_1707, 5.27, 102.79, 10668.0, ve, vn)["bfo_hz"])
        assert abs(pred - expected) < 2.0

    for lat, expected in [(0.27, 125.7), (5.27, 129.7), (10.27, 133.4)]:
        ve = gs_ms * np.sin(np.deg2rad(25.0))
        vn = gs_ms * np.cos(np.deg2rad(25.0))
        pred = float(predict_bfo_components_hz(ephem, t_1707, lat, 102.79, 10668.0, ve, vn)["bfo_hz"])
        assert abs(pred - expected) < 2.0


def test_gate1_ashton_table9_bfo():
    """Gate 1c: Ashton (2015) Table 9 example path BFOs within 3.0 Hz."""
    ephem = SatelliteEphemeris()
    rows = [
        (hms_to_sec(18, 25, 27), 6.9, 95.8, 300, 800, 141),
        (hms_to_sec(18, 39, 58), 7.5, 94.4, 200, 800, 91),
        (hms_to_sec(19, 41, 3), 0.0, 93.7, 186, 800, 108),
        (hms_to_sec(20, 41, 5), -7.5, 92.9, 182, 829, 143),
        (hms_to_sec(21, 41, 27), -15.0, 92.7, 180, 829, 170),
        (hms_to_sec(22, 41, 22), -22.5, 92.9, 179, 829, 203),
        (hms_to_sec(23, 14, 0), -26.6, 93.0, 179, 829, 222),
        (hms_to_sec(0, 11, 0, True), -33.7, 93.0, 180, 829, 252),
    ]
    for t, lat, lon, trk, gs_kph, expected in rows:
        gs = gs_kph / 3.6
        ve = gs * np.sin(np.deg2rad(trk))
        vn = gs * np.cos(np.deg2rad(trk))
        pred = float(predict_bfo_components_hz(ephem, t, lat, lon, 10668.0, ve, vn)["bfo_hz"])
        assert abs(pred - expected) < 3.0


def test_rk2_timestep_convergence():
    """Verify dt_max_sec=120 s matches dt_max_sec=30 s within 0.02 deg across all 4 modes."""
    ctx = PhysicsContext.load()
    t1 = hms_to_sec(18, 35, 0)
    t2 = hms_to_sec(19, 41, 0)
    for mode in AUTOPILOT_MODES:
        if mode == "single_turn":
            p = np.array([[0.80, 35000.0, 185.0, t1, 180.0, t2]])
        else:
            p = np.array([[0.80, 35000.0, 185.0, t1]])
        s_coarse = simulate_batch(ctx, mode, p, dt_max_sec=120.0)
        s_fine = simulate_batch(ctx, mode, p, dt_max_sec=30.0)
        assert abs(float(s_coarse.arc7_lat[0] - s_fine.arc7_lat[0])) < 0.02
        assert abs(float(s_coarse.arc7_lon[0] - s_fine.arc7_lon[0])) < 0.02


def test_turn_time_smooth_derivative():
    """Regression test (Bug #1/#2): 1-second shift in t_turn must produce smooth non-zero response."""
    ctx = PhysicsContext.load()
    t1 = hms_to_sec(18, 35, 17)
    p = np.array([
        [0.80, 35000.0, 185.0, t1],
        [0.80, 35000.0, 185.0, t1 + 5.0],
        [0.80, 35000.0, 185.0, t1 + 10.0],
    ])
    sim = simulate_batch(ctx, "const_true_heading", p, dt_max_sec=120.0)
    d1 = float(sim.arc7_lat[1] - sim.arc7_lat[0])
    d2 = float(sim.arc7_lat[2] - sim.arc7_lat[1])
    assert abs(d1) > 1e-4, "t_turn shift inside a 120s step must not vanish"
    assert abs(d1 - d2) / abs(d1) < 0.05, "t_turn response must be locally linear/smooth"


def test_three_solvers_agree_on_synthetic_flight():
    """Verify Solver A, B, and C all recover a noiseless planted synthetic flight within 0.5 deg."""
    ctx = PhysicsContext.load()
    true_params = np.array([[0.81, 35000.0, 184.0, hms_to_sec(18, 36, 0)]])
    sim = simulate_batch(ctx, "const_true_heading", true_params)
    bto_true, bfo_true = predict_observations_batch(ctx, sim, BTO_ARC_TIMES_SEC, BFO_CRUISE_TIMES_SEC)
    obs = ObservationSet(
        bto_times=BTO_ARC_TIMES_SEC,
        bto_obs_us=bto_true[0],
        bto_sigmas_us=BTO_ARC_SIGMAS_US,
        bfo_times=BFO_CRUISE_TIMES_SEC,
        bfo_obs_hz=bfo_true[0],
        bfo_sigmas_hz=BFO_CRUISE_SIGMAS_HZ,
        label="synthetic_unit_test",
    )
    true_lat = float(sim.arc7_lat[0])

    res_a = solve_profile_opt(ctx, "const_true_heading", obs, n_starts=16, n_profile_pts=15, seed=7)
    res_b = solve_tempered_smc(ctx, "const_true_heading", obs, n_particles=400, n_mh_steps=3, seed=7)
    res_c = solve_importance_grid(ctx, "const_true_heading", obs, high_res=False)

    for res in (res_a, res_b, res_c):
        assert abs(res.arc7_lat_p50 - true_lat) < 0.5, f"{res.solver} error too large: {res.arc7_lat_p50} vs {true_lat}"
        assert res.arc7_lat_p05 <= true_lat <= res.arc7_lat_p95, f"{res.solver} CI missed truth"
    assert res_c.ess >= 6.0, f"Bug #3 regression: Solver C ESS collapsed to {res_c.ess}"
    assert abs(res_a.arc7_lat_p50 - res_b.arc7_lat_p50) < 0.5
    assert abs(res_b.arc7_lat_p50 - res_c.arc7_lat_p50) < 0.5


def test_smc_no_matmul_warnings_on_extreme_null():
    """Regression test (Bug #5): Solver B must not emit matmul RuntimeWarnings on extreme nulls."""
    import warnings
    ctx = PhysicsContext.load()
    obs_null = ObservationSet(
        bto_times=BTO_ARC_TIMES_SEC,
        bto_obs_us=np.array([19000.0, 11000.0, 19000.0, 11000.0, 19000.0, 11000.0, 19000.0]),
        bto_sigmas_us=BTO_ARC_SIGMAS_US,
        bfo_times=BFO_CRUISE_TIMES_SEC,
        bfo_obs_hz=np.array([260.0, 80.0, 260.0, 80.0, 260.0, 80.0, 260.0]),
        bfo_sigmas_hz=BFO_CRUISE_SIGMAS_HZ,
        label="extreme_null_regression",
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        res = solve_tempered_smc(ctx, "const_true_heading", obs_null, n_particles=120, n_mh_steps=2, seed=1)
    assert res.chi2_red > 100.0
    assert len(caught) == 0, f"Unexpected RuntimeWarnings: {[str(w.message) for w in caught]}"
