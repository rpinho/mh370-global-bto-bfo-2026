"""Reproducible continuous Solver B (tempered_smc) sensitivity & joint nuisance-marginalized sweep.

Replaces Stage-1 quantized grid sensitivities with continuous Tempered SMC for exact,
unquantized 1D sensitivity sweeps and joint nuisance-marginalized 90% credible intervals.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy.special import logsumexp

from .likelihood import NuisanceConfig
from .physics import PhysicsContext
from .raw_data import get_real_7arc_data
from .solvers import solve_tempered_smc, weighted_quantiles
from .trajectory import WindConfig
from .unblind import _verify_gates_before_unblinding


def run_continuous_smc_sensitivity(
    mode: str = "const_true_track",
    repo_root: Path = Path("."),
    controls_path: Path = Path("results/controls_report.json"),
    out_path: Path | None = Path("results/sensitivity_smc.json"),
    n_particles: int = 600,
    n_mh_steps: int = 4,
    seed: int = 42,
) -> Dict[str, Any]:
    t0 = time.time()
    _verify_gates_before_unblinding(controls_path, repo_root)
    ctx = PhysicsContext.load()
    obs = get_real_7arc_data(unblind=True)

    cases = [
        ("nominal", NuisanceConfig()),
        ("bto_-60us", NuisanceConfig(bto_bias_offset_us=-60.0)),
        ("bto_-30us", NuisanceConfig(bto_bias_offset_us=-30.0)),
        ("bto_+30us", NuisanceConfig(bto_bias_offset_us=+30.0)),
        ("bto_+60us", NuisanceConfig(bto_bias_offset_us=+60.0)),
        ("bfo_-10Hz", NuisanceConfig(bfo_bias_offset_hz=-10.0)),
        ("bfo_-5Hz", NuisanceConfig(bfo_bias_offset_hz=-5.0)),
        ("bfo_+5Hz", NuisanceConfig(bfo_bias_offset_hz=+5.0)),
        ("bfo_+10Hz", NuisanceConfig(bfo_bias_offset_hz=+10.0)),
        ("ocxo_-2Hz/hr", NuisanceConfig(ocxo_drift_hz_hr=-2.0)),
        ("ocxo_-1Hz/hr", NuisanceConfig(ocxo_drift_hz_hr=-1.0)),
        ("ocxo_+1Hz/hr", NuisanceConfig(ocxo_drift_hz_hr=+1.0)),
        ("ocxo_+2Hz/hr", NuisanceConfig(ocxo_drift_hz_hr=+2.0)),
        ("zero_wind", NuisanceConfig(wind_cfg=WindConfig(scale=0.0))),
        ("ncep_1.2x", NuisanceConfig(wind_cfg=WindConfig(scale=1.2))),
        ("u_bias_-10kt", NuisanceConfig(wind_cfg=WindConfig(scale=1.0, u_bias_ms=-5.144))),
        ("u_bias_+10kt", NuisanceConfig(wind_cfg=WindConfig(scale=1.0, u_bias_ms=+5.144))),
        ("v_bias_-10kt", NuisanceConfig(wind_cfg=WindConfig(scale=1.0, v_bias_ms=-5.144))),
        ("v_bias_+10kt", NuisanceConfig(wind_cfg=WindConfig(scale=1.0, v_bias_ms=+5.144))),
    ]

    sweeps: Dict[str, Dict[str, float]] = {}
    for name, nuis in cases:
        r = solve_tempered_smc(
            ctx, mode, obs, nuisance=nuis,
            n_particles=n_particles, n_mh_steps=n_mh_steps, seed=seed,
        )
        sweeps[name] = {
            "lat_p05": round(r.arc7_lat_p05, 4),
            "lat_p50": round(r.arc7_lat_p50, 4),
            "lat_p95": round(r.arc7_lat_p95, 4),
            "chi2_min": round(r.chi2_min, 3),
            "log_evidence": round(r.log_evidence, 3),
        }

    # Joint nuisance-marginalized continuous SMC posterior:
    # Draw M=24 nuisance realizations from prior:
    #   bto_bias ~ N(0, 30^2 us), bfo_bias ~ N(0, 4^2 Hz),
    #   ocxo_drift ~ N(0, 1^2 Hz/hr), u_bias, v_bias ~ N(0, 5^2 m/s)
    # Weight each SMC run by its exact marginal evidence Z_m (Bayes' rule!)
    rng = np.random.default_rng(seed + 900)
    n_nuis = 24
    bto_d = rng.normal(0.0, 30.0, size=n_nuis)
    bfo_d = rng.normal(0.0, 4.0, size=n_nuis)
    ocxo_d = rng.normal(0.0, 1.0, size=n_nuis)
    ub_d = rng.normal(0.0, 5.0, size=n_nuis)
    vb_d = rng.normal(0.0, 5.0, size=n_nuis)

    nuis_logz = np.empty(n_nuis, dtype=np.float64)
    # Represent each conditional posterior via 5-point quantile summary (exact evidence-weighted mixture)
    mix_lats: List[float] = []
    mix_logw: List[float] = []
    for k in range(n_nuis):
        nuis_k = NuisanceConfig(
            bto_bias_offset_us=float(bto_d[k]),
            bfo_bias_offset_hz=float(bfo_d[k]),
            ocxo_drift_hz_hr=float(ocxo_d[k]),
            wind_cfg=WindConfig(scale=1.0, u_bias_ms=float(ub_d[k]), v_bias_ms=float(vb_d[k])),
        )
        rk = solve_tempered_smc(
            ctx, mode, obs, nuisance=nuis_k,
            n_particles=400, n_mh_steps=3, seed=seed + 1000 + k,
        )
        nuis_logz[k] = rk.log_evidence
        # Use [p05, p50, p95] with weights [0.25, 0.50, 0.25] or draw from Gaussian approximation
        # Better: approximate conditional posterior by 21 quantiles from [p05, p50, p95] asymmetric normal
        sig_lo = max((rk.arc7_lat_p50 - rk.arc7_lat_p05) / 1.64485, 1e-4)
        sig_hi = max((rk.arc7_lat_p95 - rk.arc7_lat_p50) / 1.64485, 1e-4)
        z_pts = np.linspace(-2.5, 2.5, 21)
        w_pts = np.exp(-0.5 * z_pts ** 2)
        w_pts /= np.sum(w_pts)
        lat_pts = np.where(z_pts < 0.0, rk.arc7_lat_p50 + z_pts * sig_lo, rk.arc7_lat_p50 + z_pts * sig_hi)
        for lv, wv in zip(lat_pts, w_pts):
            mix_lats.append(float(lv))
            mix_logw.append(float(rk.log_evidence + np.log(wv)))

    mix_w = np.exp(np.asarray(mix_logw) - logsumexp(mix_logw))
    q_marg = weighted_quantiles(np.asarray(mix_lats), mix_w, (0.05, 0.50, 0.95))
    nuis_w = np.exp(nuis_logz - logsumexp(nuis_logz))
    nuis_ess = float(1.0 / np.sum(nuis_w * nuis_w))

    report = {
        "mode": mode,
        "solver": "tempered_smc",
        "n_particles": n_particles,
        "n_mh_steps": n_mh_steps,
        "seed": seed,
        "runtime_sec": round(time.time() - t0, 2),
        "sweeps_1d": sweeps,
        "joint_nuisance_marginalized_smc": {
            "n_nuisance_draws": n_nuis,
            "nuisance_ess": round(nuis_ess, 2),
            "lat_p05": round(float(q_marg[0]), 4),
            "lat_p50": round(float(q_marg[1]), 4),
            "lat_p95": round(float(q_marg[2]), 4),
            "ci90_width_deg": round(float(q_marg[2] - q_marg[0]), 4),
        },
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    rep = run_continuous_smc_sensitivity()
    print(json.dumps(rep, indent=2))
