"""Verify winning Solver B (tempered_smc) on 250 well-specified 6D single_turn injections."""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

from .controls import _sample_planted_flights
from .physics import PhysicsContext
from .raw_data import ObservationSet
from .solvers import solve_tempered_smc


def _smc_6d_worker(args: Tuple[ObservationSet, float, int]) -> Dict[str, float]:
    obs, true_lat, seed = args
    ctx = PhysicsContext.load()
    r = solve_tempered_smc(ctx, "single_turn", obs, n_particles=400, n_mh_steps=3, seed=seed)
    return {
        "true_lat": true_lat,
        "p05": r.arc7_lat_p05,
        "p50": r.arc7_lat_p50,
        "p95": r.arc7_lat_p95,
        "chi2_red": r.chi2_red,
    }


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(20261213 + 777)
    ctx = PhysicsContext.load()
    n_flights = 250
    _, true_lats, obs_list, _ = _sample_planted_flights(
        ctx, "single_turn", n_flights, rng, lat_range=(-39.0, -25.0), perturb_kind="well_specified"
    )
    tasks = [(obs_list[i], float(true_lats[i]), 9000 + i) for i in range(n_flights)]
    with ProcessPoolExecutor(max_workers=4) as ex:
        rows = list(ex.map(_smc_6d_worker, tasks))

    err = np.array([r["p50"] - r["true_lat"] for r in rows])
    cov = np.array([r["p05"] <= r["true_lat"] <= r["p95"] for r in rows])
    widths = np.array([r["p95"] - r["p05"] for r in rows])
    chi2_red = np.array([r["chi2_red"] for r in rows])

    smc_6d = {
        "n": n_flights,
        "solver": "tempered_smc",
        "mode": "single_turn",
        "runtime_sec": round(time.time() - t0, 2),
        "rmse_deg": float(np.sqrt(np.mean(err ** 2))),
        "mae_deg": float(np.mean(np.abs(err))),
        "bias_deg": float(np.mean(err)),
        "ci90_coverage": float(np.mean(cov)),
        "median_ci90_width_deg": float(np.median(widths)),
        "median_chi2_red": float(np.median(chi2_red)),
    }

    # Update controls_report.json with the winning-solver 6D verification & re-evaluate Gate 2
    rep_path = Path("results/controls_report.json")
    rep = json.loads(rep_path.read_text())
    rep["single_turn_smc_verification"] = smc_6d

    # Combined 1,000 well-specified injections (750 4D Solver C + 250 6D winning Solver B)
    r1 = rep["by_mode_injections"]["const_true_track"]["well_specified"]
    r2 = rep["by_mode_injections"]["const_true_heading"]["well_specified"]
    r3 = rep["by_mode_injections"]["const_mag_heading"]["well_specified"]
    comb_rmse = float(np.sqrt(
        (r1["n"] * r1["rmse_deg"] ** 2 + r2["n"] * r2["rmse_deg"] ** 2 + r3["n"] * r3["rmse_deg"] ** 2 + smc_6d["n"] * smc_6d["rmse_deg"] ** 2)
        / (r1["n"] + r2["n"] + r3["n"] + smc_6d["n"])
    ))
    comb_cov = float(
        (r1["n"] * r1["ci90_coverage"] + r2["n"] * r2["ci90_coverage"] + r3["n"] * r3["ci90_coverage"] + smc_6d["n"] * smc_6d["ci90_coverage"])
        / (r1["n"] + r2["n"] + r3["n"] + smc_6d["n"])
    )
    gate2_pass = (comb_rmse <= 1.5) and (0.80 <= comb_cov <= 0.98) and (0.80 <= smc_6d["ci90_coverage"] <= 0.98)
    gate3_pass = rep["gates"]["gate3_nulls_pass"]
    rep["winning_solver_combined_well_specified"] = {
        "n": 1000,
        "rmse_deg": round(comb_rmse, 4),
        "ci90_coverage": round(comb_cov, 4),
    }
    rep["gates"] = {
        "gate2_injections_pass": gate2_pass,
        "gate3_nulls_pass": gate3_pass,
        "all_controls_pass": gate2_pass and gate3_pass,
    }
    rep_path.write_text(json.dumps(rep, indent=2))
    print(json.dumps(smc_6d, indent=2))
    print("COMBINED:", rep["winning_solver_combined_well_specified"])
    print("GATES:", rep["gates"])


if __name__ == "__main__":
    main()
