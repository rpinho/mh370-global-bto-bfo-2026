# REFEREE_R1.md — Independent CLEAN_ROOM Audit of `mh370_global_bto_bfo`

- **Audited repo:** `rpinho/mh370-global-bto-bfo-2026` (internal pre-release lane `mh370_global_bto_bfo`)
- **Audited commit:** `64c1b16` (`Record exact fresh-clone reproducibility verification in STATUS.md`)
- **Audit date:** 2026-12-13 UTC
- **Embargo:** **SOCIAL EMBARGO** — MH370 work remains strictly private; no X/social/public release without Ricardo's explicit green light.

**VERDICT: MINOR REVISION**

---

## Executive Summary

This is a clean, disciplined, and physically sound 7-arc MH370 BTO+BFO trajectory inversion. There are **no fatal bugs** in the WGS-84 geometry, Ashton (2015) Table 4 Hermite ephemeris, BTO/BFO Doppler equations, likelihood normalization, blinding protocol, or Tempered SMC marginal-likelihood estimator. Bare `.venv/bin/pytest -v` passes **11/11 in 17.11s** with zero warnings, and all four unblinded Solver B (`tempered_smc`) posteriors, $\chi^2_{\min}$, and $\log Z$ values reproduce `results/unblind_report.json` to 4 decimal places.

However, a strict clean-room reproducibility check uncovered **two minor reproducibility/consistency gaps** (one of which flips a boolean in `ASSUMPTIONS.md` A4 on re-execution at HEAD `64c1b16`) and **one minor numerical nit**, warranting a **`MINOR REVISION`** before archival.

---

## 1. Verification of Core Physics, Blinding, Tests & Headline Numbers

### 1.1 Raw Data & Forward Physics (`raw_data.py`, `physics.py`, `likelihood.py`)
- **Ashton (2015) transcription check:** Every entry in `SAT_TABLE4` (11 epochs, 16:30–00:20 UTC), `SAT_TABLE2_POS`, `SAT_AFC_TABLE` (including the 19:41–20:41 eclipse plateau `-1.0 Hz`), and `get_real_7arc_data()` (Table 6 BTOs/BFOs with `-4600 μs` R600 offset at 18:25:27 and 00:19:29) was verified verbatim against raw `ashton2015.txt`.
- **Doppler & BTO signs:** WGS-84 geodetic-to-ECEF, ENU-to-ECEF velocity rotation, uplink Doppler `(v_x - v_s)·u_{x→s}`, downlink Doppler `v_s·u_{s→GES}`, and SDU sea-level nominal-satellite pre-compensation `δf_comp` are all mathematically exact.
- **Gate 1 calibration:** Reproduced cleanly in pytest: KLIA BTO bias `-495678.6 μs` (`+0.4 μs` vs `-495679 μs`), Tables 7 & 8 within `1.1 Hz`, Table 9 RMS `0.62 Hz` (max `1.32 Hz` at 20:41:05).

### 1.2 Blinding & Git Hygiene
- `FREEZE.md` was committed at `bd048a9` (`10:01:37`) prior to `results/controls_report.json` (`11:52`) and `results/unblind_report.json` (`12:02`).
- `get_real_7arc_data()` raises `RuntimeError("BLINDED...")` unless `unblind=True`, and `unblind.py` programmatically verifies both `all_controls_pass == True` and `FREEZE.md` git commit history before unblinding.
- `pyproject.toml` sets `pythonpath = ["."]` and `testpaths = ["tests"]`. Running `.venv/bin/pytest -v` passes **11/11 in 17.11s** with zero warnings.

### 1.3 Control Swarm & Headline Attribution (`results/controls_report.json`)
- **4,250 controls verified in `controls_report.json`:** 2,000 Solver C injections (4 modes × 500) + 2,000 Solver C scrambled nulls (`0/2,000` FPR, min `χ²_red = 77.34`) + 250 Solver B 6D `single_turn` injections (`RMSE = 0.597°`, `90.0%` 90% CI cov), plus 40-flight cross-solver A/B/C benchmark (`Solver B RMSE = 0.499°`, `85.0%` cov; `Solver A` lost CI coverage at `55.0%`) and 32 A/B null checks (`0.0%` FPR).
- **Attribution precision note:** The headline **`0.5336°` RMSE / `89.4%` 90% CI coverage** across `N = 1,000` well-specified injections is the **combined winning-solver ensemble** (750 4D Solver C + 250 6D Solver B), not Solver B alone. `STATUS.md` states this accurately ("Combined 1,000 well-specified injections (winning solvers)"); ensure any summary preserves this distinction.

### 1.4 Unblinded Real MH370 Exact Reproduction (`results/unblind_report.json`)
Independently re-ran Solver B (`solve_tempered_smc`, `n_particles=1500, n_mh_steps=5`, exact seeds from `unblind.py`) at HEAD `64c1b16` and verified **exact 4-decimal match** and clean tempering convergence (`beta = 1.0` reached in `11–13` stages, well below the `40`-stage cap):

| Autopilot Mode | 7th-Arc Lat `[p05, p50, p95]` | `χ²_min` (`χ²_bto` / `χ²_bfo`) | `log Z` | SMC `n_stages` | Match vs `unblind_report.json` |
|---|---|---|---|---|---|
| `const_true_track` | `[-38.5006°, -37.7681°, -37.3020°]` | `16.377` (`8.21` / `8.17`) | `-66.604` | 11 | **EXACT** |
| `single_turn` | `[-36.2779°, -34.6008°, -33.5459°]` | `29.769` (`22.62` / `7.15`) | `-76.841` | 13 | **EXACT** |
| `const_true_heading` | `[-36.0819°, -35.5698°, -35.2688°]` | `62.326` (`58.20` / `4.12`) | `-91.481` | 11 | **EXACT** |
| `const_mag_heading` | `[-32.6448°, -32.4856°, -32.3245°]` | `146.297` (`142.69` / `3.61`) | `-135.353` | 13 | **EXACT** |

`GRIEF.md` is commendably self-critical, accurately diagnosing the prior-ceiling hugging (`alt = 40,903 ft`, `M = 0.844`), systematic `+77.4 to +100.2 μs` Arc-1 BTO residual, and dominant structural model-class uncertainty (`33.5°S–38.5°S`).

---

## 2. Issues Requiring Minor Revision

### Issue 1 (Reproducibility Drift): `results/assumptions_audit.json` & `ASSUMPTIONS.md` Are Stale Relative to HEAD `64c1b16`
- **Finding:** `results/assumptions_audit.json` was generated at `10:02` *before* commit `161f093` (`10:41`) coarsened Solver C's Stage-2 `r_counts` from `[23, 3, 27, 7]` to `[23, 2, 25, 5]` (and changed the Stage-2 trigger from `chi2_min_1 < 500.0` to `< 80.0`). Re-running `python -m mh370_swarm.assumptions_check` at HEAD `64c1b16` yields diffs on 4 of 7 checks:
  - **A1 (`-0.04` Mach step):** Stored `lat_error_deg = +1.101°`, `chi2_min = 6.077`, `inferred_lat_p50 = -34.833°` vs HEAD **`+1.029°`**, `chi2_min = 6.159`, `inferred_lat_p50 = -34.905°` (still `ci90_covers_truth = False`, `chi2_red = 0.616` — qualitative silent-bias counterexample holds).
  - **A4 (`+45 μs` BTO + `+2.0 Hz/hr` OCXO):** Stored `lat_error_deg = -1.260°`, **`ci90_covers_truth = False`** vs HEAD `-1.216°`, **`ci90_covers_truth = True`** (the coarsened Stage-2 grid slightly broadened/shifted the 90% CI enough to flip the boolean!).
  - **A3 & A7:** Minor shifts (`-0.041° → -0.071°` and `-0.133° → -0.029°`, both still covered).
- **Required fix:** Re-run `assumptions_check.py` (preferably using the winning continuous Solver B `tempered_smc` rather than coarse-grid Solver C, or at current HEAD with exact updated numbers) and sync `results/assumptions_audit.json` and `ASSUMPTIONS.md`.

### Issue 2 (Sensitivity Sweep Consistency): `unblind.py` Still Uses Quantized Stage-1 `base_grid` for 1D Sweeps & `joint_nuisance_marginalized`
- **Finding:** `GRIEF.md` Critique 4 candidly disclosed that `unblind.py`'s 1D sweeps are quantized by reusing unrefined Stage-1 `base_grid`, and reported ad-hoc continuous Solver B numbers (`[-38.47°, -37.82°, -37.35°]`, `Δ ≤ 0.15°`) that are **not generated by any committed script**. Additionally, `joint_nuisance_marginalized` in `unblind_report.json` (`[-38.497°, -37.798°, -37.618°]` for `const_true_track`) suffers from the same Stage-1 quantization, making the nuisance-marginalized 90% CI artificially *narrower* (`0.88°`) than the fixed-nuisance SMC 90% CI (`1.20°`).
- **Required fix:** Put the continuous Solver B sensitivity + joint nuisance-marginalized sweep into `unblind.py` (or a dedicated reproducible script) so `GRIEF.md` Critique 4 and `unblind_report.json` match executable code.

### Issue 3 (Minor Numerical & Ergonomic Nits — Non-Blocking)
1. **RK2 midpoint wind timestamp (`trajectory.py:278`):** The second `_velocity_ms` call evaluates NCEP wind at `tk` instead of `tk + 0.5 * dt`. Because NCEP winds are 6-hourly (`21,600 s`), the impact is negligible (`dt_max_sec=180` vs `30` differs by `< 0.0015°` across all 4 modes), but passing `t_wind = tk + 0.5 * dt` while keeping turn-transition fractions anchored at `tk` makes the RK2 midpoint step formally second-order in time as well as space.
2. **Two-step control gate entrypoint:** Running `python -m mh370_swarm.controls` alone leaves `gate2_injections_pass: false` (`0.755` cov) until `python -m mh370_swarm.verify_6d_smc` is also run. Calling `verify_6d_smc` from `controls.py` (or documenting the two-command sequence in `STATUS.md`) avoids confusion on a full from-scratch control rerun.

---

## 3. Bottom Line

The scientific core—exact Ashton Table 4 Hermite ephemeris, WGS-84 BTO/BFO physics, strict pre-unblinding freeze, 4,250-control validation, and honest disclosure that structural model uncertainty (`33.5°S–38.5°S`) dominates within-mode statistical uncertainty (`±0.6°`)—is solid and verified. Fixing Issues 1 and 2 (syncing `assumptions_audit.json`/`ASSUMPTIONS.md` to HEAD and scripting the continuous Solver B sensitivity sweeps) will bring the repository to full clean-room `ACCEPT`.
