# GRIEF.md — Harsh Referee Critique of Our Own Unblinded MH370 7-Arc Inversion

This document attacks our own unblinded results (`results/unblind_report.json`) as the harshest possible peer referee. Every flaw, boundary effect, and modeling limitation is explicitly disclosed below.

---

## Critique 1: Prior-Ceiling Hugging (`alt = 40,903 ft`, `M = 0.844`) & Silent Speed-Change Bias
- **The attack:** Our winning mode (`const_true_track`, `χ²_min = 16.38`, `log Z = -66.60`) places its best-fit parameters at `M = 0.8438` and `alt = 40,903 ft` — hugging the upper ceiling of our `41,000 ft` altitude prior and sitting at the high end of Boeing 777-200ER cruise Mach.
- **Why this matters:** As we proved in `ASSUMPTIONS.md` (Assumption 1 counterexample), an unmodeled mid-flight Mach step of `-0.04` at `21:41 UTC` silently shifts the inferred 7th-arc latitude by `+0.939°` while yielding a deceptively clean `χ²_red = 0.492`. If MH370 cruised at lower altitude/Mach or experienced a speed change (e.g., ECON/LRC transition or asymmetric engine flameout prior to `00:19`), the true 7th-arc crossing could lie **`1°–3°` north** of our `const_true_track` 90% credible band `[-38.50°, -37.30°]`.

## Critique 2: Systematic `+77 to +100 μs` Arc-1 (`18:25:27 UTC`) BTO Residual Across ALL 4 Modes
- **The attack:** Every single autopilot mode exhibits a `+77.4 to +100.2 μs` positive BTO residual at Arc 1 (`18:25:27 UTC`), while Arcs 2–7 in `const_true_track` are all within `±45 μs`:
  - `const_true_track` BTO residuals: `[+77.4, -24.0, +26.6, +26.2, -45.1, -2.3, +19.5] μs`
- **Diagnosis:** Because Arc 1 is only 3 minutes 15 seconds after our fixed `18:22:12 UTC` MEKAR radar anchor `(6.50°N, 96.50°E)` at `300°` NW track, a `+77 μs` (`~11.5 km` radial) residual indicates either: (a) ~15 km uncertainty in the published `18:22:12` primary radar fix, (b) an earlier speed/heading maneuver between `18:22` and `18:25`, or (c) a ~40–60 μs offset in the nominal `4600 μs` R600 Log-on Request bias relative to R1200. Indeed, shifting `bto_bias` by `-30 μs` reduces `const_true_track` `χ²_min` from `16.49` to `14.85` (with negligible `0.01°` median latitude shift).

## Critique 3: Model-Class Dependence (`37.8°S` vs `34.6°S` vs `32.5°S`)
- **The attack:** The Bayes factor (`Δlog Z = +10.24` to `+68.75`, posterior probability `1.000` for `const_true_track`) ONLY compares the 4 specific parametric models in `FREEZE.md`:
  - `const_true_track`: **`[-38.50°, -37.77°, -37.30°]`** (`88.86°E`), `χ² = 16.38`
  - `single_turn` (two-leg true heading, 18:40 + 19:41): **`[-36.28°, -34.60°, -33.55°]`** (`93.51°E`), `χ² = 29.77`
  - `const_true_heading`: **`[-36.08°, -35.57°, -35.27°]`** (`92.41°E`), `χ² = 62.33`
  - `const_mag_heading`: **`[-32.64°, -32.49°, -32.32°]`** (`96.24°E`), `χ² = 146.30`
- **Why a referee must NOT over-interpret `P(const_true_track) = 1.0`:**
  - `const_true_heading` and `const_mag_heading` fail on BTO (`χ²_BTO = 58.1` and `142.6`, with a `-172 μs` to `-251 μs` dip at `22:41 UTC`) because NCEP 250 hPa westerly winds (and `-22°` West magnetic declination) curve them eastward relative to the 7 arcs.
  - Adding a single ~10° turn near `19:53 UTC` (`single_turn`) immediately cuts `χ²` in half (`62.3 -> 29.7`) and shifts the 7th-arc posterior **3.2° north** to `34.6°S`. A more flexible LNAV great-circle / multi-waypoint or variable-Mach trajectory could achieve `χ² ≈ 15–20` in the `33°S–36°S` corridor as well. Thus, **structural model uncertainty across plausible autopilot/maneuver hypotheses (`33.5°S–38.5°S`, ~5° wide) completely dominates statistical measurement uncertainty (`±0.6°` within a fixed mode)!**

## Critique 4: Unrefined Stage-1 Grid Quantization in `unblind.py` 1D & Joint Nuisance Sweeps
- **The attack:** In `unblind.py`, the 1D `bto_bias_sweep`, `bfo_bias_sweep`, `ocxo_drift_sweep`, and `joint_nuisance_marginalized` reused the unrefined Stage-1 `base_grid` (`chi2_min = 21.33` vs `16.38` in SMC) for speed, causing quantized `lat_p50` steps (e.g., `-38.318°` across `bfo_bias ∈ [-10, +10] Hz`) and making `unblind_report.json`'s `joint_nuisance_marginalized` 90% CI (`[-38.497°, -37.618°]`, width `0.88°`) artificially narrower than the fixed-nuisance SMC 90% CI (`1.20°`).
- **Fix / Reproducible Script (`mh370_swarm/sensitivity_smc.py` → `results/sensitivity_smc.json`):** We committed a dedicated continuous Solver B (`tempered_smc`, `n_particles=600, n_mh_steps=4, seed=42`) sensitivity and evidence-weighted joint nuisance-marginalized script (`python -m mh370_swarm.sensitivity_smc`), confirming smooth, unquantized, weak 1D sensitivity and a properly widened joint nuisance-marginalized CI for `const_true_track`:
  - Nominal: `[-38.4656°, -37.8174°, -37.3480°]` (`χ² = 16.486`)
  - `BTO bias ±30 μs`: `p50 ∈ [-37.8092°, -37.7241°]` (`Δ ≤ 0.09°`; `±60 μs`: `[-37.8975°, -37.7822°]`)
  - `BFO bias ±5 Hz`: `p50 ∈ [-37.9296°, -37.7520°]` (`Δ ≤ 0.11°`; `±10 Hz`: `[-38.1279°, -37.6078°]`)
  - `OCXO drift ±1 Hz/hr`: `p50 ∈ [-37.9591°, -37.6664°]` (`Δ ≤ 0.15°`; `±2 Hz/hr`: `[-38.1598°, -37.5685°]`)
  - `NCEP wind`: `zero_wind` shifts `p50` north by `+0.56°` (`-37.2602°`, `χ² = 22.956`); `ncep_1.2x` shifts `p50` south by `-0.15°` (`-37.9682°`, `χ² = 16.299`); `±10 kt` zonal/meridional bias shifts `p50` within `[-37.8448°, -37.5553°]`.
  - **Continuous SMC joint nuisance-marginalized posterior** (`N=24` evidence-weighted draws over `Δbto ~ N(0,30²) μs`, `Δf_bias ~ N(0,4²) Hz`, `d_ocxo ~ N(0,1²) Hz/hr`, `u_bias, v_bias ~ N(0,5²) m/s`): **`[-38.6111°, -37.8560°, -37.2748°]`** (90% CI width **`1.336°`**, properly wider than fixed-nuisance `1.20°`!).

## Critique 5: Which Solvers Survived vs Lost the Control Swarm (Rule 1 Disclosure)
- **Solver B (`tempered_smc`) — SURVIVED:** Achieved `RMSE = 0.499°`, `85.0%` 90% CI coverage on the 40-flight 4-mode cross-solver benchmark, **`90.0%` 90% CI coverage (`RMSE = 0.597°`) on 250 6D `single_turn` injections**, and `0.0%` scrambled-null FPR. Adopted as primary posterior estimator.
- **Solver C (`importance_grid`) — SURVIVED 4D, LOST 6D:** Achieved `88.0%–90.8%` 90% CI coverage (`RMSE = 0.29°–0.67°`) across 750 4D injections and `0.0%` FPR across 2,000 nulls, but collapsed to `34.4%` coverage on 6D `single_turn` due to the 6D tensor-grid curse of dimensionality.
- **Solver A (`profile_opt`) — LOST CI COVERAGE:** Accurate point estimates (`RMSE = 0.560°`, median agreement `0.086°` with Solver B) and `0.0%` null FPR, but only `55.0%` 90% CI coverage due to local minima in penalty-constrained L-BFGS-B profile scans.

## Critique 6: End-of-Flight Descent & Seabed Impact Offset After `00:19:29 UTC`
- All posteriors localize the `00:19:29 UTC` **7th-arc crossing**, NOT the final seabed impact point. Given the `-74 Hz` BFO drop at `00:19:29` (`~-4,000 fpm` descent rate per `ASSUMPTIONS.md` A5), the aircraft could have travelled an additional `10–40 NM` from the 7th arc before ocean impact.
