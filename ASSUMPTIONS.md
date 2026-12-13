# ASSUMPTIONS.md — Explicit Audit of Every Implicit Assumption (Proofs & Counterexamples)

Every assumption below was audited numerically using strictly synthetic/blinded flights with our winning continuous Solver B (`tempered_smc`, `n_particles=600, n_mh_steps=4`; `python -m mh370_swarm.assumptions_check`, output in `results/assumptions_audit.json`).

---

## Assumption 1: Constant Cruise Mach Number (No Mid-Flight Speed Change)
- **Implicit assumption:** MH370 maintained a single constant Mach number $M \in [0.72, 0.86]$ from `18:22:12 UTC` to `00:19:29 UTC`.
- **Verdict:** **COUNTEREXAMPLE (SILENT BIAS — NOT CAUGHT BY $\chi^2$).**
- **Concrete numerical counterexample:** Plant a `const_true_heading` flight (`M = 0.81`, `FL350`, `hdg = 184°`, `t_turn = 18:36`) that undergoes an unmodeled speed step of $\Delta M = -0.04$ (`~23 kt`) at `21:41:27 UTC`.
  - True 7th-arc latitude: **`-35.934°`**
  - Constant-Mach Solver B (`tempered_smc`) inference: **`-34.994°`** (90% CI `[-35.845°, -34.562°]`)
  - Latitude bias: **`+0.939°`**, **90% CI MISSES truth**
  - Goodness-of-fit: **`χ²_min = 4.916` (`χ²_red = 0.492`)** — statistically indistinguishable from a well-specified constant-Mach flight!
- **Implication:** Any constant-Mach posterior band understates true crash-latitude uncertainty by $\sim 1.0^\circ\text{–}1.5^\circ$ if MH370 experienced a step climb/descent or speed change (e.g., Econ vs LRC vs MRC switch or single-engine flameout before 00:19).

---

## Assumption 2: No Unobserved Late Turn (After 19:41 UTC)
- **Implicit assumption:** After the 18:40 (or 19:41 in `single_turn`) turn, the aircraft did not execute another major lateral turn before `00:19:29 UTC`.
- **Verdict:** **SPLIT — COUNTEREXAMPLE BEFORE 00:11 IS DETECTABLE BY $\chi^2$; LATE TURN AFTER 00:11 IS UNCONSTRAINED.**
- **Concrete numerical counterexample (turn at 22:41:22 UTC):** Plant a `+25°` heading change at `22:41:22 UTC` on the same baseline flight.
  - True 7th-arc latitude: **`-35.442°`**
  - Constant-heading Solver B inference: **`-33.479°`** (90% CI `[-33.542°, -33.018°]`, error **`+1.963°`**, 90% CI misses truth)
  - Goodness-of-fit: **`χ²_min = 1395.156` (`χ²_red = 139.516`)** — overwhelmingly rejected by the 6th-arc (`00:11`) and 7th-arc (`00:19`) BTO+BFO measurements!
- **Residual loophole:** A turn occurring *after* `00:11:00 UTC` (in the final 8.5 minutes before `00:19:29 UTC`) only changes the final BTO arc (`18400 μs`) by at most ~120 km (~0.8°–1.0° along the 7th arc) and is unconstrained by BFO because `00:19:29` BFO is corrupted by vertical descent.

---

## Assumption 3: NCEP 250 hPa Wind-Field Accuracy & Single-Level Approximation
- **Implicit assumption:** NCEP Reanalysis 250 hPa (`~FL340`) 4xDaily winds accurately represent the true wind experienced along the flight path at FL290–FL410.
- **Verdict:** **NUMERICALLY PROVED ROBUST TO UNIFORM WIND BIAS (ABSORBED INTO EFFECTIVE MACH/HEADING).**
- **Numerical verification:** Plant a `const_true_heading` flight experiencing an unmodeled `+10 kt` zonal AND `+10 kt` meridional wind bias (`+5.144 m/s` in both $u$ and $v$), and invert assuming nominal NCEP winds:
  - True 7th-arc latitude: **`-36.019°`**
  - Inferred 7th-arc latitude: **`-36.143°`** (90% CI `[-37.221°, -35.140°]`, error **`-0.124°`**, 90% CI covers truth, `χ²_min = 0.048`)
- **Why this works (and where it can still fail):** A spatially uniform wind bias simply shifts the aircraft's ground velocity vector by a constant $(\Delta u, \Delta v)$, which the 7-arc BTO+BFO inversion absorbs cleanly into a small shift in inferred `(Mach, heading)` while recovering the same ground trajectory! However, strong *spatially varying* jet-stream shear errors (e.g., wrong jet-core latitude near `30°S–38°S` or altitude-dependent wind shear between FL300 and FL400) can still shift the endpoint by `~0.2°–0.5°`, which we quantify directly in the post-unblinding wind sensitivity sweep (`0.0x`, `1.0x`, `1.2x`, `±10 kt`).

---

## Assumption 4: Independent Zero-Mean Gaussian BTO/BFO Noise (No Correlated Bias or OCXO Drift)
- **Implicit assumption:** Measurement errors are i.i.d. Gaussian with $\sigma_{\text{BTO}} = 29/43\ \mu\text{s}$ and $\sigma_{\text{BFO}} = 4.3\text{ Hz}$, with fixed nominal biases (`-495679 μs`, `+150.0 Hz`) and zero OCXO drift.
- **Verdict:** **COUNTEREXAMPLE (CORRELATED BIAS/DRIFT BREAKS 90% CI COVERAGE).**
- **Concrete numerical counterexample:** Inject a correlated BTO bias of `+45 μs` (`~1.5 σ`) and a linear OCXO thermal drift of `+2.0 Hz/hr` (`+12 Hz` over 6 hours) into a noiseless synthetic flight:
  - True 7th-arc latitude: **`-36.911°`**
  - Nominal-bias Solver B inference: **`-38.069°`** (90% CI `[-38.927°, -36.958°]`, error **`-1.159°`**, **90% CI MISSES truth**, `χ²_min = 17.636`)
- **Implication:** Fixed-bias posteriors are overconfident whenever BTO calibration bias or SDU OCXO drift is uncertain. We therefore run explicit 1D sensitivity sweeps AND a continuous Solver B joint nuisance-marginalized posterior (`python -m mh370_swarm.sensitivity_smc`, `results/sensitivity_smc.json`) over `Δbto ~ N(0, 30²) μs`, `Δf_bias ~ N(0, 4²) Hz`, `d_ocxo ~ N(0, 1²) Hz/hr`, and `(u_bias, v_bias) ~ N(0, 5²) m/s`.

---

## Assumption 5: Level Cruise Flight (`v_z = 0`) at 18:39–00:11 UTC; Exclusion of 00:19:29 BFO
- **Implicit assumption:** Vertical speed is negligible during `18:39:58–00:11:00 UTC`, whereas `00:19:29 UTC` BFO (`182 Hz`) is contaminated by rapid descent and/or SDU power-up OCXO transient and must be excluded from horizontal cruise likelihood.
- **Verdict:** **PROVED MATHEMATICALLY AND NUMERICALLY.**
- **Proof:** From Holland (2017) Eq. 6, $\Delta F_{\text{up},z} = \frac{v_z F_{\text{up}}}{c}\sin\theta$. Evaluated in our exact WGS-84 ECEF physics model at `00:19:29 UTC` (`-35°S, 92°E`, elevation $\theta \approx 38.8^\circ$):
  - Sensitivity = **`-1.772 Hz per 100 fpm`** of descent.
  - A `-4,000 fpm` terminal descent produces **`-70.9 Hz`** (`16.5 σ_BFO`), fully accounting for the `~74 Hz` drop from expected `~256 Hz` to measured `182 Hz` at `00:19:29`.
  - Conversely, even a modest `300 fpm` climb/descent during cruise shifts BFO by `5.3 Hz` (`1.2 σ_BFO`), so any unmodeled step-climb coinciding with an hourly handshake adds correlated BFO scatter.

---

## Assumption 6: Inclined Satellite Ephemeris & WGS-84 Ellipsoid (vs Static Equatorial Satellite)
- **Implicit assumption:** Hermite-spline interpolation of Inmarsat-3F1's inclined orbit (Table 4) on a WGS-84 ellipsoid is necessary and sufficient.
- **Verdict:** **PROVED NUMERICALLY.**
- **Proof:** At `00:19:29 UTC`, Inmarsat-3F1 is **`394.0 km`** away from its nominal `(0°N, 64.5°E)` equatorial slot (`z = 390.5 km` North of the equator). Replacing the inclined ephemeris with a static nominal satellite introduces a **`-614.5 μs`** (`> 14 σ_BTO`) BTO bias at `(-35°S, 92°E)` and completely eliminates the satellite-velocity north-south Doppler signature that distinguishes northern vs southern routes.

---

## Assumption 7: Fixed 18:22:12 UTC Primary Radar Anchor at MEKAR `(6.50°N, 96.50°E)`
- **Implicit assumption:** Starting every trajectory from exact `(6.50°N, 96.50°E)` at `18:22:12 UTC` does not materially bias the 7th-arc endpoint.
- **Verdict:** **NUMERICALLY BOUNDED (WEAK SENSITIVITY).**
- **Numerical check:** Shifting the true 18:22:12 UTC starting position by `(+0.25°N, -0.25°E)` (`~39 km` NW) while inverting from nominal `(6.50°N, 96.50°E)`:
  - True 7th-arc latitude: **`-36.673°`**
  - Inferred 7th-arc latitude: **`-36.785°`** (90% CI `[-37.787°, -36.140°]`, error **`-0.112°`**, 90% CI covers truth, `χ²_min = 4.170`).
- **Implication:** Small radar-fix uncertainties (`< 40 km`) are absorbed into `t_turn` and shift the 7th-arc crash latitude by `< 0.15°`.
