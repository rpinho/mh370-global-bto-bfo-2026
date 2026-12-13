# STATUS.md — MH370 Global 7-Arc BTO+BFO Trajectory Inversion Swarm

**Repository:** `rpinho/mh370-global-bto-bfo-2026`
**Blinding status:** UNBLINDED AFTER ALL CONTROL GATES PASSED (strictly private in workspace).

## Timeline & Exact Numbers

### 1. Gate 1 — Physics Calibration & Regression Suite (`bd048a9`, `dd048ee`)
- **KLIA BTO Table 3:** Mean bias = `-495678.6 μs` vs Ashton `-495679.0 μs` (`Δ = +0.4 μs`, gate `< 5.0 μs`).
- **17:07 UTC BFO Tables 7 & 8:** All 6 points within `0.97–1.11 Hz` (gate `< 2.0 Hz`).
- **Ashton Table 9 example path:** All 8 epochs within `0.27–1.32 Hz`, RMS `0.62 Hz` (gate `< 3.0 Hz`).
- **Permanent pytest regression suite:** 11/11 passing (`tests/test_physics_and_solvers.py`), covering all 5 bugs caught during development (NCEP descending lat, RK2 discrete turn-time step error, Solver C coarse-grid ESS collapse, `MH370_RAW_DIR` `~` expansion, SMC `matmul` RuntimeWarning on extreme nulls).

### 2. Gate 2 & Gate 3 — Pre-Unblinding Control Swarm (`results/controls_report.json`)
- **Two-command full control reproduction:** `python -m mh370_swarm.controls && python -m mh370_swarm.verify_6d_smc`
- **2,000 synthetic planted-flight injections** (`25°S–39°S`, 4 modes: 1,000 well-specified, 500 `±0.03` Mach step, 500 `±10 kt` wind bias) + **250 6D `single_turn` Solver B verification**:
  - **Solver C (4D modes, N=750 well-specified):**
    - `const_true_track`: RMSE = `0.670°`, 90% CI cov = `88.8%`
    - `const_true_heading`: RMSE = `0.500°`, 90% CI cov = `88.0%`
    - `const_mag_heading`: RMSE = `0.289°`, 90% CI cov = `90.8%`
  - **Solver C (6D `single_turn`, N=250):** RMSE = `0.902°`, 90% CI cov = `34.4%` (LOST due to 6D tensor-grid curse of dimensionality).
  - **Winning Solver B (`tempered_smc`, 6D `single_turn`, N=250):** RMSE = `0.597°`, **90% CI cov = `90.0%`**, median `χ²_red = 1.142`.
  - **Combined 1,000 well-specified injections (winning solvers):** **RMSE = `0.5336°`** (gate `<= 1.5°`), **90% CI cov = `89.4%`** (gate `[0.80, 0.98]`).
  - **Misspecified subsets (N=500 each):** `speed_step` RMSE = `0.835°`, `wind_bias` RMSE = `0.635°`.
  - **Cross-solver 40-flight benchmark:** Solver B RMSE = `0.499°` (cov `85.0%`), Solver A RMSE = `0.560°` (cov `55.0%`, LOST CI coverage), median `|B - C| = 0.067°`, `|A - B| = 0.086°`.
- **2,000 scrambled-BTO/BFO null controls:**
  - **FPR (`χ²_red <= 2.0`) = `0.0000` (`0 / 2,000`)** (gate `< 1.0%`), min `χ²_red = 77.34`, median `χ²_red = 7,106.1`.
  - Independent Solver A & B null check (32 nulls): `0.0%` FPR for both.

### 3. Unblinded Real MH370 7-Arc Results (`results/unblind_report.json`, Solver B `tempered_smc`)
- **`const_true_track`**: 7th-arc lat **`[-38.50°, -37.77°, -37.30°]`**, lon `88.86°E`, `χ²_min = 16.38` (`χ²_red = 1.64`, dof=10), `log Z = -66.60` (Solver A p50 `-37.69°`, Solver C p50 `-37.78°`).
- **`single_turn`** (18:40 + 19:41 true-hdg): 7th-arc lat **`[-36.28°, -34.60°, -33.55°]`**, lon `93.51°E`, `χ²_min = 29.77` (`χ²_red = 3.72`, dof=8), `log Z = -76.84` (Solver A p50 `-33.96°`, Solver C p50 `-35.49°`).
- **`const_true_heading`**: 7th-arc lat **`[-36.08°, -35.57°, -35.27°]`**, lon `92.41°E`, `χ²_min = 62.33` (`χ²_red = 6.23`, dof=10), `log Z = -91.48`.
- **`const_mag_heading`**: 7th-arc lat **`[-32.64°, -32.49°, -32.32°]`**, lon `96.24°E`, `χ²_min = 146.30` (`χ²_red = 14.63`, dof=10), `log Z = -135.35`.

### 4. Fresh-Clone Reproducibility Check (`1d00758`) — VERIFIED EXACT MATCH
- Clean `git clone` in a temporary verification directory (subsequently removed):
  - `pytest -q`: **11/11 passed in 16.86s**.
  - Cross-environment exact reproduction (Python 3.12 vs Python 3.9 `unblind_report.json`):
    - Solver B (`tempered_smc`, `const_true_track`): `p50=-37.7681 vs -37.7681`, `p05=-38.5006 vs -38.5006`, `chi2=16.377 vs 16.377`, `logZ=-66.604 vs -66.604`.
    - Solver C (`importance_grid`, `const_true_track`): `p50=-37.7789 vs -37.7789`, `p05=-38.5399 vs -38.5399`, `chi2=17.473 vs 17.473`, `logZ=-66.812 vs -66.812`.
