# FREEZE.md — Pre-Registered Blind Protocol for MH370 Global 7-Arc BTO+BFO Trajectory Inversion

**Freeze status:** PRE-UNBLINDING (committed to git before scoring real 7-arc MH370 endpoints).
**Repository:** `rpinho/mh370-global-bto-bfo-2026`
**Allowed raw inputs:** ONLY raw public data bundled in `data/raw/`:
- Ashton et al. (2015), *The Journal of Navigation* 68, 1–22 (Tables 2–9: GES ECEF, satellite ECEF pos/vel, KLIA calibration, BTO/BFO measurements, `δf_sat + δf_AFC`).
- Holland (2017/2018), *arXiv:1702.02432* (BFO equations and 20-flight empirical BFO noise `σ_BFO = 4.3 Hz`).
- IGRF-2014 magnetic declination grid (`igrf_decl_2014-03-08.npz`).
- NCEP Reanalysis 250 hPa 4xDaily winds (`ncep/uwnd.nc`, `ncep/vwnd.nc`, 2014-03-07 12Z to 2014-03-08 12Z).

---

## 1. Forward Physics Model (Fixed Before Unblinding)

1. **Earth & Coordinates:** WGS-84 ellipsoid (`a = 6378.137 km`, `f = 1/298.257223563`). Aircraft geodetic `(lat, lon, alt_m)` converted to ECEF `p_x`, and local ENU ground velocity `(v_E, v_N, v_U)` rotated to ECEF `v_x`.
2. **Satellite Ephemeris:** Cubic Hermite spline (`scipy.interpolate.CubicHermiteSpline`) fitted jointly to both position `(x, y, z)` and velocity `(x', y', z')` from Ashton (2015) Table 4 (11 epochs, 16:30–00:20 UTC).
3. **BTO Forward Equation:**
   $$\mathrm{BTO}_{\text{pred}}(t) = \frac{2}{c}\left(\|\mathbf{p}_x(t)-\mathbf{p}_s(t)\| + \|\mathbf{p}_{\text{GES}}-\mathbf{p}_s(t)\|\right) + \mathrm{bias}_{\text{BTO}}$$
   with $c = 299792.458\text{ km/s}$, nominal $\mathrm{bias}_{\text{BTO}} = -495679\ \mu\text{s}$ (KLIA Table 3 mean), and R600 Log-on Request offset $-4600\ \mu\text{s}$ applied to `18:25:27` and `00:19:29` raw BTOs.
4. **BFO Forward Equation:**
   $$\mathrm{BFO}_{\text{pred}}(t) = \Delta F_{\text{up}}(\mathbf{x},\mathbf{s}) + \Delta F_{\text{down}}(\mathbf{s}) + \delta f_{\text{comp}}(\mathbf{x}) + \delta f_{\text{sat+AFC}}(t) + \delta f_{\text{bias}}(t)$$
   - $F_{\text{up}} = 1646.6525\text{ MHz}$, $F_{\text{down}} = 3615.1525\text{ MHz}$.
   - $\Delta F_{\text{up}} = \frac{F_{\text{up}}}{c}\frac{(\mathbf{v}_s - \mathbf{v}_x)\cdot(\mathbf{p}_x - \mathbf{p}_s)}{\|\mathbf{p}_x - \mathbf{p}_s\|}$, $\Delta F_{\text{down}} = \frac{F_{\text{down}}}{c}\frac{\mathbf{v}_s\cdot(\mathbf{p}_{\text{GES}} - \mathbf{p}_s)}{\|\mathbf{p}_{\text{GES}} - \mathbf{p}_s\|}$.
   - $\delta f_{\text{comp}} = \frac{F_{\text{up}}}{c}\frac{\hat{\mathbf{v}}_x\cdot(\hat{\mathbf{p}}_x - \hat{\mathbf{p}}_s)}{\|\hat{\mathbf{p}}_x - \hat{\mathbf{p}}_s\|}$ with nominal satellite at `(0°N, 64.5°E, R_geo = 42164.0 km)`, aircraft at sea level (`alt = 0`), zero vertical velocity.
   - $\delta f_{\text{sat+AFC}}(t)$ interpolated linearly from Ashton (2015) Table 9.
   - Nominal $\delta f_{\text{bias}}(t) = 150.0\text{ Hz} + d_{\text{OCXO}}\cdot(t - t_{18:25})$.
5. **Atmosphere & Winds:** ISA temperature/speed of sound $a(h)$ (for $h \in [9144, 12192]\text{ m}$, i.e., FL300–FL400; tropopause at 11,000 m), $\mathrm{TAS} = M \cdot a(h)$. Trilinear interpolation of NCEP 250 hPa `(u, v)` winds in `(time, lat, lon)` with ascending-latitude normalization. Bilinear interpolation of IGRF-2014 declination $D(\text{lat},\text{lon})$ with $\psi_{\text{true}} = \psi_{\text{mag}} + D$.
6. **Observation Vector & Noise Model:**
   - **7 BTO arcs:** `18:25:27` (Arc 1, R600), `19:41:03` (Arc 2), `20:41:05` (Arc 3), `21:41:27` (Arc 4), `22:41:22` (Arc 5), `00:11:00` (Arc 6), `00:19:29` (Arc 7, R600). Noise: $\sigma_{\text{BTO}} = 29\ \mu\text{s}$ (R1200) and $43\ \mu\text{s}$ (R600), derived from KLIA Table 3 empirical dispersion ($\approx 29\ \mu\text{s}$).
   - **7 Level-Flight Cruise BFOs:** `18:39:58`, `19:41:03`, `20:41:05`, `21:41:27`, `22:41:22`, `23:14:03`, `00:11:00` (with `18:25:27` optionally included/tested in sensitivity, and `00:19:29` EXCLUDED from level-flight BFO likelihood due to end-of-flight descent/OCXO transient). Noise: $\sigma_{\text{BFO}} = 4.3\text{ Hz}$ (Holland 2017, 20 prior flights of 9M-MRO; voice-call averages at `18:39:58` and `23:14:03` use $\sigma_{\text{BFO}} = 4.3\text{ Hz}$ conservatively due to correlated bias).
   - **Initial Condition Anchor (18:22:12 UTC):** Primary radar fix near MEKAR `(6.50°N, 96.50°E)` with NW track `300°` (airway N571 toward IGOGU) until southern turn time `t_turn`.

---

## 2. Four Autopilot Modes

All modes begin at `18:22:12 UTC` at `(lat_0, lon_0) = (6.50°N, 96.50°E)` (with optional small offset) flying NW (`track_init = 300°`, Mach $M$, altitude $h$) until turn time $t_{\text{turn}}$:
1. **`const_true_track`**: After $t_{\text{turn}} \in [18:26, 18:45]$, flies constant true track $\chi_T \in [155^\circ, 215^\circ]$ at constant Mach $M \in [0.72, 0.86]$, altitude $h \in [29000, 41000]\text{ ft}$.
2. **`const_true_heading`**: After $t_{\text{turn}} \in [18:26, 18:45]$, flies constant true heading $\psi_T \in [155^\circ, 215^\circ]$ (ground velocity = TAS vector + NCEP wind vector).
3. **`const_mag_heading`**: After $t_{\text{turn}} \in [18:26, 18:45]$, flies constant magnetic heading $\psi_M \in [155^\circ, 225^\circ]$ ($\psi_T(\text{lat},\text{lon}) = \psi_M + D_{\text{IGRF}}(\text{lat},\text{lon})$ + NCEP wind).
4. **`single_turn`**: Explicit two-leg maneuver allowing a first turn near `18:40` ($t_1 \in [18:28, 18:45]$ onto true heading $\psi_1 \in [150^\circ, 220^\circ]$) AND a second turn near `19:41` ($t_2 \in [19:20, 19:55]$ onto true heading $\psi_2 \in [150^\circ, 220^\circ]$), directly testing single-turn maneuvers at 18:40 vs 19:41.

---

## 3. Three Genuinely Independent Trajectory-Inversion Solvers

1. **Solver A (`profile_opt`)**: Multi-start direct numerical optimization (Nelder-Mead followed by L-BFGS-B polish from 24 stratified Latin-hypercube starts) + profile-likelihood scan over 7th-arc crash latitude (`22°S` to `42°S`) using $\Delta\chi^2 = 2.706$ for 90% profile confidence intervals.
2. **Solver B (`tempered_smc`)**: Tempered Sequential Monte Carlo (annealed importance sampling from prior $\beta_0 = 0$ to posterior $\beta_T = 1$ with adaptive ESS threshold $0.6 N$, systematic resampling, and covariance-adapted Metropolis-Hastings mutation steps). Produces posterior 5th/50th/95th percentiles AND marginal log-evidence $\log Z$ for Bayes factor mode comparison.
3. **Solver C (`importance_grid`)**: Deterministic exhaustive forward-grid importance-weighted sweep over `(Mach, altitude, heading/track, turn_time)` (regular tensor grid evaluated in vectorized batches), computing exact grid-integrated posterior weights, 90% credible intervals, and log-evidence.

---

## 4. Pre-Registered Null & Injection Pass Gates (MUST PASS BEFORE UNBLINDING)

1. **Gate 1 — Physics Calibration Verification:**
   - KLIA tarmac (Table 3) BTO bias mean within `5 μs` of `-495679 μs`.
   - 17:07 UTC BFO sensitivity (Tables 7 & 8) reproduced within `2.0 Hz` across all 6 rows.
   - Ashton (2015) Table 9 example path BFOs (`18:25` to `00:11`) reproduced within `3.0 Hz`.
2. **Gate 2 — Synthetic Planted-Flight Injections ($N \ge 2{,}000$):**
   - 2,000+ synthetic flights uniformly covering true 7th-arc crash latitude `25°S–39°S`, all 4 autopilot modes, plus perturbed subsets with speed step (`±0.03 Mach`) and wind bias (`±10 kt`).
   - **Pass criterion (well-specified subset):** True crash-latitude recovery RMSE $\le 1.5^\circ$, empirical 90% CI coverage $\in [0.80, 0.98]$.
   - **Cross-solver agreement:** On a 12-flight benchmark (3 per mode), Solver A, B, and C median 7th-arc latitudes agree within $\le 0.5^\circ$ (or discrepancy diagnosed and fixed before unblinding).
3. **Gate 3 — Scrambled-BTO/BFO Null Controls ($N \ge 2{,}000$):**
   - 2,000+ null trials generated by permuting BTO/BFO residuals/timestamps across arcs and drawing non-physical randomized BTO/BFO vectors within the observed range.
   - **Pass criterion:** False-positive rate of achieving $\chi^2_{\text{red}} \le 2.0$ must be $< 1.0\%$.

---

## 5. Sensitivity Sweep Protocol (Executed Post-Unblinding)

For each of the 4 autopilot modes, evaluate 7th-arc posterior shift under:
- BTO bias offset: `Δbto_bias ∈ {-60, -30, 0, +30, +60} μs`
- BFO bias offset: `Δf_bias ∈ {-10, -5, 0, +5, +10} Hz`
- OCXO linear drift: `d_ocxo ∈ {-2.0, -1.0, 0.0, +1.0, +2.0} Hz/hr`
- NCEP wind perturbations: wind scale `0.0x` (zero wind), `1.0x` (nominal NCEP), `1.2x`, plus zonal/meridional bias `±10 kt` (`±5.144 m/s`).
- Joint nuisance marginalization via Solver B (`tempered_smc`) with priors `Δbto_bias ~ N(0, 30²) μs`, `Δf_bias ~ N(0, 4²) Hz`, `d_ocxo ~ N(0, 1²) Hz/hr`, `wind_bias ~ N(0, 5²) m/s`.
