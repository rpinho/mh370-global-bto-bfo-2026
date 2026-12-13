# MH370 Global 7-Arc BTO+BFO Trajectory Inversion

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25162422.svg)](https://doi.org/10.5281/zenodo.25162422)

A pre-registered, blinded global trajectory inversion of the seven Inmarsat Burst Timing Offset (BTO) arcs and level-flight cruise Burst Frequency Offset (BFO) measurements for Malaysia Airlines Flight MH370, built strictly from raw public physical data and validated against 4,250 pre-unblinding synthetic and scrambled-null controls.

> **Disclosure:** Directed by Ricardo Pinho; analysis and independent blind `CLEAN_ROOM` refereeing performed by AI agents; numbers reproduced bit-for-bit from a fresh clone. **Not externally peer-reviewed.**

---

## Summary of Results

After locking the forward physics, four autopilot modes, three independent solvers, and pass gates in [`FREEZE.md`](FREEZE.md) — and passing all calibration, injection, and null gates prior to unblinding — the primary continuous solver (**Solver B, Tempered Sequential Monte Carlo**) yields the following 7th-arc (`00:19:29 UTC`) crossing posteriors on the real Ashton et al. (2015) Table 6 measurements:

| Autopilot Mode | 7th-Arc Lat `[p05, p50, p95]` | 7th-Arc Lon (`p50`) | `χ²_min` (`χ²_red`, dof) | `log Z` |
|---|---|---|---|---|
| `const_true_track` | `[-38.50°, -37.77°, -37.30°]` | `88.86°E` | `16.38` (`1.64`, 10) | `-66.60` |
| `single_turn` (18:40 + 19:41 true hdg) | `[-36.28°, -34.60°, -33.55°]` | `93.51°E` | `29.77` (`3.72`, 8) | `-76.84` |
| `const_true_heading` | `[-36.08°, -35.57°, -35.27°]` | `92.41°E` | `62.33` (`6.23`, 10) | `-91.48` |
| `const_mag_heading` | `[-32.64°, -32.49°, -32.32°]` | `96.24°E` | `146.30` (`14.63`, 10) | `-135.35` |

Marginalizing jointly over BTO bias, BFO bias, OCXO drift, and NCEP wind biases via continuous Tempered SMC (`mh370_swarm/sensitivity_smc.py`) widens the `const_true_track` 90% credible interval from `1.20°` to `1.34°`: **`[-38.61°, -37.86°, -37.27°]`**.

### Important Caveats & Limitations (see [`GRIEF.md`](GRIEF.md) and [`ASSUMPTIONS.md`](ASSUMPTIONS.md))

1. **Structural model uncertainty dominates statistical uncertainty:** Across the four pre-registered autopilot classes, 7th-arc posteriors span `32.3°S–38.5°S` (`33.5°S–38.5°S` for the two best-fitting models). Adding a single ~10° heading change near `19:53 UTC` (`single_turn`) shifts the posterior `3.2°` north from `37.8°S` to `34.6°S`. Unmodeled LNAV routes or mid-flight speed changes could shift the crossing further north.
2. **Prior-ceiling hugging & silent speed-change bias:** Best-fit `const_true_track` sits at `M = 0.844` and `alt = 40,903 ft`. Our assumption audit (`ASSUMPTIONS.md`, A1) demonstrates that an unmodeled `-0.04` Mach step silently biases the inferred 7th-arc latitude by `+0.94°` while maintaining a clean `χ²_red = 0.49`.
3. **Systematic Arc-1 BTO residual:** Every mode shows a `+77 to +100 μs` residual at `18:25:27 UTC` (Arc 1), pointing to primary radar-anchor uncertainty, an early maneuver, or an R600 bias offset.
4. **7th-arc crossing is not seabed impact:** Posteriors localize the `00:19:29 UTC` 7th-arc crossing, not the final ocean impact point.

---

## Pre-Unblinding Validation Gates

- **Gate 1 — Physics Calibration (`tests/test_physics_and_solvers.py`):**
  - KLIA tarmac BTO (Ashton Table 3): mean bias `-495678.6 μs` vs `-495679.0 μs` (`Δ = +0.4 μs`, gate `< 5.0 μs`).
  - 17:07 UTC BFO sensitivity (Ashton Tables 7 & 8): all 6 points within `0.97–1.11 Hz` (gate `< 2.0 Hz`).
  - Ashton Table 9 example path BFO: all 8 epochs within `0.27–1.32 Hz`, RMS `0.62 Hz` (gate `< 3.0 Hz`).
- **Gate 2 & 3 — 4,250 Synthetic & Null Controls (`results/controls_report.json`):**
  - Combined winning-solver ensemble (`N = 1,000` well-specified injections: 750 4D Solver C + 250 6D Solver B): **RMSE = `0.5336°`**, **90% CI coverage = `89.4%`**.
  - Solver B (`tempered_smc`) on 250 6D `single_turn` injections: **RMSE = `0.597°`**, **90% CI coverage = `90.0%`**.
  - Scrambled-BTO/BFO null controls (`N = 2,000`): **FPR (`χ²_red <= 2.0`) = `0 / 2,000` (`0.0%`)**, min `χ²_red = 77.34`.
  - Solver A (`profile_opt`) failed CI coverage (`55.0%`) and Solver C (`importance_grid`) failed 6D CI coverage (`34.4%`); Solver B (`tempered_smc`) survived all gates and was adopted as the primary estimator.

---

## Raw Public Inputs Bundled in `data/raw/`

All external data files needed for offline execution are bundled in `data/raw/`:
- `data/raw/igrf_decl_2014-03-08.npz` — IGRF-2014 magnetic declination grid.
- `data/raw/ncep/uwnd.nc`, `data/raw/ncep/vwnd.nc` — NCEP/NCAR Reanalysis 250 hPa 4xDaily winds (2014-03-07 12Z to 2014-03-08 12Z).
- Satellite ephemeris, KLIA calibration, `δf_sat + δf_AFC`, and 7-arc BTO/BFO observations transcribed in `mh370_swarm/raw_data.py` from Ashton et al. (2015), *The Journal of Navigation* 68, 1–22 (Tables 2–9) and Holland (2017/2018), *arXiv:1702.02432*.

---

## Quickstart & Exact Reproduction

Requires Python 3.9+ with `numpy`, `scipy`, and `pytest`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy scipy pytest

# 1. Run physics calibration, blinding guard, and solver regression suite (11 tests, offline)
pytest -v

# 2. Reproduce continuous Solver B assumption counterexamples (results/assumptions_audit.json)
python -m mh370_swarm.assumptions_check

# 3. Reproduce continuous Solver B 1D & joint nuisance sensitivity sweeps (results/sensitivity_smc.json)
python -m mh370_swarm.sensitivity_smc

# 4. Reproduce full 4,250-flight pre-unblinding control swarm (results/controls_report.json)
python -m mh370_swarm.controls && python -m mh370_swarm.verify_6d_smc

# 5. Reproduce unblinded 4-mode MH370 posteriors (results/unblind_report.json)
python -m mh370_swarm.unblind
```

---

## Repository Contents

- [`FREEZE.md`](FREEZE.md) — Pre-registered blind protocol, forward equations, priors, and pass gates.
- [`ASSUMPTIONS.md`](ASSUMPTIONS.md) — Quantitative audit of 7 modeling assumptions with executable counterexamples.
- [`GRIEF.md`](GRIEF.md) — Self-critical referee-style critique of all limitations and failure modes.
- [`REFEREE_R1.md`](REFEREE_R1.md) & [`REFEREE_R2.md`](REFEREE_R2.md) — Independent blind `CLEAN_ROOM` referee reports (`R1: MINOR REVISION` → `R2: ACCEPT`).
- [`STATUS.md`](STATUS.md) — Timeline, gate numbers, and fresh-clone reproducibility log.
- [`LAUNCH_FACTS.md`](LAUNCH_FACTS.md) — Verified summary numbers, claim limits, and embargo notice.
- `mh370_swarm/` — Forward physics, trajectory integrator, likelihood, three independent solvers, controls, unblinding, and sensitivity scripts.
- `tests/` — Permanent 11-test pytest regression suite.
- `data/raw/` — Bundled public IGRF-2014 and NCEP 250 hPa wind grids.
- `results/` — Bit-for-bit reproducible JSON artifacts (`controls_report.json`, `unblind_report.json`, `assumptions_audit.json`, `sensitivity_smc.json`).

---

## License & Citation

- **Code:** MIT License ([`LICENSE`](LICENSE)).
- **Documentation & Results:** Creative Commons Attribution 4.0 International (CC-BY-4.0).
- **Citation:** Pinho, R. (2026). *MH370 Global 7-Arc BTO+BFO Trajectory Inversion (Pre-Registered Blinded Protocol & Tempered SMC Posterior)* (Version 1.0.0). Zenodo. https://doi.org/10.5281/zenodo.25162422 (see also [`CITATION.cff`](CITATION.cff)).
