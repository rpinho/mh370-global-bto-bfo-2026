# LAUNCH_FACTS.md — Verified Release Facts

> **SOCIAL EMBARGO: no X/social until Ricardo's green light**
>
> Do NOT post anything to X, Instagram, TikTok, or any other social media, and do NOT contact any search operator, government agency, or family member.

---

## Release Metadata

- **Repository:** `https://github.com/rpinho/mh370-global-bto-bfo-2026`
- **Zenodo DOI:** `https://doi.org/10.5281/zenodo.25162422` (Concept DOI: `10.5281/zenodo.25162421`, Record: `https://zenodo.org/record/25162422`)
- **Verification status:** Internally audited via independent blind `CLEAN_ROOM` refereeing (`REFEREE_R1.md` → `MINOR REVISION`, `REFEREE_R2.md` → **`VERDICT: ACCEPT`**). **Not externally peer-reviewed.**
- **AI-assistance disclosure:** Directed by Ricardo Pinho; analysis and independent blind CLEAN_ROOM refereeing performed by AI agents; numbers reproduced bit-for-bit from a fresh clone. Not externally peer-reviewed.

---

## Verified Headline Numbers

### 1. Gate 1 — Forward Physics Calibration (`tests/test_physics_and_solvers.py`)
- **KLIA tarmac BTO (Ashton 2015 Table 3):** mean bias `-495678.6 μs` vs Ashton `-495679.0 μs` (`Δ = +0.4 μs`, gate `< 5.0 μs`).
- **17:07 UTC BFO sensitivity (Ashton Tables 7 & 8):** all 6 rows within `0.97–1.11 Hz` (gate `< 2.0 Hz`).
- **Ashton Table 9 example path BFO:** all 8 epochs within `0.27–1.32 Hz`, RMS `0.62 Hz` (gate `< 3.0 Hz`).
- **Regression test suite:** 11/11 passing (`pytest -v`), offline with bundled `data/raw/`.

### 2. Gate 2 & Gate 3 — Pre-Unblinding Control Swarm (`results/controls_report.json`)
- **4,250 pre-unblinding controls** (2,000 synthetic planted-flight injections across `25°S–39°S` + 2,000 scrambled-BTO/BFO nulls + 250 6D `single_turn` Solver B injections, plus 40-flight cross-solver A/B/C benchmark and 32 A/B null checks):
  - **Combined winning-solver ensemble (N = 1,000 well-specified injections: 750 4D Solver C + 250 6D Solver B):** RMSE = **`0.5336°`** (gate `<= 1.5°`), 90% CI coverage = **`89.4%`** (gate `[80%, 98%]`).
  - **Solver B (`tempered_smc`) alone on 250 6D `single_turn` injections:** RMSE = **`0.597°`**, 90% CI coverage = **`90.0%`**.
  - **Solver B (`tempered_smc`) on 40-flight 4-mode cross-solver benchmark:** RMSE = **`0.499°`**, 90% CI coverage = **`85.0%`**.
  - **Scrambled-BTO/BFO null controls (N = 2,000):** FPR (`χ²_red <= 2.0`) = **`0.0000` (`0 / 2,000`)**, min `χ²_red = 77.34`, median `χ²_red = 7,106.1`.

### 3. Unblinded Real MH370 7-Arc Posteriors (`results/unblind_report.json`, Solver B `tempered_smc`)
| Autopilot Mode | 7th-Arc Lat `[p05, p50, p95]` | 7th-Arc Lon (`p50`) | `χ²_min` (`χ²_red`, dof) | `log Z` |
|---|---|---|---|---|
| `const_true_track` | `[-38.50°, -37.77°, -37.30°]` | `88.86°E` | `16.38` (`1.64`, 10) | `-66.60` |
| `single_turn` | `[-36.28°, -34.60°, -33.55°]` | `93.51°E` | `29.77` (`3.72`, 8) | `-76.84` |
| `const_true_heading` | `[-36.08°, -35.57°, -35.27°]` | `92.41°E` | `62.33` (`6.23`, 10) | `-91.48` |
| `const_mag_heading` | `[-32.64°, -32.49°, -32.32°]` | `96.24°E` | `146.30` (`14.63`, 10) | `-135.35` |

### 4. Continuous SMC Joint Nuisance-Marginalized Posterior (`results/sensitivity_smc.json`)
- For `const_true_track` across 24 evidence-weighted nuisance draws (`Δbto ~ N(0,30²) μs`, `Δf_bias ~ N(0,4²) Hz`, `d_ocxo ~ N(0,1²) Hz/hr`, `u_bias, v_bias ~ N(0,5²) m/s`): **`[-38.61°, -37.86°, -37.27°]`** (90% CI width **`1.34°`** vs fixed-nuisance `1.20°`).

---

## Mandatory Claim Limits (Must Accompany Any Summary)

1. **Structural model uncertainty dominates statistical uncertainty:** Across the 4 frozen autopilot models, 7th-arc posteriors span `32.3°S–38.5°S` (`33.5°S–38.5°S` for the two best-fitting modes). Within-mode statistical uncertainty (`±0.6°`) does NOT capture unmodeled waypoints, LNAV great-circle routes, or speed changes.
2. **Prior-ceiling hugging & silent speed-change bias:** Best-fit `const_true_track` sits at `M = 0.844`, `alt = 40,903 ft`. As shown in `ASSUMPTIONS.md` (A1), an unmodeled `-0.04` Mach step silently shifts the inferred latitude by `+0.94°` while keeping `χ²_red = 0.49`.
3. **Systematic Arc-1 BTO residual:** All 4 modes show a `+77 to +100 μs` residual at `18:25:27 UTC` (Arc 1), reflecting radar-anchor, early-maneuver, or R600-offset uncertainty.
4. **7th-arc crossing ≠ seabed impact:** Posteriors localize the `00:19:29 UTC` 7th-arc crossing, not the final ocean impact point (the `-74 Hz` BFO drop implies descent and an additional `10–40 NM` glide/descent offset).
