# REFEREE_R2.md — Scoped R2 Verification Pass of `mh370_global_bto_bfo`

- **Audited repo:** `rpinho/mh370-global-bto-bfo-2026` (internal pre-release lane `mh370_global_bto_bfo`)
- **Audited commit:** `26fb74c` (`Address REFEREE_R1 minor revision: continuous Solver B assumptions_check & reproducible sensitivity_smc`)
- **Audit date:** 2026-12-13 UTC
- **Embargo:** **SOCIAL EMBARGO** — MH370 work remains strictly private; no X/social/public release without Ricardo's explicit green light.

**VERDICT: ACCEPT**

---

## R2 Verification Checklist

Both `REFEREE_R1` minor-revision items were independently re-executed and verified bit-for-bit at commit `26fb74c`:

1. **R1 Issue 1 Resolved (`mh370_swarm/assumptions_check.py`, `ASSUMPTIONS.md`, `results/assumptions_audit.json`):**
   - Migrated all trajectory inversions in `assumptions_check.py` to winning continuous Solver B (`tempered_smc`, `n_particles=600, n_mh_steps=4`), eliminating Stage-2 grid discretization drift.
   - Independent re-execution returned **`assumptions_audit EXACT match: True`** against `results/assumptions_audit.json`.
   - Key counterexamples confirmed and synced verbatim with `ASSUMPTIONS.md` and `GRIEF.md`:
     - **A1 (`-0.04` Mach step):** `lat_error_deg = +0.939°`, `ci90_covers_truth = False`, `χ²_min = 4.916` (`χ²_red = 0.492`) — silent-bias counterexample confirmed.
     - **A4 (`+45 μs` BTO + `+2.0 Hz/hr` OCXO):** `lat_error_deg = -1.159°`, `ci90_covers_truth = False`, `χ²_min = 17.636` — correlated-nuisance coverage failure confirmed.

2. **R1 Issue 2 Resolved (`mh370_swarm/sensitivity_smc.py`, `GRIEF.md`, `results/sensitivity_smc.json`):**
   - Committed reproducible script `mh370_swarm/sensitivity_smc.py` (enforcing `_verify_gates_before_unblinding` prior to real-data access).
   - Independent re-execution returned **`sensitivity_smc EXACT match (excl runtime_sec): True`** against `results/sensitivity_smc.json`.
   - All 19 continuous Solver B 1D sweeps (`nominal`, BTO `±30/60 μs`, BFO `±5/10 Hz`, OCXO `±1/2 Hz/hr`, `zero_wind`, `ncep_1.2x`, `u/v ±10 kt`) and the evidence-weighted joint nuisance-marginalized SMC posterior (**`[-38.6111°, -37.8560°, -37.2748°]`**, 90% CI width **`1.3363°`**, `nuisance_ess = 4.96` across 24 draws — properly wider than fixed-nuisance `1.20°`) match `GRIEF.md` Critique 4 verbatim.

3. **Regression Suite & Clean State:**
   - Bare `.venv/bin/pytest -v`: **11/11 passed in 16.56s** with zero warnings.
   - Core R1 physics, Ashton Tables 2/3/4/6/9 transcriptions, blinding guards, 4,250 controls, and 4-mode unblinded Solver B numbers remain untouched and verified.

---

## Final Decision

All R1 revision items are cleanly resolved and bit-for-bit reproducible. **VERDICT: ACCEPT** (strictly private under **SOCIAL EMBARGO**).
