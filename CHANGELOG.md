# Changelog

## 2.0.0 (2026-11-27)

Major version: import paths changed (`from slope...` is now `from probosed.slope...`). Previous release: v1.0.0.

### Packaging
- Installable with pip. All modules live under one `probosed` package; `Pyproject.toml` is now `pyproject.toml` (pip does not find the capitalized name on Linux, which includes Colab).
- Core dependencies are numpy, scipy, pandas, matplotlib. PDF/OCR, widget, image and geochem dependencies are optional extras (`probosed[pdf]`, `[widgets]`, `[image]`, `[geochem]`, `[all]`).
- pytest suite (49 tests) and `validation/rebuild_catalog.py`.

### Classifier (`probosed.core_ml.labeler`)
- `labeler.py` is now the classifier that built `fpi_catalog_all_expeditions.csv` (previously only in ProboSed_VCD_FPI.ipynb, Cell 4), with the 308/343/386/405 miners.
- `widget.py` holds the two-axis interactive labeler (previously inline in VCD_labeler.ipynb). Its D flag now means Depositional, matching the classifier and catalog (it was labeled Diagenetic).
- Removed the one-axis pipeline: the old `VCDLabeler` and PyMuPDF `JCORESMiner`, `STABILITY_MAP` and `labels_to_stability_inputs()`. The `widgets` extra no longer installs PyMuPDF.
- Terms match only at word starts: `disturbed` no longer fires inside `undisturbed`, `dish` inside `reddish`, `void` inside `avoided`, `folded` inside `unfolded`. Plurals and past tenses still match.
- Negated terms are ignored ("no faults observed", "no evidence of contorted bedding"). Negation reaches at most five words and stops at "and", "but", "with".
- `rubble` is a drilling disturbance (was FPI 0, tectonic). `homogeneous` no longer sets the gravitational flag (still FPI 0). `whole round` is a sample, not a drilling disturbance.
- Each record stores the word that set its flag (`flag_term`) and the full description text.
- Rebuilt from cached OCR text, this changes 1 of 88 Exp 405 records (828.0 m, rubble) and 2 of 43 Exp 308 records (157.8 m, homogeneous; 214.1 m, "though not folding"). The original classifier reproduces both exported catalogs exactly.

### Slope model (`probosed.slope.stability`)
- `finite_time_lyapunov()`: twin trajectories with shared noise, renormalized. The exact value for this linear model is max(−γ, −k_f) < 0, so the model is not chaotic.
- `calculate_lyapunov()` is deprecated: it returns the same number as before but warns: it measures the growth of the ensemble's spread from identical starting points, not a Lyapunov exponent. The same calculation is available as `ensemble_spread_growth()`.
- `barrier_height()`: B = γθ²/σ_q², a distance-to-failure that does not depend on run length.
- `failure_probability_curve()` (P(t)), `catalog_failure_probability()` (P averaged over an FPI catalog), `stationary_covariance()`, `threshold_from_fpi()`.
- `run_ensemble(q0=...)`: start at rest (default), from the long-run spread (`"settled"`), or at a given q.
- `run_ensemble(bridge=True)`: Brownian-bridge correction for crossings between time steps.
- The mainshock impulse is recorded in `s_ensemble`.
- Defaults are unchanged, so every published P(fail) reproduces exactly (tested).
- `threshold_from_vcd()` docstring: θ = 2 is 3.3 σ_q but about 4.7 standard deviations of the long-run spread; the old text conflated the two.

### Notebooks
- Change-history notes removed from code and notebooks; notebook cross-references updated to the new numbering.
- Replaced the five stale notebooks with the current 17-notebook set, numbered in run order. Each installs the package instead of cloning the repo.
- Stochastic slope stability and parameter sensitivity: the passive margin (Exp 308) now has no fault coupling and no earthquake (`alpha = 0`, `slip_mag = 0`). With the Tohoku pulse, Ursa's intact-fabric P(fail) was 0.110; without it, 0.012. Coupling sweeps are skipped at the passive site.
- Stochastic slope stability: reports the true Lyapunov exponent, the barrier, and how P(fail) changes with run length.
- Failure probability vs depth: fixed the `plot_colour` crash; strength is now normalized by one site-wide reference (normalizing each depth bin separately erased any depth trend); forcing is scaled by 1/γ, consistent with γ as damping elsewhere; datasets too small for a profile are rejected; MTD intervals load from the locked CSV; passive sites are skipped; a warning prints when the strength data stop above the MTDs.
- Parameter sensitivity: figure titles no longer say "C0019J" for every site.
