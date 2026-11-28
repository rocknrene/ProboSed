# ProboSed

[![DOI](https://zenodo.org/badge/1180640235.svg)](https://doi.org/10.5281/zenodo.20669113)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Probabilistic Sediment Stability Pipeline for IODP Multi-Expedition Analysis**

ProboSed is a Python pipeline for extracting Fabric Preservation Index (FPI) scores and process flags from IODP Visual Core Description PDFs, and for running stochastic slope stability models calibrated from those scores. It supports cross-margin comparison across passive and convergent margin settings using data from IODP Expeditions 308, 386, and 405.

---

## Scientific Background

### Governing Equations

Slope displacement $q(t)$ and fault slip $s(t)$ are modeled as coupled Ornstein–Uhlenbeck stochastic differential equations:

```math
ds = -k_f \cdot s \, dt + \sigma_s \, dW_s
```

```math
dq = (-\gamma q + \alpha s) \, dt + \sigma_q \, dW_q
```

Slope failure is defined as a first-passage problem:

```math
\tau = \inf\{ t > 0 : q(t) > \theta(x) \}
```

where the failure threshold $\theta(x)$ is derived from the FPI score:

```math
\theta(x) = \frac{2x}{3}, \quad x \in \{0, 1, 2, 3\}, \quad \theta \in [0, 2]
```

### FPI + Process Flag System

| FPI | Label | Physical meaning | Failure threshold $\theta$ |
|-----|-------|-----------------|--------------------------|
| 3 | Intact | Primary fabric fully preserved | 2.00 |
| 2 | Partially preserved | Minor disruption, fabric recognizable | 1.33 |
| 1 | Fabric destroyed | Scaly/shear surfaces, original fabric lost | 0.67 |
| 0 | Structureless | No fabric, homogeneous or fluidized | 0.00 |

Process flag: **T** = Tectonic · **G** = Gravitational · **D** = Depositional · **F** = Fluid escape · **U** = Undetermined (the same codes in the classifier, the labeling widget and the catalog)

**MTD-context rule:** fault terms appearing within mass-transport context are downgraded T -> G. Faults within MTDs are soft-sediment features, not tectonic structures.

### Physical Parameter Constraints

| Parameter | Value | Physical basis |
|-----------|-------|---------------|
| $\sigma_q$ | 0.6 | Frontal prism $V_p$ = 1550–1750 m/s (Exp 405 LWD, Unit I) |
| $\gamma$ | 1.0 | Moderate restoring force; 1.5–2.0 for seismically strengthened sediment (Exp 386) |
| $\alpha$ | 0.5 | $P_c'$ = 17 MPa overconsolidation supports non-zero coupling (Valdez et al. 2015) |
| `slip_mag` | 3.0 | Scaled from ~50 m coseismic slip at C0019 décollement (Fulton et al. 2013) |

## Installation

```bash
pip install "git+https://github.com/rocknrene/ProboSed.git"          # core: numpy, scipy, pandas, matplotlib
pip install "probosed[all] @ git+https://github.com/rocknrene/ProboSed.git"   # + PDF/OCR, widgets, image, geochem extras
```

In Colab, every notebook starts with that install line. Imports use the package name:

```python
from probosed.slope.stability import run_ensemble, threshold_from_fpi, finite_time_lyapunov, barrier_height
from probosed.core_ml.labeler import classify_text
```

Run the tests with `pip install "probosed[test]"` then `pytest`.

---

## Model notes

These affect how results should be reported.

- **Passive margins get no earthquake.** At Exp 308 (Ursa Basin) the notebooks use `alpha = 0` and `slip_mag = 0`: there is no megathrust to couple to. Applying a Tohoku-scale pulse there would raise Ursa's intact-fabric failure probability from 0.012 to 0.110 for an earthquake the site does not experience. Coupling amplification is reported only for the convergent sites.
- **Failure probability depends on run length.** P(fail) counts any crossing within the simulated window, so it grows with T (C0019J slope-only, FPI 1: 0.36 at T = 2.5, 0.82 at T = 10, 0.97 at T = 20). Report T, or the curve from `failure_probability_curve()`, and compare sites at fixed T.
- **Distance to failure.** `barrier_height(theta, gamma, sigma_q)` gives B = γθ²/σ_q²; the noise-driven failure rate scales as exp(−B), independent of T (checked in `tests/test_stability.py`).
- **The model is not chaotic.** It is a linear OU system, so its Lyapunov exponent is exactly max(−γ, −k_f) < 0. `finite_time_lyapunov()` computes it. `ensemble_spread_growth()` (+0.0897 at C0019J) is a different quantity: the growth rate of the ensemble's spread from identical starting points, which is positive for any parameters. `calculate_lyapunov()` is a deprecated name for it and warns when called.
- **FPI 0** gives θ = 0 at the starting state, so P(fail) = 1 by construction.
- **Time step.** By default failure is checked only at time steps, which biases P(fail) slightly low; `run_ensemble(bridge=True)` adds a Brownian-bridge correction that converges in dt. `q0="settled"` starts paths from the model's long-run spread instead of at rest. Both are off by default so published numbers reproduce exactly.

---

## Validation

- `tests/` (49 tests): the classifier against the notebook's own test cases plus word-boundary, negation and lexicon cases from real VCD text; the slope model against the saved cross-margin numbers, the exact Lyapunov exponent, the barrier scaling, dt convergence and the passive-margin case.
- `validation/rebuild_catalog.py` rebuilds a catalog from cached OCR text and diffs it against the exported CSV. Against the exported catalogs, the original notebook classifier reproduces all 88 Exp 405 and all 43 Exp 308 records exactly; v2.0.0 changes 1 and 2 of them respectively (see `CHANGELOG.md`).

---

## Repository Structure

```
ProboSed/
├── probosed/
│   ├── slope/
│   │   ├── stability.py        OU ensemble, P(fail), barrier, Lyapunov exponent, sensitivity
│   │   ├── toy_model.py        Standalone simulation script
│   │   └── sensitivity_run.py  Sensitivity analysis script
│   ├── core_ml/
│   │   ├── labeler.py          FPI + process flag classifier; Exp 308/343/386/405 VCD miners
│   │   └── widget.py           Interactive two-axis VCDLabeler
│   ├── geochem/geochem_analysis.py   Porewater and headspace gas depth profiles
│   ├── transport/agents.py           Agent-based sediment transport ensemble
│   └── utils/patcher.py              Core image patch extraction
├── notebooks/                  Colab notebooks, numbered in run order
├── tests/                      pytest suite
├── validation/                 Catalog rebuild check
├── pyproject.toml
├── CHANGELOG.md
├── CITATION.cff
├── LICENSE
└── README.md
```

---

## Notebooks

All notebooks run in Google Colab. Each installs ProboSed in its first cell and imports from the `probosed` package; the `.py` files are the source of truth and the notebooks are interactive wrappers. Paths marked `# CHANGE` point to the author's Drive and must be edited.

**Run order:** 01 and 02 first (catalog, then MTD intervals), then 03–12 in order; the rest in any order.

| Notebook | Purpose | Key outputs |
|---|---|---|
| 01_ProboSed_VCD_FPI | Parses VCD PDFs from Expeditions 308 and 405 with OCR (tesseract) and Expedition 386 from the PDF text layer (pdfplumber), using `probosed.core_ml.labeler`. Assigns FPI (0–3) and a process flag (T/G/D/F/U) to each interval. **Run before all other notebooks.** | `fpi_catalog_all_expeditions.csv`, per-expedition catalogs, `fpi_summary_stats.csv`, `deformation_facies_catalog.csv` |
| 02_MTD_Intervals | Builds top/base MTD body intervals from the FPI catalog and a site core summary. | `mtd_intervals_exp{EXP}_{SITE}.csv` |
| 03_MTD_Physical_Property_Quantification | Mann-Whitney U comparison of resistivity, Vp and porosity inside and outside FPI-derived deformation intervals. | `C0019J_MTD_statistics.csv`, depth profiles, box plots |
| 04_LWD_Physical_Property_Analysis | C0019H LWD resistivity and Vp, deformed versus intact intervals. | Statistical comparison table |
| 05_XCT_Density_Integration | XCT Hounsfield unit profiles per deformation interval. | Density profiles by interval |
| 06_Block_Size_Distribution_Imagery | Block boundaries from core photographs; power-law fit. | `C0019J_block_sizes_imagery.csv`, distribution figures |
| 07_Block_Size_Distribution_Colorimetry | Block boundaries from MSCL L* profiles; power-law fit. | Block size distribution |
| 08_Porewater_Geochemistry_Profiles | Porewater and headspace gas profiles for C0019J and C0019M with FPI interval overlays. | Geochemistry figures |
| 09_XRF_Geochemical_Lithology_Profile | Mafic geochemical discontinuity (SiO2 < 50 wt%) at 635.94 m CSF-A; integrated profile. | `C0019J_XRF_profile.png`, `C0019J_integrated_profile.png` |
| 10_Stochastic_Slope_Stability | Coupled OU ensembles for 405 and 386 with and without the Tohoku pulse, and 308 (passive) without an earthquake. σ_q from site Vp. Reports P(fail), coupling multiplier, barrier B, true Lyapunov exponent and the run-length check. | `slope_model_*_crossmargin.png`, `slope_model_crossmargin_summary.csv` |
| 11_Parameter_Sensitivity | One-at-a-time sweeps of α, σ_q, slip magnitude, γ and θ per site (α and slip are not swept at the passive site). | `sensitivity_results_crossmargin.csv`, per-site figures |
| 12_Failure_Probability_vs_Depth | Monte Carlo P(mobilization) under seismic forcing versus depth from vane shear strength, with a site-wide strength reference. Passive sites are skipped. | Depth profiles, `pfail_crossmargin_summary.csv` |
| 13_Structural_Mask_vs_Stress | Structural flags versus Conin et al. borehole breakout stress data. | Structural-stress comparison |
| 14_Resistivity_Image_Panels | RAB resistivity image panels for MTD-9 and MTD-10, Hole C0019H. | Image panels |
| 15_VCD_Labeler | Interactive two-axis labeling of core image patches (`probosed.core_ml.widget.VCDLabeler`). | Labels CSV with FPI, flag and θ |
| 16_Pipeline_Summary_Figures | Workflow diagram and mechanical regime depth profile. | Workflow diagram, regime figure |
| 17_Stochastic_Forcing_Model | Two-component SDE with optional SRCMOD Tohoku slip-rate forcing. | Ensemble figures, `s_forcing.csv` |

---

## Scientific Applications

ProboSed is designed for research in:

- Submarine landslides and mass-transport deposits
- Earthquake-triggered sediment transport at convergent margins
- Probabilistic slope stability modeling
- Marine sediment routing systems
- IODP core data integration with geophysical observations

Development uses core and logging data from the Japan Trench margin (IODP Expeditions 386 and 405) and Ursa Basin, Gulf of Mexico (Expedition 308).

---

## Contributing

Contributions are welcome. Please open an issue to discuss proposed changes before submitting a pull request.

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

## Acknowledgments

Development of ProboSed is part of doctoral research at The Ohio State University, School of Earth Sciences.

**Advisors**
Dr. Brendan Crowell — Co-Advisor
Dr. Jill Leonard-Pingel — Co-Advisor

**Dissertation Committee**
Dr. Cole · Dr. Keep · Dr. Krissek

**Field Science**
Dr. Christine Regalla — Co-Chief Scientist, IODP Expedition 405

**Data**
This work uses data from the International Ocean Discovery Program (IODP), Expeditions 308, 386 and 405.

---

## Selected References

Chester, F.M., et al. (2013). Structure and composition of the plate-boundary slip zone for the 2011 Tohoku-oki earthquake. *Science*, 342(6163), 1208–1211.

Fulton, P.M., et al. (2013). Low coseismic friction on the Tohoku-oki fault determined from temperature measurements. *Science*, 342(6163), 1214–1217.

Valdez, R.D., et al. (2015). Data report: permeability and consolidation behavior of sediments from the northern Japan Trench subduction zone, IODP Site C0019. *Proc. IODP*, 343/343T.

Expedition 405 Scientists (2025). Site C0019. In *Proc. IODP*, 405.

Alstott, J., Bullmore, E., & Plenz, D. (2014). powerlaw: A Python package for analysis of heavy-tailed distributions. *PLOS ONE*, 9(1), e85777.

Haralick, R.M., Shanmugam, K., & Dinstein, I. (1973). Textural features for image classification. *IEEE Transactions on Systems, Man, and Cybernetics*, 3(6), 610–621.
---

## Citation

If you use ProboSed, please cite:

Castillo, R. et al. (in prep). When Slip Happens: From Megathrust Rupture to Nonlinear Shallow Prism Reorganization in the 2011 Tohoku-Oki Earthquake. PhD dissertation, Ohio State University.

See also `CITATION.cff` for machine-readable citation metadata.
