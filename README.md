# UTMD-PBPK-UQ Open-Source Computational Framework

**Manuscript:** Multiscale Stoichiometry, Physiologically Based Pharmacokinetic Modeling, and Uncertainty Quantification for Ultrasound-Targeted Renal Quercetin Delivery  
**Authors:** Peiwu Jiang, MD (co-first; ORCID: 0000-0002-5262-3424); Xiaoling Wu, MD (co-first); Xiaoyang Li, MD (corresponding; lxy0556@126.com)  
**Affiliations:** Central Laboratory, Hangzhou TCM Hospital Affiliated to Zhejiang Chinese Medical University, Hangzhou, Zhejiang, China; Department of Nephrology, The 903rd Hospital of the Joint Logistic Support Force, Hangzhou, Zhejiang, China; The Quzhou Affiliated Hospital of Wenzhou Medical University, Quzhou People's Hospital, Quzhou, Zhejiang, 324000, China  
**Funding:** Zhejiang Provincial Administration of Traditional Chinese Medicine [grant number 2027ZL0467]  
**Target Journal:** *Computer Methods and Programs in Biomedicine* (Elsevier)  
**Repository:** https://github.com/pwj055/UTMD-PBPK-UQ-Renal-Quercetin (`v1.0.0`)  
**Permanent Zenodo Archive:** https://doi.org/10.5281/zenodo.25484478  
**License:** MIT License (see `LICENSE`)

## Software Environment Verified
- Python `3.14.6` (compatible with Python `>= 3.10`)
- `numpy >= 1.26` (verified `2.5.0`)
- `scipy >= 1.11` (verified `1.18.0`; stiff `BDF` solver, `rtol=1e-6`, `atol=1e-8`)
- `pandas >= 2.0` (verified `2.3.3`)
- `scikit-learn >= 1.3` (verified `1.9.0`; `StandardScaler`, degree-3 `PolynomialFeatures`, `Ridge`)
- `matplotlib >= 3.8` (verified `3.11.0`)

## Directory Contents
- `02_scripts/` — Complete executable, path-portable Python pipeline (auto-detects repository root via `__file__`):
  - `step9_paper2_v8_decircularize.py`: Closed-mass-balance 17-state PBPK ODE engine, polydisperse `(d_NP, wt%)` packing contours, confined cavitation, `N=2,000` MC, dependent-input surrogate Shapley (`2^d` coalitions), `N=500` unseen direct-ODE tail check, `6,144` direct-ODE Jansen–Sobol bootstrap CIs, and `S1–S4` structural sensitivity checks.
  - `step9b_v81_table_patch.py`: Computes dose-normalized `AUC/Dose` and symmetric total-payload (`Sym_Tot`) alongside `RTI_free` and `R_burden` (`50%` & `100%` RES routing).
  - `plot_paper2_v8_final_figs.py`: Deterministically reproduces Figures 1–4 from verified JSON/CSV tables into `04_figures/Paper2_v8_Figures/`.
  - `step2_...` through `step8_...`: Modular base physical/PBPK/cavitation functions imported by `step9`.
  - `qa_paper2_v81.py`: Automated consistency and mass-balance QA script.
- `03_results_tables/` — Complete machine-readable JSON/CSV numerical outputs verifying every number reported in Tables 1–3, Supplementary Tables S1–S8, and Figures 1–4 (`max_rel_mass_err = 5.47e-8`).

## Quick Reproduction (Zero Path Edits Required)
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Reproduce verified summary tables and Figures 1–4 directly from the repository root:
   ```bash
   python 02_scripts/step9b_v81_table_patch.py
   python 02_scripts/plot_paper2_v8_final_figs.py
   ```
3. To re-run the full `N=2,000` MC + surrogate Shapley + `6,144` direct-ODE Jansen–Sobol pipeline from scratch (~3–6 min on a multi-core CPU):
   ```bash
   python 02_scripts/step9_paper2_v8_decircularize.py
   ```
