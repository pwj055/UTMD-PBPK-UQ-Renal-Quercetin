#!/usr/bin/env python3
"""
Paper 2 v6.0 Converged A+ Upgrade Engine:
  Preserves v5.1 14-state closed-mass-balance backbone 100% intact, and adds:
    1. [Main Upgrade 1] Arch 3b Dose-Decoupled IV Stealth-NP + Blank MB/US
       Temporal Synchronization (Delta-t) Conditional Design Map (closed-mass-balance
       14-state ODE with explicit circulating NP, plasma free aglycone, time-varying
       ultrasound renal NP extravasation PS_NP(t; Delta-t, t_1/2,open), hepatic RES
       NP depot A_liv_np, and dose-matched IV_NP_NoUS & IV_Free controls).
    2. [Main Upgrade 2] Stratified Dependent-Input Global Sensitivity Analysis:
       Exact 2^d-subset Song-Nelson-Staum (2016) Shapley Effects handling the real
       empirical calibration correlation r(cl_sys_scale, kp_tis_scale) = +0.743,
       stratified cleanly per pure release regime (Burst 0h, Rapid NP 5-60m,
       Sustained PLGA 2-48h, Arch 3b), plus direct-ODE Saltelli-Sobol verification
       and a 2D Design-Tradeoff Frontier (24-h Renal AUC vs. 24-h RTI).
    3. [Supp S3] Arch 4 Volume-Loaded Stoichiometric Arithmetic Upper-Bound Table
       (R^3 vs R^2 scaling constrained by verified quercetin oil/PFC solubility and
       literature ADV vaporization thresholds vs. Miller GCH; arithmetic only).
    4. [Supp S4] Parameter-Decoupled Renal Pathophysiology Stress Test (exploratory
       sensitivity on Q_kid, bidirectional f_u,plasma, f_int, CL_conj; NO G_vessel
       conflation, NOT framed as a DKD virtual patient cohort).
    5. [Supp S5] Human Abdominal Depth Acoustic Derating (0.5-1.5 MHz, 4-12 cm) +
       Off-Label Diagnostic DEFINITY Scale Arithmetic + 1-Page Capillary
       Destruction-Replenishment (PRF x tau_refill) Sensitivity.
"""
import os
import sys
import json
import math
import datetime
from itertools import combinations
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.stats import norm
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import KFold, cross_val_score

sys.stdout.reconfigure(line_buffering=True)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(BASE_DIR, "02_scripts")
OUT_TABLES  = os.path.join(BASE_DIR, "03_results_tables")
V6_DIR      = os.path.join(OUT_TABLES, "Paper2_v6_Converged")
os.makedirs(V6_DIR, exist_ok=True)

JSON_IN  = os.path.join(OUT_TABLES, "results_paper2.json")
JSON_OUT = os.path.join(V6_DIR, "results_paper2_v6_converged.json")

sys.path.insert(0, SCRIPTS_DIR)
import step2_paper2_cavitation_and_pbpk_v2 as p2base
import step6_paper2_v5_submission_lock as p2v5

MW_QUE = p2v5.MW_QUE
V_GAS_PRECLIN_UL = p2v5.V_GAS_PRECLIN_UL
FU_MED_NOM = p2v5.FU_MED_NOM


# =============================================================================
# 1. EXTENDED 14-STATE CLOSED-MASS-BALANCE ODE (SUPPORTS Arch 3b & IV_NP_NoUS!)
# =============================================================================
def simulate_pbpk_14state_v6(
    params,
    architecture="Arch3b_IV_NP_BlankMB",
    dose_mg_kg=10.0,
    v_gas_uL=V_GAS_PRECLIN_UL,
    M_gas_ug_per_uL=None,
    f_payload_transfer=0.80,
    E_endo=0.15,
    alpha_utmd_ps=3.0,
    k_mb_leak=0.12,
    t_half_np_rel_h=6.0,
    gamma_plasma_leak=1.0,
    res_to_liver_frac=0.50,
    # Arch 3b specific spatiotemporal parameters:
    t_half_np_circ_h=4.0,       # Intact circulating NP RES half-life (h)
    delta_t_us_min=0.0,         # Delay Delta_t = t_US - t_IV (min); <0 = pre-sonication
    t_half_open_min=30.0,       # Exponential vascular opening closure half-life (min)
    E_open_peak=0.0010,         # Peak single-pass renal NP extravasation extraction fraction (~0.1%/pass -> ~2-3% ID/kid)
    E_base_np=1e-5,             # Realistic passive renal uptake (~0.1-0.2% ID/kid = 0.6-1.1% ID/g without US)
    us_duration_min=3.0,
    tau_close_min=15.0,         # Preserves exact v5.1 decay for Arch 1/2a/2b/3a!
    int_frac=0.22,              # Renal interstitial volume fraction (default 0.22)
    fu_scale=1.0,               # Bidirectional f_u,plasma stress multiplier (Supp S4)
    t_end_h=24.0,
    n_pts=240,
):
    """
    14-state closed-mass-balance ODE (t = 0..24 h), extending v5.1 cleanly to
    Arch3b_IV_NP_BlankMB and IV_NP_NoUS while preserving exact mass conservation.
    """
    p = params.copy()
    # Apply bidirectional f_u,plasma scaling cleanly when running Supp S4 stress tests
    if abs(fu_scale - 1.0) > 1e-9:
        p["fu_plasma"] = p["fu_plasma"] * fu_scale
        # Under well-stirred restrictive clearance for highly bound drugs (f_u ~ 0.015),
        # systemic free-drug clearance scales approximately linearly with f_u,plasma
        p["cl_sys_phase2"] = p["cl_sys_phase2"] * fu_scale
        p["cl_int_hep"] = p["cl_int_hep"] * fu_scale

    y0 = np.zeros(14)
    fa_eff, fg_eff = p["fa"], p["fg"]
    is_us_mb = False
    is_us_ps = False
    is_iv_np = False
    use_np = False

    if architecture == "Oral_Free":
        total_nmol = (dose_mg_kg * p["bw"] * 1000.0 / MW_QUE) * 1000.0
        y0[0] = total_nmol * fa_eff
        y0[10] = total_nmol * (1.0 - fa_eff)
    elif architecture == "IV_Free":
        total_nmol = (dose_mg_kg * p["bw"] * 1000.0 / MW_QUE) * 1000.0
        y0[2] = total_nmol
    elif architecture in ("Arch1_Monolayer_MB", "Arch2_Tethered_MB"):
        if M_gas_ug_per_uL is not None:
            total_ug = float(v_gas_uL) * float(M_gas_ug_per_uL)
            dose_mg_kg = (total_ug * 1e-3) / p["bw"]
        else:
            total_ug = dose_mg_kg * p["bw"] * 1000.0
        total_nmol = (total_ug / MW_QUE) * 1000.0
        y0[4] = total_nmol
        is_us_mb = True
        is_us_ps = True
        use_np = (t_half_np_rel_h > 1e-6)
    elif architecture == "Arch3_FreeLikeIV_BlankMB":
        total_nmol = (dose_mg_kg * p["bw"] * 1000.0 / MW_QUE) * 1000.0
        y0[2] = total_nmol
        is_us_ps = True
    elif architecture in ("Arch3b_IV_NP_BlankMB", "IV_NP_NoUS"):
        total_nmol = (dose_mg_kg * p["bw"] * 1000.0 / MW_QUE) * 1000.0
        y0[12] = total_nmol  # State 12 = A_np_circ (intact circulating nanoparticles!)
        is_iv_np = True
        use_np = True
        is_us_ps = (architecture == "Arch3b_IV_NP_BlankMB")
    else:
        raise ValueError(architecture)

    k_np_rel = np.log(2.0) / max(t_half_np_rel_h, 1e-6) if use_np else 0.0
    k_np_circ_res = np.log(2.0) / (t_half_np_circ_h if is_iv_np else 0.50)

    if use_np and not is_iv_np:
        p["k_mb_leak"] = float(gamma_plasma_leak * k_np_rel)
    else:
        p["k_mb_leak"] = float(k_mb_leak)

    t_us_h = us_duration_min / 60.0
    dt_us_h = delta_t_us_min / 60.0
    # Use exact v5.1 tau_close_min decay for Arch 1/2/3a, and explicit t_half_open_min for Arch 3b!
    k_close_h = (np.log(2.0) / max(t_half_open_min / 60.0, 1e-5)) if is_iv_np else (1.0 / max(tau_close_min / 60.0, 1e-5))

    f_ir = p["f_irrad_kid"]
    f_un = 1.0 - f_ir
    v_ki_int = int_frac * f_ir * p["v_kid_tis"]
    v_ki_cel = (1.0 - int_frac) * f_ir * p["v_kid_tis"]
    v_ku_int = int_frac * f_un * p["v_kid_tis"]
    v_ku_cel = (1.0 - int_frac) * f_un * p["v_kid_tis"]
    q_ki = f_ir * p["q_kid"]
    q_ku = f_un * p["q_kid"]
    ps_ki_base = f_ir * p["ps_kid_base"]
    ps_ku_base = f_un * p["ps_kid_base"]
    k_cell_in_base, k_cell_out_base = 0.55, 0.45

    def g_open_fn(t):
        """Dimensionless ultrasound vascular opening profile g_open(t) in [0, 1]."""
        if not is_us_ps:
            return 0.0, 0.0
        if dt_us_h < 0.0:
            # Pre-sonication: US finished at t_end = dt_us_h < 0 -> already decaying at t=0
            return 0.0, float(np.exp(-k_close_h * (t - dt_us_h)))
        else:
            if t < dt_us_h:
                return 0.0, 0.0
            elif t <= dt_us_h + t_us_h:
                return 1.0, float(1.0 - np.exp(-(t - dt_us_h) / 0.008))
            else:
                g_end = 1.0 - np.exp(-t_us_h / 0.008)
                return 0.0, float(g_end * np.exp(-k_close_h * (t - (dt_us_h + t_us_h))))

    def ode_rhs(t, y):
        a_gut, a_liv, a_pl, a_conj, a_mb, a_kii, a_kic, a_kui, a_kuc, a_rest, a_elim, a_np_kid, a_np_circ, a_np_liv = np.maximum(y, 0.0)
        c_pl = a_pl / p["v_plasma"]
        c_liv_v = a_liv / (p["v_liver"] * p["kp_liver"])
        c_rest_v = a_rest / (p["v_rest"] * p["kp_rest"])
        c_mb = a_mb / p["v_plasma"]
        c_np_pl = a_np_circ / p["v_plasma"]
        c_kii = a_kii / (v_ki_int * p["kp_kid"])
        c_kui = a_kui / (v_ku_int * p["kp_kid"])

        flux_abs = p["ka"] * a_gut
        flux_gut_portal = flux_abs * fg_eff
        flux_gut_conj = flux_abs * (1.0 - fg_eff)

        us_on, g_open = g_open_fn(t)
        ps_gain = 1.0 + alpha_utmd_ps * g_open

        flux_mb_burst = (us_on * q_ki * f_payload_transfer * c_mb) if is_us_mb else 0.0
        flux_mb_leak = p["k_mb_leak"] * a_mb
        flux_mb_res = p["k_mb_res"] * a_mb

        e_eff = float(np.clip(E_endo * p["fib_mod"], 0.0, 1.0))
        flux_burst_paren = e_eff * flux_mb_burst
        flux_burst_vasc = (1.0 - e_eff) * flux_mb_burst
        ps_ki_eff = ps_ki_base * ps_gain * p["fib_mod"]

        if use_np:
            flux_np_kid_rel = k_np_rel * a_np_kid
            flux_np_circ_rel = k_np_rel * a_np_circ
            flux_np_circ_res = k_np_circ_res * a_np_circ

            # Arch 3b / IV_NP_NoUS: time-varying renal NP extravasation from A_np_circ -> A_kid_irrad_np
            if is_iv_np:
                e_ext_inst = float(np.clip(E_base_np + (E_open_peak * g_open if is_us_ps else 0.0), 0.0, 0.95))
                flux_np_ext_irrad = q_ki * c_np_pl * e_ext_inst
                # Unirradiated kidney receives only baseline passive NP capture (zero US boost)
                flux_np_ext_unirr = q_ku * c_np_pl * E_base_np
            else:
                flux_np_ext_irrad = 0.0
                flux_np_ext_unirr = 0.0

            da_np_kid = flux_burst_paren + flux_np_ext_irrad - flux_np_kid_rel
            da_np_circ = flux_burst_vasc - flux_np_ext_irrad - flux_np_ext_unirr - flux_np_circ_rel - flux_np_circ_res
            c_kv_ir = (q_ki * c_pl + ps_ki_eff * c_kii) / (q_ki + ps_ki_eff)
            flux_vasc_to_kii = ps_ki_eff * (c_kv_ir - c_kii) + flux_np_kid_rel

            # Unirradiated passive NP enters unirradiated interstitium directly (negligible E_base_np)
            tot_res = flux_mb_res + flux_np_circ_res
            res_to_liv_np = res_to_liver_frac * tot_res
            res_bypass = (1.0 - res_to_liver_frac) * tot_res
            flux_np_liv_rel = k_np_rel * a_np_liv
            da_np_liv = res_to_liv_np - flux_np_liv_rel
            liv_res_input = flux_np_liv_rel
        else:
            flux_np_circ_rel = 0.0
            flux_np_ext_unirr = 0.0
            da_np_kid = 0.0
            da_np_circ = 0.0
            da_np_liv = 0.0
            c_kv_ir = (q_ki * c_pl + flux_burst_vasc + ps_ki_eff * c_kii) / (q_ki + ps_ki_eff)
            flux_vasc_to_kii = ps_ki_eff * (c_kv_ir - c_kii) + flux_burst_paren
            liv_res_input = res_to_liver_frac * flux_mb_res
            res_bypass = (1.0 - res_to_liver_frac) * flux_mb_res

        k_in_ir = k_cell_in_base * (1.0 + 1.8 * (ps_gain - 1.0))
        flux_kii_to_kic = k_in_ir * a_kii - k_cell_out_base * (v_ki_int / v_ki_cel) * a_kic
        flux_kic_elim = p["k_intra_elim"] * a_kic

        ps_ku_eff = ps_ku_base * p["fib_mod"]
        c_kv_un = (q_ku * c_pl + ps_ku_eff * c_kui) / (q_ku + ps_ku_eff)
        flux_vasc_to_kui = ps_ku_eff * (c_kv_un - c_kui) + flux_np_ext_unirr
        flux_kui_to_kuc = k_cell_in_base * a_kui - k_cell_out_base * (v_ku_int / v_ku_cel) * a_kuc
        flux_kuc_elim = p["k_intra_elim"] * a_kuc

        da_gut = -flux_abs
        flux_hep_met = p["cl_int_hep"] * c_liv_v
        da_liv = flux_gut_portal + p["q_liv"] * (c_pl - c_liv_v) + liv_res_input - flux_hep_met
        flux_sys_met = p["cl_sys_phase2"] * c_pl
        da_pl = (p["q_liv"] * (c_liv_v - c_pl) + q_ki * (c_kv_ir - c_pl) + q_ku * (c_kv_un - c_pl)
                 + p["q_rest"] * (c_rest_v - c_pl) + flux_mb_leak + flux_np_circ_rel - flux_sys_met)
        flux_conj_elim = p["cl_conj_elim"] * (a_conj / p["v_conj"])
        da_conj = flux_gut_conj + flux_hep_met + flux_sys_met + 0.45 * res_bypass - flux_conj_elim
        da_mb = -flux_mb_burst - flux_mb_leak - flux_mb_res
        da_kii = flux_vasc_to_kii - flux_kii_to_kic
        da_kic = flux_kii_to_kic - flux_kic_elim
        da_kui = flux_vasc_to_kui - flux_kui_to_kuc
        da_kuc = flux_kui_to_kuc - flux_kuc_elim
        da_rest = p["q_rest"] * (c_pl - c_rest_v)
        da_elim = flux_conj_elim + flux_kic_elim + flux_kuc_elim + 0.55 * res_bypass
        return [da_gut, da_liv, da_pl, da_conj, da_mb, da_kii, da_kic, da_kui, da_kuc, da_rest, da_elim, da_np_kid, da_np_circ, da_np_liv]

    # Dense evaluation grid around US onset for high accuracy across arbitrary Delta_t
    t_marks = [0.0, t_end_h]
    if is_us_ps and dt_us_h >= 0.0:
        t_marks.extend([max(0.0, dt_us_h), min(t_end_h, dt_us_h + t_us_h), min(t_end_h, dt_us_h + 1.0)])
    t_grid_parts = [
        np.linspace(0.0, 0.5, 60, endpoint=False),
        np.linspace(0.5, 4.0, 60, endpoint=False),
        np.linspace(4.0, t_end_h, 60),
    ]
    if is_us_ps and dt_us_h > 0.05:
        t_grid_parts.append(np.linspace(max(0.0, dt_us_h - 0.02), min(t_end_h, dt_us_h + 0.5), 40))
    t_eval = np.unique(np.clip(np.concatenate(t_grid_parts), 0.0, t_end_h))

    sol = solve_ivp(ode_rhs, (0.0, t_end_h), y0, method="BDF", t_eval=t_eval, rtol=1e-5, atol=1e-7, max_step=0.25)
    t_h = sol.t
    mass_err = float(np.max(np.abs(np.sum(sol.y, axis=0) - total_nmol)) / max(total_nmol, 1e-12))

    c_kid = (sol.y[5] + sol.y[6]) / (f_ir * p["v_kid_tis"]) / 1000.0
    c_int = sol.y[5] / v_ki_int / 1000.0
    c_liv = sol.y[1] / p["v_liver"] / 1000.0
    c_pl  = sol.y[2] / p["v_plasma"] / 1000.0
    np_kid_peak_pct = float(100.0 * np.max(sol.y[11]) / max(total_nmol, 1e-12))

    auc_k = float(np.trapezoid(c_kid, t_h))
    auc_l = float(np.trapezoid(c_liv, t_h))
    auc_p = float(np.trapezoid(c_pl, t_h))
    dt = np.diff(t_h)
    t_gt1 = float(np.sum(dt * (0.5 * (c_kid[:-1] >= 1.0) + 0.5 * (c_kid[1:] >= 1.0))))
    t_gt5 = float(np.sum(dt * (0.5 * (c_kid[:-1] >= 5.0) + 0.5 * (c_kid[1:] >= 5.0))))

    return {
        "dose_mg_kg": round(float(dose_mg_kg), 4),
        "mass_err": mass_err,
        "cmax_kid_uM": round(float(np.max(c_kid)), 4),
        "cmax_int_uM": round(float(np.max(c_int)), 4),
        "auc24_kid_uM_h": round(auc_k, 4),
        "auc24_liv_uM_h": round(auc_l, 4),
        "auc24_pl_uM_h": round(auc_p, 4),
        "rti_liv_24h": round(auc_k / max(auc_l, 1e-9), 3),
        "np_kid_peak_pct_ID": round(np_kid_peak_pct, 2),
        "T_gt_1uM_h": round(t_gt1, 2),
        "T_gt_5uM_h": round(t_gt5, 2),
    }


def run_unit_tests_v6(p_m):
    """Strict automated verification of mass conservation and limiting identities."""
    t_m15 = simulate_pbpk_14state_v6(p_m, "Arch3b_IV_NP_BlankMB", dose_mg_kg=10.0, delta_t_us_min=-15.0)
    t_0   = simulate_pbpk_14state_v6(p_m, "Arch3b_IV_NP_BlankMB", dose_mg_kg=10.0, delta_t_us_min=0.0)
    t_p60 = simulate_pbpk_14state_v6(p_m, "Arch3b_IV_NP_BlankMB", dose_mg_kg=10.0, delta_t_us_min=60.0)
    t_null = simulate_pbpk_14state_v6(p_m, "Arch3b_IV_NP_BlankMB", dose_mg_kg=10.0, E_open_peak=0.0, alpha_utmd_ps=0.0)
    t_nous = simulate_pbpk_14state_v6(p_m, "IV_NP_NoUS", dose_mg_kg=10.0)
    t_fast = simulate_pbpk_14state_v6(p_m, "IV_NP_NoUS", dose_mg_kg=10.0, t_half_np_rel_h=0.005, t_half_np_circ_h=100.0, E_base_np=0.0)
    t_ivf  = simulate_pbpk_14state_v6(p_m, "IV_Free", dose_mg_kg=10.0)
    # Also verify passive untargeted renal uptake of IV_NP_NoUS at nominal (t_rel=6h, t_np=4h)
    t_pass = simulate_pbpk_14state_v6(p_m, "IV_NP_NoUS", dose_mg_kg=10.0, t_half_np_rel_h=6.0, t_half_np_circ_h=4.0)

    max_err = max(t_m15["mass_err"], t_0["mass_err"], t_p60["mass_err"], t_nous["mass_err"])
    null_diff = abs(t_null["auc24_kid_uM_h"] - t_nous["auc24_kid_uM_h"]) / max(t_nous["auc24_kid_uM_h"], 1e-9)
    lim_diff = abs(t_fast["auc24_kid_uM_h"] - t_ivf["auc24_kid_uM_h"]) / max(t_ivf["auc24_kid_uM_h"], 1e-9)

    assert max_err < 1e-6, f"Mass conservation failed: {max_err}"
    assert null_diff < 1e-5, f"Null US boundary mismatch: {null_diff}"
    assert lim_diff < 0.02, f"Fast-release limit mismatch vs IV_Free: {lim_diff}"
    return {
        "max_rel_mass_err_arch3b": float(f"{max_err:.3e}"),
        "null_US_vs_IVNP_NoUS_rel_diff": float(f"{null_diff:.3e}"),
        "fast_release_limit_vs_IVFree_rel_diff": round(float(lim_diff), 5),
        "passive_IVNP_NoUS_peak_kid_pctID": t_pass["np_kid_peak_pct_ID"],
        "passive_IVNP_NoUS_RTI": t_pass["rti_liv_24h"],
        "status": "ALL_PASS",
    }


# =============================================================================
# 2. MODULE 1 (MAIN): Arch 3b TEMPORAL SYNCHRONIZATION (Delta-t) DESIGN MAP
# =============================================================================
def _mc_arch3b_chunk(args):
    (cal_vec, cl_a, kp_a, kp_ex, eop_a, top_a, tnp_a, trel_a, al_a, dt_min, dose_v, is_us) = args
    n = len(cl_a)
    ck, ak, al, rti, pkid = np.empty(n), np.empty(n), np.empty(n), np.empty(n), np.empty(n)
    arch = "Arch3b_IV_NP_BlankMB" if is_us else "IV_NP_NoUS"
    for i in range(n):
        p_i = p2base.get_pbpk_params("mouse", "normal", [float(cl_a[i]), float(kp_a[i]), cal_vec[2], cal_vec[3]])
        p_i["kp_kid"] *= float(kp_ex[i])
        r = simulate_pbpk_14state_v6(
            p_i, architecture=arch, dose_mg_kg=dose_v,
            alpha_utmd_ps=float(al_a[i]), t_half_np_rel_h=float(trel_a[i]),
            t_half_np_circ_h=float(tnp_a[i]), delta_t_us_min=float(dt_min),
            t_half_open_min=float(top_a[i]), E_open_peak=float(eop_a[i]),
            res_to_liver_frac=0.50, t_end_h=24.0, n_pts=160,
        )
        ck[i], ak[i], al[i], rti[i], pkid[i] = r["cmax_kid_uM"], r["auc24_kid_uM_h"], r["auc24_liv_uM_h"], r["rti_liv_24h"], r["np_kid_peak_pct_ID"]
    return ck, ak, al, rti, pkid


def run_arch3b_design_map(p_m, cal_vec, cov_2x2):
    print("\n[Module 1] Arch 3b Dose-Decoupled IV-NP + Blank MB/US Temporal Synchronization (Delta-t)...")
    dose_v = 10.0  # 10 mg/kg active quercetin (completely decoupled from microbubble gas volume!)
    r_iv10 = simulate_pbpk_14state_v6(p_m, "IV_Free", dose_mg_kg=dose_v)

    # 1A. Deterministic Delta-t curves across 4 NP kinetic profiles (E_open_peak = 0.0010, t_open = 30 min -> ~2.5% ID/kid)
    dt_grid = [-30.0, -15.0, -5.0, 0.0, 5.0, 15.0, 30.0, 60.0, 120.0, 240.0]
    profiles = [
        ("FastRel_ShortCirc (15m / 0.5h)",   0.25, 0.5),
        ("RapidRel_ModCirc (1h / 2h)",       1.0,  2.0),
        ("SustRel_Stealth (6h / 6h)",        6.0,  6.0),
        ("SlowRel_LongStealth (24h / 12h)", 24.0, 12.0),
    ]
    dt_rows = []
    for pname, trel, tnp in profiles:
        r_nous = simulate_pbpk_14state_v6(p_m, "IV_NP_NoUS", dose_mg_kg=dose_v, t_half_np_rel_h=trel, t_half_np_circ_h=tnp)
        for dt_m in dt_grid:
            r_us = simulate_pbpk_14state_v6(
                p_m, "Arch3b_IV_NP_BlankMB", dose_mg_kg=dose_v,
                t_half_np_rel_h=trel, t_half_np_circ_h=tnp,
                delta_t_us_min=dt_m, t_half_open_min=30.0, E_open_peak=0.0010, alpha_utmd_ps=3.0
            )
            dt_rows.append({
                "profile": pname, "t_rel_h": trel, "t_np_h": tnp, "delta_t_min": dt_m,
                "cmax_uM": r_us["cmax_kid_uM"], "auc24_uM_h": r_us["auc24_kid_uM_h"],
                "rti_24h": r_us["rti_liv_24h"], "np_kid_pct_ID": r_us["np_kid_peak_pct_ID"],
                "nous_cmax_uM": r_nous["cmax_kid_uM"], "nous_auc24_uM_h": r_nous["auc24_kid_uM_h"],
                "gain_auc_vs_IVNP": round(r_us["auc24_kid_uM_h"] / max(r_nous["auc24_kid_uM_h"], 1e-9), 2),
                "gain_cmax_vs_IVNP": round(r_us["cmax_kid_uM"] / max(r_nous["cmax_kid_uM"], 1e-9), 2),
                "gain_auc_vs_IVFree": round(r_us["auc24_kid_uM_h"] / max(r_iv10["auc24_kid_uM_h"], 1e-9), 2),
            })
    df_dt = pd.DataFrame(dt_rows)
    df_dt.to_csv(os.path.join(V6_DIR, "table_v6_arch3b_delta_t_curves.csv"), index=False)

    # 1B. 2D Conditional Heatmap: t_half_open (5-240 min) x t_half_rel (0.25-24 h) at Delta-t = 0, t_np = 4 h
    top_grid  = [5.0, 15.0, 30.0, 60.0, 120.0, 240.0]
    trel_grid = [0.25, 0.5, 1.0, 2.0, 6.0, 12.0, 24.0]
    hm_rows = []
    for e_pk in [0.0005, 0.0010, 0.0030]:
        for trel in trel_grid:
            r_nous = simulate_pbpk_14state_v6(p_m, "IV_NP_NoUS", dose_mg_kg=dose_v, t_half_np_rel_h=trel, t_half_np_circ_h=4.0)
            for top in top_grid:
                r_us = simulate_pbpk_14state_v6(
                    p_m, "Arch3b_IV_NP_BlankMB", dose_mg_kg=dose_v,
                    t_half_np_rel_h=trel, t_half_np_circ_h=4.0,
                    delta_t_us_min=0.0, t_half_open_min=top, E_open_peak=e_pk, alpha_utmd_ps=3.0
                )
                hm_rows.append({
                    "E_open_peak": e_pk, "t_rel_h": trel, "t_open_min": top,
                    "cmax_uM": r_us["cmax_kid_uM"], "auc24_uM_h": r_us["auc24_kid_uM_h"],
                    "rti_24h": r_us["rti_liv_24h"], "np_kid_pct_ID": r_us["np_kid_peak_pct_ID"],
                    "gain_auc_vs_IVNP": round(r_us["auc24_kid_uM_h"] / max(r_nous["auc24_kid_uM_h"], 1e-9), 2),
                    "gain_auc_vs_IVFree": round(r_us["auc24_kid_uM_h"] / max(r_iv10["auc24_kid_uM_h"], 1e-9), 2),
                })
    df_hm = pd.DataFrame(hm_rows)
    df_hm.to_csv(os.path.join(V6_DIR, "table_v6_arch3b_2d_open_vs_rel_heatmap.csv"), index=False)

    # 1C. Coupled N=1,500 MC Scenarios for Arch 3b (Conservative vs Upper-Range E_open; Delta-t = 0, +30, -15 min)
    rng = np.random.default_rng(202706)
    N = 1500
    n_workers = min(8, os.cpu_count() or 4)
    draws_cal = rng.multivariate_normal([cal_vec[0], cal_vec[1]], cov_2x2, size=N)
    cl_a = np.clip(draws_cal[:, 0], 0.20, 1.50)
    kp_a = np.clip(draws_cal[:, 1], 0.35, 3.00)
    kp_ex = np.exp(rng.normal(0.0, 0.30, size=N))
    top_a  = np.exp(rng.uniform(np.log(5.0), np.log(120.0), size=N))       # 5 min - 2 h closure half-life
    tnp_a  = np.exp(rng.uniform(np.log(0.5), np.log(8.0), size=N))         # 0.5 - 8 h NP circulation half-life
    trel_a = np.exp(rng.uniform(np.log(0.5), np.log(24.0), size=N))        # 0.5 - 24 h NP release half-life
    al_a   = rng.uniform(0.0, 6.0, size=N)
    eop_cons = np.exp(rng.uniform(np.log(0.0002), np.log(0.0015), size=N)) # Conservative: 0.02-0.15%/pass (~0.5-2.5% ID/kid)
    eop_mod  = np.exp(rng.uniform(np.log(0.0010), np.log(0.0050), size=N)) # Upper-Range:  0.10-0.50%/pass (~2-8% ID/kid)

    def run_par(eop_vec, dt_m, is_us):
        chunks = []
        step = N // n_workers
        for w in range(n_workers):
            s, e = w * step, (N if w == n_workers - 1 else (w + 1) * step)
            chunks.append((cal_vec, cl_a[s:e], kp_a[s:e], kp_ex[s:e], eop_vec[s:e],
                           top_a[s:e], tnp_a[s:e], trel_a[s:e], al_a[s:e], dt_m, dose_v, is_us))
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            res = list(ex.map(_mc_arch3b_chunk, chunks))
        return tuple(np.concatenate([r[k] for r in res]) for k in range(5))

    ck_nous, ak_nous, al_nous, rti_nous, _ = run_par(eop_cons, 0.0, False)
    # Also compute dose-matched IV_Free (10 mg/kg) on exact same PK draws!
    iv_ck, iv_ak, iv_al = np.empty(N), np.empty(N), np.empty(N)
    for i in range(N):
        p_i = p2base.get_pbpk_params("mouse", "normal", [float(cl_a[i]), float(kp_a[i]), cal_vec[2], cal_vec[3]])
        p_i["kp_kid"] *= float(kp_ex[i])
        r = simulate_pbpk_14state_v6(p_i, "IV_Free", dose_mg_kg=dose_v, n_pts=140)
        iv_ck[i], iv_ak[i], iv_al[i] = r["cmax_kid_uM"], r["auc24_kid_uM_h"], r["auc24_liv_uM_h"]

    mc_rows = []
    scenarios = [
        ("Conservative E_open (0.02-0.15%/pass), Delta_t=0 min",  eop_cons,   0.0),
        ("Conservative E_open (0.02-0.15%/pass), Delta_t=+30 min", eop_cons, 30.0),
        ("Conservative E_open (0.02-0.15%/pass), Delta_t=-15 min", eop_cons, -15.0),
        ("Upper-Range E_open (0.10-0.50%/pass), Delta_t=0 min",   eop_mod,    0.0),
        ("Upper-Range E_open (0.10-0.50%/pass), Delta_t=+30 min", eop_mod,   30.0),
        ("Upper-Range E_open (0.10-0.50%/pass), Delta_t=-15 min", eop_mod,  -15.0),
    ]
    mc_store_mod0 = None
    for slbl, evec, dtm in scenarios:
        ck, ak, al, rti, pkid = run_par(evec, dtm, True)
        g_np = ak / np.maximum(ak_nous, 1e-9)
        g_iv = ak / np.maximum(iv_ak, 1e-9)
        g_cm_np = ck / np.maximum(ck_nous, 1e-9)
        if slbl.startswith("Upper-Range") and dtm == 0.0:
            mc_store_mod0 = (ck, ak, al, rti, g_np, g_iv, evec, top_a, tnp_a, trel_a, cl_a, kp_a, kp_ex, al_a)
        mc_rows.append({
            "Scenario_10mgkg": slbl,
            "Cmax_med_UI90": [round(float(np.median(ck)), 2), round(float(np.percentile(ck, 5)), 2), round(float(np.percentile(ck, 95)), 2)],
            "AUC24_med_UI90": [round(float(np.median(ak)), 2), round(float(np.percentile(ak, 5)), 2), round(float(np.percentile(ak, 95)), 2)],
            "US_AUC_gain_vs_IVNP_med_UI90": [round(float(np.median(g_np)), 2), round(float(np.percentile(g_np, 5)), 2), round(float(np.percentile(g_np, 95)), 2)],
            "US_Cmax_gain_vs_IVNP_med_UI90": [round(float(np.median(g_cm_np)), 2), round(float(np.percentile(g_cm_np, 5)), 2), round(float(np.percentile(g_cm_np, 95)), 2)],
            "AUC_gain_vs_IVFree_med_UI90": [round(float(np.median(g_iv)), 2), round(float(np.percentile(g_iv, 5)), 2), round(float(np.percentile(g_iv, 95)), 2)],
            "RTI_24h_med_UI90": [round(float(np.median(rti)), 2), round(float(np.percentile(rti, 5)), 2), round(float(np.percentile(rti, 95)), 2)],
            "NP_kid_peak_pctID_med_UI90": [round(float(np.median(pkid)), 2), round(float(np.percentile(pkid, 5)), 2), round(float(np.percentile(pkid, 95)), 2)],
            "Attain_10uM": p2v5.exact_ci(ck >= 10.0),
        })
    # Add No-US NP & IV_Free baselines
    mc_summary = {
        "IV_NP_NoUS_10mgkg": {
            "Cmax_med_UI90": [round(float(np.median(ck_nous)), 2), round(float(np.percentile(ck_nous, 5)), 2), round(float(np.percentile(ck_nous, 95)), 2)],
            "AUC24_med_UI90": [round(float(np.median(ak_nous)), 2), round(float(np.percentile(ak_nous, 5)), 2), round(float(np.percentile(ak_nous, 95)), 2)],
            "RTI_24h_med_UI90": [round(float(np.median(rti_nous)), 2), round(float(np.percentile(rti_nous, 5)), 2), round(float(np.percentile(rti_nous, 95)), 2)],
        },
        "IV_Free_10mgkg": {
            "Cmax_med_UI90": [round(float(np.median(iv_ck)), 2), round(float(np.percentile(iv_ck, 5)), 2), round(float(np.percentile(iv_ck, 95)), 2)],
            "AUC24_med_UI90": [round(float(np.median(iv_ak)), 2), round(float(np.percentile(iv_ak, 5)), 2), round(float(np.percentile(iv_ak, 95)), 2)],
            "RTI_24h_med_UI90": [round(float(np.median(iv_ak / np.maximum(iv_al, 1e-9))), 2),
                                 round(float(np.percentile(iv_ak / np.maximum(iv_al, 1e-9), 5)), 2),
                                 round(float(np.percentile(iv_ak / np.maximum(iv_al, 1e-9), 95)), 2)],
        },
        "arch3b_scenarios": mc_rows,
    }
    print("  Arch 3b MC summary (10 mg/kg):")
    for r in mc_rows:
        print(f"    {r['Scenario_10mgkg']:54s} | Cmax={r['Cmax_med_UI90'][0]:5.2f} | AUC={r['AUC24_med_UI90'][0]:5.2f} | Gain/NP={r['US_AUC_gain_vs_IVNP_med_UI90'][0]:4.2f}x | RTI={r['RTI_24h_med_UI90'][0]:4.2f} | %ID={r['NP_kid_peak_pctID_med_UI90'][0]:4.1f}%")
    return df_dt, df_hm, mc_summary, mc_store_mod0


# =============================================================================
# 3. MODULE 2 (MAIN): EXACT 2^d SHAPLEY EFFECTS FOR DEPENDENT INPUTS + SOBOL
# =============================================================================
def exact_shapley_dependent(model, X_names, sample_marginal_fn, sample_cond_fn, n_outer=1000, n_inner=60, seed=42):
    """
    Exact 2^d-subset Song-Nelson-Staum (2016, SIAM/ASA J. UQ) Shapley Effects:
      phi_i = sum_{S subset -i} [ |S|! (d - |S| - 1)! / d! ] * [ V(S U {i}) - V(S) ]
    where V(S) = Var( E[Y | X_S] ) / Var(Y) = 1 - E[ Var(Y | X_S) ] / Var(Y).
    Handles arbitrary correlated inputs via exact analytical conditional sampler sample_cond_fn!
    Also returns first-order S_i = V({i}) and total-effect S_Ti = 1 - V(-i) for comparison.
    """
    rng = np.random.default_rng(seed)
    d = len(X_names)
    X_ref = sample_marginal_fn(rng, n_outer)
    y_ref = model.predict(X_ref)
    var_y = float(np.var(y_ref, ddof=1))
    assert var_y > 1e-12, "Zero output variance in Shapley computation!"

    # Precompute E[Var(Y | X_S)] for every subset S of {0..d-1}
    # Note: V(empty) = 0, V(full) = 1
    V = {frozenset(): 0.0, frozenset(range(d)): 1.0}
    for k in range(1, d):
        for comb in combinations(range(d), k):
            S = frozenset(comb)
            # For each outer draw x_S, sample n_inner conditional draws of X_{-S} | X_S
            cond_vars = np.empty(n_outer)
            X_cond_all = sample_cond_fn(rng, X_ref, comb, n_inner)  # shape (n_outer, n_inner, d)
            preds = model.predict(X_cond_all.reshape(-1, d)).reshape(n_outer, n_inner)
            # Law of total variance: V(S) = 1 - E[Var(Y|X_S)] / Var(Y)
            e_cond_var = float(np.mean(np.var(preds, axis=1, ddof=1)))
            V[S] = float(np.clip(1.0 - e_cond_var / var_y, 0.0, 1.0))

    fact = [math.factorial(k) for k in range(d + 1)]
    phi = {}
    s1 = {}
    st = {}
    for i in range(d):
        val = 0.0
        others = [j for j in range(d) if j != i]
        for k in range(d):
            w = fact[k] * fact[d - k - 1] / fact[d]
            for comb in combinations(others, k):
                S = frozenset(comb)
                val += w * (V[S | {i}] - V[S])
        phi[X_names[i]] = round(float(val), 4)
        s1[X_names[i]]  = round(float(V[frozenset([i])]), 4)
        st[X_names[i]]  = round(float(1.0 - V[frozenset(others)]), 4)
    return phi, s1, st, sum(phi.values())


def _eval_ode_batch_for_gsa(args):
    (cal_vec, X_mat, regime) = args
    n = len(X_mat)
    y_cmax, y_auc, y_rti, y_gain = np.empty(n), np.empty(n), np.empty(n), np.empty(n)
    m_ref = 4.70
    for i in range(n):
        if regime in ("Burst_0h", "Rapid_NP", "Sustained_PLGA"):
            # Columns: [0: cl_sys, 1: kp_tot, 2: E_endo, 3: f_pay, 4: rate_param (k_leak or t_rel), 5: alpha_ps]
            cl_v, kp_tot, e_v, fpay_v, r_v, al_v = X_mat[i]
            p_i = p2base.get_pbpk_params("mouse", "normal", [float(cl_v), 1.0, cal_vec[2], cal_vec[3]])
            # kp_tot = kp_tis_scale * kp_kid_err -> split cleanly while keeping kp_liver/kp_rest scaled by kp_tis_scale
            # Wait: we pass kp_tis_scale directly in col 1 and let kp_kid_err be part of col 1 (composite renal/tissue Kp)!
            p_i = p2base.get_pbpk_params("mouse", "normal", [float(cl_v), float(kp_tot), cal_vec[2], cal_vec[3]])
            if regime == "Burst_0h":
                r = simulate_pbpk_14state_v6(
                    p_i, "Arch2_Tethered_MB", M_gas_ug_per_uL=m_ref,
                    f_payload_transfer=float(fpay_v), E_endo=float(e_v), alpha_utmd_ps=float(al_v),
                    k_mb_leak=float(r_v), t_half_np_rel_h=0.0, res_to_liver_frac=0.50, n_pts=140
                )
            else:
                r = simulate_pbpk_14state_v6(
                    p_i, "Arch2_Tethered_MB", M_gas_ug_per_uL=m_ref,
                    f_payload_transfer=float(fpay_v), E_endo=float(e_v), alpha_utmd_ps=float(al_v),
                    t_half_np_rel_h=float(r_v), gamma_plasma_leak=1.0, res_to_liver_frac=0.50, n_pts=140
                )
            y_cmax[i], y_auc[i], y_rti[i], y_gain[i] = r["cmax_kid_uM"], r["auc24_kid_uM_h"], r["rti_liv_24h"], 1.0
        else:
            # Arch3b: [0: cl_sys, 1: kp_tis, 2: E_open, 3: t_open_min, 4: t_np_h, 5: t_rel_h, 6: delta_t_min]
            cl_v, kp_v, eop_v, top_v, tnp_v, trel_v, dt_v = X_mat[i]
            p_i = p2base.get_pbpk_params("mouse", "normal", [float(cl_v), float(kp_v), cal_vec[2], cal_vec[3]])
            r_us = simulate_pbpk_14state_v6(
                p_i, "Arch3b_IV_NP_BlankMB", dose_mg_kg=10.0,
                t_half_np_rel_h=float(trel_v), t_half_np_circ_h=float(tnp_v),
                delta_t_us_min=float(dt_v), t_half_open_min=float(top_v),
                E_open_peak=float(eop_v), alpha_utmd_ps=3.0, res_to_liver_frac=0.50, n_pts=140
            )
            r_no = simulate_pbpk_14state_v6(
                p_i, "IV_NP_NoUS", dose_mg_kg=10.0,
                t_half_np_rel_h=float(trel_v), t_half_np_circ_h=float(tnp_v),
                res_to_liver_frac=0.50, n_pts=140
            )
            y_cmax[i] = r_us["cmax_kid_uM"]
            y_auc[i]  = r_us["auc24_kid_uM_h"]
            y_rti[i]  = r_us["rti_liv_24h"]
            y_gain[i] = r_us["auc24_kid_uM_h"] / max(r_no["auc24_kid_uM_h"], 1e-9)
    return y_cmax, y_auc, y_rti, y_gain


def run_stratified_shapley_and_sobol(cal_vec, cov_2x2, mass_c, p_grid, sb_grid, chi_grid):
    print("\n[Module 2] Stratified Dependent-Input Exact Shapley Effects (r_PK = +0.743) & Direct-ODE Sobol Check...")
    # Build empirical marginal of f_pay = f_rupt,mass * eta from cavitation window
    rng0 = np.random.default_rng(112233)
    N_cav = 5000
    p_in = rng0.uniform(0.12, 0.23, N_cav)
    sb_a = rng0.uniform(45.0, 72.0, N_cav)
    chi_a = rng0.uniform(0.08, 0.25, N_cav)
    eta_a = rng0.uniform(0.40, 1.00, N_cav)
    fpay_pool = np.empty(N_cav)
    for i in range(N_cav):
        s0 = max(s for s in sb_grid if s <= sb_a[i]) if sb_a[i] >= sb_grid[0] else sb_grid[0]
        s1 = min(s for s in sb_grid if s >= sb_a[i]) if sb_a[i] <= sb_grid[-1] else sb_grid[-1]
        c0 = max(c for c in chi_grid if c <= chi_a[i]) if chi_a[i] >= chi_grid[0] else chi_grid[0]
        c1 = min(c for c in chi_grid if c >= chi_a[i]) if chi_a[i] <= chi_grid[-1] else chi_grid[-1]
        ws = 0.0 if s1 == s0 else (sb_a[i] - s0) / (s1 - s0)
        wc = 0.0 if c1 == c0 else (chi_a[i] - c0) / (c1 - c0)
        v00 = float(np.interp(p_in[i], p_grid, mass_c[(s0, c0)]))
        v10 = float(np.interp(p_in[i], p_grid, mass_c[(s1, c0)]))
        v01 = float(np.interp(p_in[i], p_grid, mass_c[(s0, c1)]))
        v11 = float(np.interp(p_in[i], p_grid, mass_c[(s1, c1)]))
        fpay_pool[i] = ((1 - ws) * (1 - wc) * v00 + ws * (1 - wc) * v10 + (1 - ws) * wc * v01 + ws * wc * v11) * eta_a[i]

    # Exact bivariate normal parameters for (cl_sys_scale, kp_tis_scale)
    mu0, mu1 = float(cal_vec[0]), float(cal_vec[1])
    sd0 = math.sqrt(float(cov_2x2[0, 0]))
    sd1 = math.sqrt(float(cov_2x2[1, 1]))
    rho01 = float(cov_2x2[0, 1]) / (sd0 * sd1)
    print(f"  Calibrated PK bivariate normal: cl={mu0:.3f}±{sd0:.3f}, kp={mu1:.3f}±{sd1:.3f}, r={rho01:+.3f}")

    def make_bvn_conditional(rng, x_given, given_idx, n_inner):
        """Analytical conditional draw of bivariate normal (0=cl, 1=kp) given the other."""
        if given_idx == 0:
            # Draw kp | cl
            m = mu1 + rho01 * (sd1 / sd0) * (x_given[:, None] - mu0)
            s = sd1 * math.sqrt(1.0 - rho01 ** 2)
            return np.clip(rng.normal(m, s, size=(len(x_given), n_inner)), 0.35, 3.00)
        else:
            # Draw cl | kp
            m = mu0 + rho01 * (sd0 / sd1) * (x_given[:, None] - mu1)
            s = sd0 * math.sqrt(1.0 - rho01 ** 2)
            return np.clip(rng.normal(m, s, size=(len(x_given), n_inner)), 0.20, 1.50)

    n_workers = min(8, os.cpu_count() or 4)
    N_train = 1800
    gsa_results = {}

    # Helper to build marginal & exact conditional sampler for each regime (in transformed feature space!)
    for regime in ["Burst_0h", "Rapid_NP", "Sustained_PLGA", "Arch3b_IV_NP"]:
        if regime in ("Burst_0h", "Rapid_NP", "Sustained_PLGA"):
            if regime == "Burst_0h":
                names = ["Systemic CL (corr PK)", "Tissue Kp (corr PK)", "Endothelial E_endo", "Cavitation f_rupt*eta", "Albumin Leak k_leak", "PS Gain alpha_UTMD"]
                r_lo, r_hi = 0.12, np.log(2.0) / (10.0 / 3600.0)
            elif regime == "Rapid_NP":
                names = ["Systemic CL (corr PK)", "Tissue Kp (corr PK)", "Endothelial E_endo", "Cavitation f_rupt*eta", "NP Release t_1/2,rel", "PS Gain alpha_UTMD"]
                r_lo, r_hi = 5.0 / 60.0, 1.0
            else:
                names = ["Systemic CL (corr PK)", "Tissue Kp (corr PK)", "Endothelial E_endo", "Cavitation f_rupt*eta", "PLGA Release t_1/2,rel", "PS Gain alpha_UTMD"]
                r_lo, r_hi = 2.0, 48.0

            def sample_raw(rng, n):
                bvn = rng.multivariate_normal([mu0, mu1], cov_2x2, size=n)
                c0 = np.clip(bvn[:, 0], 0.20, 1.50)
                c1 = np.clip(bvn[:, 1], 0.35, 3.00)
                c2 = rng.uniform(0.05, 0.50, size=n)
                c3 = rng.choice(fpay_pool, size=n, replace=True)
                c4 = np.exp(rng.uniform(np.log(r_lo), np.log(r_hi), size=n))
                c5 = rng.uniform(0.0, 6.0, size=n)
                return np.column_stack([c0, c1, c2, c3, c4, c5])

            def to_feat(X):
                Z = X.copy()
                Z[:, 4] = np.log10(np.maximum(Z[:, 4], 1e-9))
                return Z

            def sample_feat_marginal(rng, n):
                return to_feat(sample_raw(rng, n))

            def sample_feat_cond(rng, X_ref, S_idx, n_in):
                n_out, d = X_ref.shape
                out = np.empty((n_out, n_in, d))
                # Fill conditioned columns
                for j in S_idx:
                    out[:, :, j] = X_ref[:, j:j+1]
                # Handle correlated pair (0, 1)
                has0, has1 = (0 in S_idx), (1 in S_idx)
                if not has0 and not has1:
                    bvn = rng.multivariate_normal([mu0, mu1], cov_2x2, size=(n_out, n_in))
                    out[:, :, 0] = np.clip(bvn[:, :, 0], 0.20, 1.50)
                    out[:, :, 1] = np.clip(bvn[:, :, 1], 0.35, 3.00)
                elif has0 and not has1:
                    out[:, :, 1] = make_bvn_conditional(rng, X_ref[:, 0], 0, n_in)
                elif has1 and not has0:
                    out[:, :, 0] = make_bvn_conditional(rng, X_ref[:, 1], 1, n_in)
                # Independent columns 2..5
                if 2 not in S_idx: out[:, :, 2] = rng.uniform(0.05, 0.50, size=(n_out, n_in))
                if 3 not in S_idx: out[:, :, 3] = rng.choice(fpay_pool, size=(n_out, n_in), replace=True)
                if 4 not in S_idx: out[:, :, 4] = rng.uniform(np.log10(r_lo), np.log10(r_hi), size=(n_out, n_in))
                if 5 not in S_idx: out[:, :, 5] = rng.uniform(0.0, 6.0, size=(n_out, n_in))
                return out

        else:
            # Arch 3b: 7 factors -> 2^7 = 128 subsets! Still super fast (~2 s)!
            names = ["Systemic CL (corr PK)", "Tissue Kp (corr PK)", "US Extrav. E_open", "Opening t_1/2,open", "NP Circ. t_1/2,NP", "NP Release t_1/2,rel", "US Delay Delta_t"]

            def sample_raw(rng, n):
                bvn = rng.multivariate_normal([mu0, mu1], cov_2x2, size=n)
                c0 = np.clip(bvn[:, 0], 0.20, 1.50)
                c1 = np.clip(bvn[:, 1], 0.35, 3.00)
                c2 = np.exp(rng.uniform(np.log(0.0002), np.log(0.0050), size=n))
                c3 = np.exp(rng.uniform(np.log(5.0), np.log(120.0), size=n))
                c4 = np.exp(rng.uniform(np.log(0.5), np.log(8.0), size=n))
                c5 = np.exp(rng.uniform(np.log(0.5), np.log(24.0), size=n))
                c6 = rng.uniform(-15.0, 60.0, size=n)  # Pre- to post-sonication delay window (-15 to +60 min)
                return np.column_stack([c0, c1, c2, c3, c4, c5, c6])

            def to_feat(X):
                Z = X.copy()
                for j in (2, 3, 4, 5):
                    Z[:, j] = np.log10(np.maximum(Z[:, j], 1e-9))
                return Z

            def sample_feat_marginal(rng, n):
                return to_feat(sample_raw(rng, n))

            def sample_feat_cond(rng, X_ref, S_idx, n_in):
                n_out, d = X_ref.shape
                out = np.empty((n_out, n_in, d))
                for j in S_idx:
                    out[:, :, j] = X_ref[:, j:j+1]
                has0, has1 = (0 in S_idx), (1 in S_idx)
                if not has0 and not has1:
                    bvn = rng.multivariate_normal([mu0, mu1], cov_2x2, size=(n_out, n_in))
                    out[:, :, 0] = np.clip(bvn[:, :, 0], 0.20, 1.50)
                    out[:, :, 1] = np.clip(bvn[:, :, 1], 0.35, 3.00)
                elif has0 and not has1:
                    out[:, :, 1] = make_bvn_conditional(rng, X_ref[:, 0], 0, n_in)
                elif has1 and not has0:
                    out[:, :, 0] = make_bvn_conditional(rng, X_ref[:, 1], 1, n_in)
                if 2 not in S_idx: out[:, :, 2] = rng.uniform(np.log10(0.0002), np.log10(0.0050), size=(n_out, n_in))
                if 3 not in S_idx: out[:, :, 3] = rng.uniform(np.log10(5.0), np.log10(120.0), size=(n_out, n_in))
                if 4 not in S_idx: out[:, :, 4] = rng.uniform(np.log10(0.5), np.log10(8.0), size=(n_out, n_in))
                if 5 not in S_idx: out[:, :, 5] = rng.uniform(np.log10(0.5), np.log10(24.0), size=(n_out, n_in))
                if 6 not in S_idx: out[:, :, 6] = rng.uniform(-15.0, 60.0, size=(n_out, n_in))
                return out

        rng_tr = np.random.default_rng(7700 + len(gsa_results))
        X_raw = sample_raw(rng_tr, N_train)
        chunks = [(cal_vec, X_raw[w*(N_train//n_workers):(N_train if w==n_workers-1 else (w+1)*(N_train//n_workers))], regime) for w in range(n_workers)]
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            res = list(ex.map(_eval_ode_batch_for_gsa, chunks))
        y_cm = np.concatenate([r[0] for r in res])
        y_au = np.concatenate([r[1] for r in res])
        y_rt = np.concatenate([r[2] for r in res])
        y_gn = np.concatenate([r[3] for r in res])
        X_feat = to_feat(X_raw)

        # Select primary endpoint(s) per regime
        if regime == "Arch3b_IV_NP":
            targets = {
                "log10_AUC24": np.log10(np.maximum(y_au, 1e-6)),
                "log10_US_AUC_Gain_vs_IVNP": np.log10(np.maximum(y_gn, 1e-6)),
            }
        else:
            mcrit_10 = 4.70 * (10.0 / np.maximum(y_cm, 1e-9))
            targets = {
                "log10_Mcrit_10uM": np.log10(mcrit_10),
                "log10_AUC24": np.log10(np.maximum(y_au, 1e-6)),
            }

        reg_out = {}
        for tname, y_vec in targets.items():
            pipe = make_pipeline(StandardScaler(), PolynomialFeatures(degree=3), Ridge(alpha=1.0))
            cv_r2 = float(np.mean(cross_val_score(pipe, X_feat, y_vec, cv=KFold(5, shuffle=True, random_state=42), scoring="r2")))
            pipe.fit(X_feat, y_vec)
            phi, s1, st, phi_sum = exact_shapley_dependent(
                pipe, names, sample_feat_marginal, sample_feat_cond, n_outer=900, n_inner=60, seed=990 + len(reg_out)
            )
            reg_out[tname] = {
                "surrogate_5fold_CV_R2": round(cv_r2, 4),
                "shapley_effects": phi,
                "shapley_sum": round(phi_sum, 4),
                "first_order_V_i": s1,
                "total_effect_1_minus_V_neg_i": st,
            }
            print(f"  [{regime} | {tname}] CV R2={cv_r2:.4f} | Sum(phi)={phi_sum:.4f} | Top3 Shapley:",
                  sorted(phi.items(), key=lambda x: -x[1])[:3])
        gsa_results[regime] = reg_out

    # Direct-ODE Jansen-Sobol verification on independent factors (E_endo, f_pay, t_rel, alpha_ps) for Rapid_NP!
    # Holding PK at nominal ensures strict independence for exact Sobol cross-check vs surrogate!
    print("  Running direct-ODE Jansen-Sobol verification (Rapid_NP independent block, N_base=1,024 -> 6,144 ODEs)...")
    rng_sb = np.random.default_rng(554433)
    nb = 1024
    def draw_indep(n):
        return np.column_stack([
            np.full(n, mu0), np.full(n, mu1),
            rng_sb.uniform(0.05, 0.50, n),
            rng_sb.choice(fpay_pool, n, replace=True),
            np.exp(rng_sb.uniform(np.log(5.0/60.0), np.log(1.0), n)),
            rng_sb.uniform(0.0, 6.0, n),
        ])
    A = draw_indep(nb)
    B = draw_indep(nb)
    mats = [A, B]
    indep_idx = [2, 3, 4, 5]
    indep_lbl = ["Endothelial E_endo", "Cavitation f_rupt*eta", "NP Release t_1/2,rel", "PS Gain alpha_UTMD"]
    for j in indep_idx:
        AB = A.copy(); AB[:, j] = B[:, j]
        mats.append(AB)
    X_salt = np.vstack(mats)
    chunks = [(cal_vec, X_salt[w*(len(X_salt)//n_workers):(len(X_salt) if w==n_workers-1 else (w+1)*(len(X_salt)//n_workers))], "Rapid_NP") for w in range(n_workers)]
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        res_s = list(ex.map(_eval_ode_batch_for_gsa, chunks))
    y_all = np.log10(4.70 * 10.0 / np.maximum(np.concatenate([r[0] for r in res_s]), 1e-9))
    fA = y_all[:nb]; fB = y_all[nb:2*nb]
    v_tot = float(np.var(np.concatenate([fA, fB]), ddof=1))
    sobol_verif = {}
    for k, lbl in enumerate(indep_lbl):
        fAB = y_all[(2 + k)*nb:(3 + k)*nb]
        # Jansen (1999) bounded estimators for both S1 and ST (low variance, strictly well-behaved!)
        s1_j = float(1.0 - 0.5 * np.mean((fB - fAB) ** 2) / v_tot)
        st_j = float(0.5 * np.mean((fA - fAB) ** 2) / v_tot)
        sobol_verif[lbl] = {"DirectODE_S1": round(s1_j, 4), "DirectODE_ST": round(st_j, 4), "Interaction_ST_minus_S1": round(st_j - s1_j, 4)}
    print("  Direct-ODE Jansen-Sobol (Rapid_NP indep block):", json.dumps(sobol_verif))
    gsa_results["DirectODE_Sobol_Verification_RapidNP_IndepBlock"] = sobol_verif

    # Save tidy CSV of Shapley Effects
    srows = []
    for reg, tdict in gsa_results.items():
        if reg.startswith("DirectODE"): continue
        for tname, dvals in tdict.items():
            for fname, phi_v in dvals["shapley_effects"].items():
                srows.append({
                    "Regime": reg, "Target": tname, "CV_R2": dvals["surrogate_5fold_CV_R2"],
                    "Factor": fname, "Shapley_Effect": phi_v,
                    "V_singleton": dvals["first_order_V_i"][fname],
                    "Total_1_minus_V_others": dvals["total_effect_1_minus_V_neg_i"][fname],
                })
    pd.DataFrame(srows).to_csv(os.path.join(V6_DIR, "table_v6_stratified_shapley_effects.csv"), index=False)
    return gsa_results


# =============================================================================
# 4. SUPPLEMENTARY S3: ARCH 4 VOLUME-LOADED STOICHIOMETRIC UPPER-BOUND TABLE
# =============================================================================
def compute_supp_s3_volume_loaded(st_v5):
    print("\n[Supp S3] Arch 4 Volume-Loaded Arithmetic Upper-Bound Table (Quercetin Solubility & ADV vs GCH)...")
    r32 = st_v5["Sauter_R32_um"]  # 1.627 um
    r_med = 1.25
    v_125_fL = (4.0 / 3.0) * np.pi * (r_med ** 3)  # 8.181 fL
    sauter_fac = r_med / r32
    # Shell volume for thickness h_um around R0 = 1.25 um: 4/3 pi ((R0+h)^3 - R0^3)
    def shell_vol_fL(h_um):
        return (4.0 / 3.0) * np.pi * ((r_med + h_um) ** 3 - r_med ** 3)

    v_sh_100nm = shell_vol_fL(0.10)  # 2.125 fL (exact spherical shell!)
    v_sh_200nm = shell_vol_fL(0.20)  # 4.599 fL

    # Polydisperse shell-to-gas ratio for thin shell scales as ~3h/R_32 (exact for h<<R):
    # We compute exact polydisperse mean shell volume / mean gas volume on the same 100k log-normal grid!
    q_hi = (np.arange(100000) + 0.5) / 100000.0
    r_hi = np.clip(np.exp(np.log(r_med) + 0.35 * norm.ppf(q_hi)), 0.60, 2.50)
    v_gas_mean = float(np.mean((4.0/3.0) * np.pi * r_hi**3))
    v_sh100_mean = float(np.mean((4.0/3.0) * np.pi * ((r_hi + 0.10)**3 - r_hi**3)))
    v_sh200_mean = float(np.mean((4.0/3.0) * np.pi * ((r_hi + 0.20)**3 - r_hi**3)))

    # Note: 1 mg/mL = 1 ug/uL = 1 fg/fL!
    rows = [
        ("Arch 1: Lipid Monolayer (10 mol% upper bound)", "Surface (R²)", "Bilayer/Monolayer",
         st_v5["capacities_ug_per_uL"]["Monolayer_10mol"], round(1.97, 2), "0.12–0.23 MPa (rupture)",
         "Albumin-sink vulnerable; below 10 uM whole-kidney threshold"),
        ("Arch 2a: Tethered Lipo-MB (1000x100 nm)", "Surface (R²)", "Liposomal bilayer",
         st_v5["capacities_ug_per_uL"]["Lipo_MB"], 5.99, "0.12–0.23 MPa",
         "3.0x monolayer; albumin-sink vulnerable"),
        ("Arch 2b: Tethered PLGA NP-MB (55% RSA / 90.7% HCP)", "Surface (R²)", "Solid PLGA (10 wt% = 120 mg/mL)",
         f"{st_v5['capacities_ug_per_uL']['RSA_55pct_100nm_10wt']} / {st_v5['capacities_ug_per_uL']['HCP_90p7pct_100nm_10wt']}",
         "86.4 / 142.5", "0.12–0.23 MPa",
         "Bounded by surface jamming; sustained PLGA release limits Cmax"),
        ("Arch 4a: Neat Oil-Shell MB (100 nm MCT / Oleic Oil)", "Shell Volume (h=100 nm)", "0.15 mg/mL (Pool 2013; Moghimipour 2022)",
         round(0.15 * (v_sh100_mean / v_gas_mean), 4), round(0.15 * v_sh_100nm, 3), "0.15–0.35 MPa (est.)",
         "SOLUBILITY-LIMITED: 6.2x LOWER than 10 mol% monolayer!"),
        ("Arch 4b: Surfactant-Blend Oil-Shell MB (100 / 200 nm)", "Shell Volume", "5.0 mg/mL (hypothetical cosolvent blend)",
         f"{0.005 * 1000 * (v_sh100_mean / v_gas_mean):.2f} / {5.0 * (v_sh200_mean / v_gas_mean):.2f}",
         f"{5.0*v_sh_100nm:.1f} / {5.0*v_sh_200nm:.1f}", "0.15–0.40 MPa (est.)",
         "Still <= 2.3 ug/uL; stability & oil toxicity constrain cosolvent"),
        ("Arch 4c: Thick Solid-Dispersion PLGA-Shell MB (100 nm)", "Polymer Shell Volume", "10 wt% solid PLGA (120 mg/mL, Anwer 2016)",
         round(120.0 * (v_sh100_mean / v_gas_mean), 2), round(120.0 * v_sh_100nm, 1), "High stiff-shell threshold (>0.5–1.5 MPa)",
         "Breaks R² RSA/HCP ceiling geometrically, but stiff shell & slow PLGA release oppose burst"),
        ("Arch 4d: Perfluorocarbon ADV Nanodroplet (C4F10 / C5F12)", "Liquid PFC Core (R³)", "~0 mg/mL in fluorous PFC core",
         "Core ~0 (shell-limited)", "Shell-limited", "0.8–3.5 MPa (C4F10, Sheeran 2013); 3.2–9.4 MPa (C5F12, Williams 2013)",
         "Polar quercetin insoluble in PFC; ADV thresholds exceed Miller GCH (~0.23–0.40 MPa @ 1 MHz) by 3–40x"),
        ("Arch 3b: Dose-Decoupled IV Stealth-NP + Blank MB/US", "Decoupled (Independent of V_gas)", "10 mg/kg IV (250 ug/mouse)",
         "Decoupled (no gas limit)", "N/A", "0.12–0.23 MPa (blank clinical MB)",
         "Eliminates gas/surface payload bottleneck; governed by E_open, t_open, t_rel, and Delta_t"),
    ]
    df_s3 = pd.DataFrame(rows, columns=[
        "Architecture", "Scaling_Regime", "Matrix_Solubility_Anchor",
        "Gas_Norm_Capacity_ug_per_uL", "Single_1p25um_fg", "Acoustic_Threshold_vs_GCH", "Physical_Bottleneck"
    ])
    df_s3.to_csv(os.path.join(V6_DIR, "table_v6_suppS3_volume_loaded_arithmetic.csv"), index=False)
    print(df_s3[["Architecture", "Gas_Norm_Capacity_ug_per_uL", "Physical_Bottleneck"]].to_string(index=False))
    return df_s3


# =============================================================================
# 5. SUPPLEMENTARY S4: PARAMETER-DECOUPLED RENAL PATHOPHYSIOLOGY STRESS TEST
# =============================================================================
def run_supp_s4_pathophysiology_stress(p_m):
    print("\n[Supp S4] Parameter-Decoupled Renal Pathophysiology Stress Test (NO G_vessel conflation)...")
    # Base tissue unbound fraction reference = 0.05 (nominal)
    scenarios = [
        ("Baseline (Healthy Mouse Reference)",          1.00, 1.00, 0.22, 1.00),
        ("Stress 1: Hyperfiltration-like (Q_kid +20%)", 1.20, 1.00, 0.22, 1.00),
        ("Stress 2: Reduced Perfusion (Q_kid -30%)",    0.70, 1.00, 0.22, 1.00),
        ("Stress 3: Severe Low Perfusion (Q_kid -55%)", 0.45, 1.00, 0.22, 1.00),
        ("Stress 4: Elevated f_u,plasma (1.5x, bidir)", 1.00, 1.50, 0.22, 1.00),
        ("Stress 5: Nephrotic f_u,plasma (2.5x, bidir)",1.00, 2.50, 0.22, 1.00),
        ("Stress 6: Expanded Interstitium (f_int 0.35)",1.00, 1.00, 0.35, 1.00),
        ("Stress 7: Reduced Phase II CL (-40%)",        1.00, 1.00, 0.22, 0.60),
        ("Composite A: Mild/Hyperfiltration Stress",    1.20, 1.00, 0.25, 1.00),
        ("Composite B: Moderate Renal Stress",          0.70, 1.50, 0.30, 0.80),
        ("Composite C: Severe Hypoalb/Low-Perf Stress", 0.45, 2.50, 0.35, 0.60),
    ]
    rows = []
    for slbl, q_sc, fu_sc, fint, cl_sc in scenarios:
        p_s = p_m.copy()
        p_s["q_kid"] = p_m["q_kid"] * q_sc
        p_s["cl_sys_phase2"] = p_m["cl_sys_phase2"] * cl_sc
        p_s["cl_int_hep"] = p_m["cl_int_hep"] * cl_sc
        fu_tis_eff = 0.05 * fu_sc  # Unbound renal tissue fraction scales with f_u,plasma (linearized bound/free)

        # Evaluate Arch 2b Rapid NP (1 h, 4.70 ug/uL = 0.77 mg/kg, alpha=5.0 matching v5.1 Table 3A)
        # AND Arch 3b (10 mg/kg, Delta_t=0, t_rel=6h, t_np=4h, E_open=0.0010, alpha=3.0)
        r2 = simulate_pbpk_14state_v6(p_s, "Arch2_Tethered_MB", M_gas_ug_per_uL=4.70, alpha_utmd_ps=5.0, t_half_np_rel_h=1.0, int_frac=fint, fu_scale=fu_sc)
        r3 = simulate_pbpk_14state_v6(p_s, "Arch3b_IV_NP_BlankMB", dose_mg_kg=10.0, alpha_utmd_ps=3.0, t_half_np_rel_h=6.0, t_half_np_circ_h=4.0,
                                      delta_t_us_min=0.0, t_half_open_min=30.0, E_open_peak=0.0010, int_frac=fint, fu_scale=fu_sc)
        rows.append({
            "Scenario": slbl, "Q_kid_x": q_sc, "fu_x": fu_sc, "f_int": fint, "CL_x": cl_sc,
            "Arch2b_Cmax_tot_uM": r2["cmax_kid_uM"], "Arch2b_Cmax_unb_uM": round(r2["cmax_kid_uM"] * fu_tis_eff, 4),
            "Arch2b_AUC24_tot": r2["auc24_kid_uM_h"], "Arch2b_AUC24_unb": round(r2["auc24_kid_uM_h"] * fu_tis_eff, 4),
            "Arch2b_RTI": r2["rti_liv_24h"],
            "Arch3b_Cmax_tot_uM": r3["cmax_kid_uM"], "Arch3b_Cmax_unb_uM": round(r3["cmax_kid_uM"] * fu_tis_eff, 4),
            "Arch3b_AUC24_tot": r3["auc24_kid_uM_h"], "Arch3b_AUC24_unb": round(r3["auc24_kid_uM_h"] * fu_tis_eff, 4),
            "Arch3b_RTI": r3["rti_liv_24h"],
        })
    df_s4 = pd.DataFrame(rows)
    df_s4.to_csv(os.path.join(V6_DIR, "table_v6_suppS4_renal_pathophysiology_stress.csv"), index=False)
    print(df_s4[["Scenario", "Arch2b_AUC24_tot", "Arch2b_AUC24_unb", "Arch3b_AUC24_tot", "Arch3b_AUC24_unb", "Arch3b_RTI"]].to_string(index=False))
    return df_s4


# =============================================================================
# 6. SUPPLEMENTARY S5: HUMAN ACOUSTIC DERATING + PRF DESTRUCTION-REPLENISHMENT
# =============================================================================
def compute_supp_s5_derating_and_prf():
    print("\n[Supp S5] Human Abdominal Depth Derating + Off-Label DEFINITY Scale + PRF Destruction-Replenishment...")
    # Acoustic attenuation: P_source = P_in_situ * 10^(alpha_dB * d_cm * f_MHz / 20)
    # FDA MI_0.3 = P_source * 10^(-0.3 * d_cm * f_MHz / 20) / sqrt(f_MHz)
    p_target = 0.16  # MPa nominal in-situ operating pressure (P_50,mass well exceeded)
    der_rows = []
    for d_cm, d_lbl in [(0.5, "Mouse (0.5 cm)"), (6.0, "Lean Adult Kidney (6 cm)"),
                        (8.0, "Average Adult Kidney (8 cm)"), (10.0, "Overweight Adult (10 cm)"),
                        (12.0, "Obese Adult Kidney (12 cm)")]:
        for f_mhz in [0.5, 1.0, 1.5]:
            for alpha in [0.50, 0.70]:
                att_db = alpha * d_cm * f_mhz
                p_src = p_target * (10.0 ** (att_db / 20.0))
                p_03 = p_src * (10.0 ** (-0.30 * d_cm * f_mhz / 20.0))
                mi_src = p_src / math.sqrt(f_mhz)
                mi_03  = p_03 / math.sqrt(f_mhz)
                der_rows.append({
                    "Depth_Profile": d_lbl, "Depth_cm": d_cm, "Freq_MHz": f_mhz,
                    "Alpha_dB_cm_MHz": alpha, "Total_Atten_dB": round(att_db, 2),
                    "Req_P_source_MPa": round(p_src, 3), "MI_source": round(mi_src, 3),
                    "MI_0p3_derated": round(mi_03, 3), "Exceeds_Diag_MI_1p9": mi_03 > 1.9,
                })
    df_der = pd.DataFrame(der_rows)
    df_der.to_csv(os.path.join(V6_DIR, "table_v6_suppS5a_human_depth_derating.csv"), index=False)

    # Capillary destruction-replenishment sensitivity: f_refill = min(1, 1 / (PRF * tau_refill))
    # Effective single-transit multi-pulse replenishment efficiency over 180 s sonication
    prf_rows = []
    for tau_s in [0.5, 1.0, 2.0, 3.0, 5.0]:  # tau_refill = L_beam (1-3 mm) / v_cap (0.5-2 mm/s)
        for prf in [0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0]:
            f_ref = min(1.0, 1.0 / (prf * tau_s))
            n_full_replenishes_3min = 180.0 / max(tau_s, 1.0 / prf)
            wasted_pulses_pct = round(100.0 * (1.0 - f_ref), 1)
            prf_rows.append({
                "tau_refill_s": tau_s, "PRF_Hz": prf,
                "Fresh_Bubble_Frac_per_Pulse": round(f_ref, 3),
                "OverDestruction_Pulse_Waste_pct": wasted_pulses_pct,
                "Effective_Full_Refill_Cycles_3min": round(n_full_replenishes_3min, 1),
            })
    df_prf = pd.DataFrame(prf_rows)
    df_prf.to_csv(os.path.join(V6_DIR, "table_v6_suppS5b_prf_destruction_replenishment.csv"), index=False)
    print("  Human depth derating (f=1.0 MHz, alpha=0.50 dB/cm/MHz):")
    print(df_der[(df_der["Freq_MHz"] == 1.0) & (df_der["Alpha_dB_cm_MHz"] == 0.50)][["Depth_Profile", "Total_Atten_dB", "Req_P_source_MPa", "MI_0p3_derated"]].to_string(index=False))
    return df_der, df_prf


# =============================================================================
# 7. 2D DESIGN-TRADEOFF FRONTIER (AUC24 vs RTI across ALL Architectures!)
# =============================================================================
def compute_2d_tradeoff_frontier(p_m, st_v5, mc_v5, mc_arch3b):
    caps = st_v5["capacities_ug_per_uL"]
    r_oral = simulate_pbpk_14state_v6(p_m, "Oral_Free", dose_mg_kg=50.0)
    r_iv10 = simulate_pbpk_14state_v6(p_m, "IV_Free", dose_mg_kg=10.0)
    # Use alpha_utmd_ps=5.0 for Arch 1/2a/2b to match v5.1 Table 3A deterministic benchmarks bit-for-bit!
    r_mono = simulate_pbpk_14state_v6(p_m, "Arch1_Monolayer_MB", M_gas_ug_per_uL=caps["Monolayer_10mol"], alpha_utmd_ps=5.0, t_half_np_rel_h=0.0)
    r_lipo = simulate_pbpk_14state_v6(p_m, "Arch2_Tethered_MB", M_gas_ug_per_uL=caps["Lipo_MB"], alpha_utmd_ps=5.0, t_half_np_rel_h=0.0)
    r_a3a  = simulate_pbpk_14state_v6(p_m, "Arch3_FreeLikeIV_BlankMB", dose_mg_kg=10.0, alpha_utmd_ps=3.0)
    r_np_n = simulate_pbpk_14state_v6(p_m, "IV_NP_NoUS", dose_mg_kg=10.0, t_half_np_rel_h=6.0, t_half_np_circ_h=4.0)
    r_3b_c = simulate_pbpk_14state_v6(p_m, "Arch3b_IV_NP_BlankMB", dose_mg_kg=10.0, alpha_utmd_ps=3.0, t_half_np_rel_h=6.0, t_half_np_circ_h=4.0, E_open_peak=0.0006, t_half_open_min=30.0)
    r_3b_m = simulate_pbpk_14state_v6(p_m, "Arch3b_IV_NP_BlankMB", dose_mg_kg=10.0, alpha_utmd_ps=3.0, t_half_np_rel_h=6.0, t_half_np_circ_h=4.0, E_open_peak=0.0020, t_half_open_min=30.0)
    r_2b_r = simulate_pbpk_14state_v6(p_m, "Arch2_Tethered_MB", M_gas_ug_per_uL=caps["NP_MB_Comparator_50fgRef"], alpha_utmd_ps=5.0, t_half_np_rel_h=1.0)
    r_2b_s = simulate_pbpk_14state_v6(p_m, "Arch2_Tethered_MB", M_gas_ug_per_uL=caps["NP_MB_Comparator_50fgRef"], alpha_utmd_ps=5.0, t_half_np_rel_h=6.0)

    pts = [
        ("Oral_Free (50 mg/kg)",                 50.0,   r_oral["cmax_kid_uM"], r_oral["auc24_kid_uM_h"], r_oral["rti_liv_24h"], "No gas limit"),
        ("IV_Free (10 mg/kg)",                   10.0,   r_iv10["cmax_kid_uM"], r_iv10["auc24_kid_uM_h"], r_iv10["rti_liv_24h"], "No gas limit"),
        ("Arch 1: Monolayer MB (0.03 mg/kg)",     0.03,  r_mono["cmax_kid_uM"], r_mono["auc24_kid_uM_h"], r_mono["rti_liv_24h"], "Preclin 4.09 uL gas (109x Definity)"),
        ("Arch 2a: Lipo-MB (0.09 mg/kg)",         0.09,  r_lipo["cmax_kid_uM"], r_lipo["auc24_kid_uM_h"], r_lipo["rti_liv_24h"], "Preclin 4.09 uL gas (109x Definity)"),
        ("Arch 2b: Rapid NP-MB (0.77 mg/kg)",     0.77,  r_2b_r["cmax_kid_uM"], r_2b_r["auc24_kid_uM_h"], r_2b_r["rti_liv_24h"], "Preclin 4.09 uL gas (32% cov)"),
        ("Arch 2b: Sust PLGA-MB (0.77 mg/kg)",    0.77,  r_2b_s["cmax_kid_uM"], r_2b_s["auc24_kid_uM_h"], r_2b_s["rti_liv_24h"], "Preclin 4.09 uL gas (32% cov)"),
        ("Arch 3a: IV_Free + Blank MB (10)",     10.0,   r_a3a["cmax_kid_uM"],  r_a3a["auc24_kid_uM_h"],  r_a3a["rti_liv_24h"],  "Decoupled blank MB"),
        ("IV_NP No-US Control (10 mg/kg)",       10.0,   r_np_n["cmax_kid_uM"], r_np_n["auc24_kid_uM_h"], r_np_n["rti_liv_24h"], "No ultrasound"),
        ("Arch 3b: IV-NP + MB Cons. (10 mg/kg)", 10.0,   r_3b_c["cmax_kid_uM"], r_3b_c["auc24_kid_uM_h"], r_3b_c["rti_liv_24h"], "Decoupled blank MB (E_open=0.06%/pass)"),
        ("Arch 3b: IV-NP + MB Upper (10 mg/kg)", 10.0,   r_3b_m["cmax_kid_uM"], r_3b_m["auc24_kid_uM_h"], r_3b_m["rti_liv_24h"], "Decoupled blank MB (E_open=0.20%/pass)"),
    ]
    df_tr = pd.DataFrame(pts, columns=["Architecture", "Dose_mg_kg", "Cmax_uM", "AUC24_uM_h", "RTI_24h", "Gas_Feasibility"])
    df_tr.to_csv(os.path.join(V6_DIR, "table_v6_2d_tradeoff_frontier.csv"), index=False)
    return df_tr


def main():
    print("==========================================================================")
    print("Paper 2 v6.0 Converged A+ Upgrade Engine (Arch 3b + Shapley + Supp S3-S5)")
    print("==========================================================================")
    with open(JSON_IN, "r", encoding="utf-8") as f:
        j_in = json.load(f)

    cal = j_in["module6_calibration_chen2005"]["fitted_params"]
    cal_vec = [cal["cl_sys_scale"], cal["kp_tis_scale"], cal["v_conj_scale"], cal["cl_conj_scale"]]
    se = j_in["module6_calibration_chen2005"]["param_se"]
    corr = np.array(j_in["module6_calibration_chen2005"]["param_corr_matrix"])
    cov_2x2 = np.array([
        [se["cl_sys_scale"] ** 2, corr[0, 1] * se["cl_sys_scale"] * se["kp_tis_scale"]],
        [corr[0, 1] * se["cl_sys_scale"] * se["kp_tis_scale"], se["kp_tis_scale"] ** 2],
    ])
    p_m = p2base.get_pbpk_params("mouse", dkd_stage="normal", cal_vec=cal_vec)
    st_v5 = j_in["v5_submission_lock"]["stoichiometry_v5"]
    mc_v5 = j_in["v5_submission_lock"]["coupled_mc_uq_v5"]

    print("\n[0/5] Running v6.0 Unit & Closed-Mass-Balance Tests...")
    utests = run_unit_tests_v6(p_m)
    print("  Unit tests:", utests)

    print("\n[1/5] Loading 4x4 Mass-Weighted Cavitation Grid for Stratified Shapley...")
    mass_c, _, _, p_grid, sb_grid, chi_grid = p2v5.run_cavitation_v5()

    df_dt, df_hm, mc_arch3b, _ = run_arch3b_design_map(p_m, cal_vec, cov_2x2)
    gsa_res = run_stratified_shapley_and_sobol(cal_vec, cov_2x2, mass_c, p_grid, sb_grid, chi_grid)
    df_s3 = compute_supp_s3_volume_loaded(st_v5)
    df_s4 = run_supp_s4_pathophysiology_stress(p_m)
    df_der, df_prf = compute_supp_s5_derating_and_prf()
    df_tr = compute_2d_tradeoff_frontier(p_m, st_v5, mc_v5, mc_arch3b)

    out_json = {
        "generated_at": datetime.datetime.now().isoformat(),
        "unit_tests_v6": utests,
        "arch3b_mc_summary": mc_arch3b,
        "stratified_shapley_and_sobol": gsa_res,
        "tradeoff_frontier_2d": df_tr.to_dict(orient="records"),
        "suppS3_volume_loaded": df_s3.to_dict(orient="records"),
        "suppS4_pathophysiology_stress": df_s4.to_dict(orient="records"),
    }
    with open(JSON_OUT, "w", encoding="utf-8") as fh:
        json.dump(out_json, fh, indent=2)
    print(f"\nSaved complete Paper 2 v6.0 results -> {JSON_OUT}")
    print("\n2D Design-Tradeoff Frontier Summary:")
    print(df_tr.to_string(index=False))


if __name__ == "__main__":
    main()
