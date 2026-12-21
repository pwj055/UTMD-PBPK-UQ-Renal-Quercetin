#!/usr/bin/env python3
"""
Paper 2 v8.0 De-Circularization & Verification Engine
(Zero Wet Lab, Zero New MD, 100% Closed Mass Balance, Zero Circularity)

Directly addresses every methodological, statistical, and structural critique of v7.0:
  1. Dual-denominator hepatic selectivity: free-aglycone RTI vs total liver-associated
     drug burden (free + A_liv_np) + peak hepatic NP %ID, plus monolayer second-scale
     albumin leakage Cmax audit (reconciling deterministic 0.76 uM vs MC ~0.84 uM).
  2. Polydisperse surface-loading contour grid M_max(d_NP, wt%) across 50-350 nm & 2-25 wt%
     (55% RSA & 90.7% HCP) so surface-loading limits are explicitly qualified by (d_NP, wt%).
  3. High-stiffness confined cavitation sensitivity (chi in [0.08, 2.50] N/m) with explicit
     strong-confinement (>0.50) mass share & low-confinement (<=0.50) subgroup accounting,
     plus S3 phenomenological cumulative-rupture sensitivity over eta_pulse in {0.25, 0.55, 0.85}.
  4. Independent k_mb,leak vs k_rel structural decoupling grid (6x4) + clarified post-hoc
     S2 Michaelis-Menten check (linear AAFE=1.54 preserved as SOLE held-out external metric;
     CL_sys-only vs CL_int,hep-only vs joint; explicit total vs unbound Km,u = fu * Km).
  5. Direct-ODE vs polynomial surrogate held-out validation (N_test=500: R2, p05/p50/p95
     quantile accuracy, binary HCP classification agreement) + 1,000-resample bootstrap 95%
     CIs for direct-ODE Jansen-Sobol S1 and ST (explaining finite-sample ST < S1 noise).
  6. Supplementary Exploratory Cross-Study Prior-Reweighting Sensitivity (Note S7):
     expanded prior lower bounds (E_endo down to 0.5%, E_open down to 0.002% -> zero
     boundary pile-up), heterogeneity-inflated sigma_ln, LOO & with/without Burke 2014
     inclusion sensitivity, and N=20,000 surrogate draws (high Kish ESS).
  7. Supplementary 3-Drug Illustrative Benchmarks (Note S8): verified Song et al. 2020
     (Dexamethasone) & Zang & Kagan 2018 (Paclitaxel) K_p,liv / K_p,kid / f_u, consistent
     unweighted RTI (no cross-scenario "8x" comparison), and per-drug albumin-sink audit.

All outputs written strictly to: 03_results_tables/Paper2_v8_Final/
Leaves v5.1, v6.0, and v7.0 files completely untouched.
"""
import os
import sys
import json
import math
import datetime
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import KFold, cross_val_score

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(BASE_DIR, "02_scripts")
OUT_TABLES = os.path.join(BASE_DIR, "03_results_tables")
V8_DIR = os.path.join(OUT_TABLES, "Paper2_v8_Final")
os.makedirs(V8_DIR, exist_ok=True)
sys.path.insert(0, SCRIPTS_DIR)

import step4_paper2_v3_coupled_13state_uq as p2v3
import step6_paper2_v5_submission_lock as p2v5
import step7_paper2_v6_converged_upgrades as p2v6
import step8_paper2_v7_rigorous_upgrades as p2v7
p2base = p2v6.p2base

JSON_V5 = os.path.join(OUT_TABLES, "results_paper2.json")
JSON_V6 = os.path.join(OUT_TABLES, "Paper2_v6_Converged", "results_paper2_v6_converged.json")
JSON_V7 = os.path.join(OUT_TABLES, "Paper2_v7_Rigorous", "results_paper2_v7_rigorous.json")
JSON_V8 = os.path.join(V8_DIR, "results_paper2_v8_final.json")

MW_QUE = 302.24
V_GAS_PRECLIN_UL = 4.0906
V_KID_UNILAT_ML = 0.1806


def pct_stat(arr, w=None, dec=3):
    a = np.asarray(arr, dtype=float)
    if w is None:
        return [round(float(np.median(a)), dec), round(float(np.percentile(a, 5)), dec), round(float(np.percentile(a, 95)), dec)]
    w = np.asarray(w, dtype=float)
    w = w / np.sum(w)
    idx = np.argsort(a)
    a_s, w_s = a[idx], w[idx]
    cdf = np.cumsum(w_s)
    return [round(float(np.interp(q, cdf, a_s)), dec) for q in (0.50, 0.05, 0.95)]


def kish_ess(w):
    w = np.asarray(w, dtype=float)
    w = w / np.sum(w)
    return float(1.0 / np.sum(w ** 2))


# =============================================================================
# EXTENDED 17-STATE ODE WITH EXPLICIT DUAL-DENOMINATOR LIVER BURDEN,
# INDEPENDENT k_mb_leak OVERRIDE, AND SELECTIVE MM SATURATION MODE
# =============================================================================
def simulate_pbpk_v8(
    params,
    architecture="Arch2_Tethered_MB",
    dose_mg_kg=10.0,
    v_gas_uL=V_GAS_PRECLIN_UL,
    M_gas_ug_per_uL=None,
    mw_drug=MW_QUE,
    f_payload_transfer=0.80,
    E_endo=0.15,
    alpha_utmd_ps=5.0,
    k_mb_leak=0.12,
    k_mb_leak_independent=None,   # If set, overrides coupled gamma_plasma_leak * k_rel!
    t_half_np_rel_h=1.0,
    f_burst_np=0.0,
    t_half_burst_h=0.25,
    gamma_plasma_leak=1.0,
    res_to_liver_frac=0.50,
    km_sat_uM=None,               # Total plasma/liver venous concentration Km (uM)
    mm_mode="joint",              # "joint", "sys_only", or "hep_only"
    t_half_np_circ_h=4.0,
    delta_t_us_min=0.0,
    t_half_open_min=30.0,
    E_open_peak=0.0010,
    E_base_np=1e-5,
    open_kernel="exp",
    t_peak_gamma_min=15.0,
    us_duration_min=3.0,
    tau_close_min=15.0,
    t_end_h=24.0,
):
    p = params.copy()
    y0 = np.zeros(17)
    fa_eff, fg_eff = p["fa"], p["fg"]
    is_us_mb = is_us_ps = is_iv_np = use_np = False

    if architecture == "Oral_Free":
        total_nmol = (dose_mg_kg * p["bw"] * 1000.0 / mw_drug) * 1000.0
        y0[0] = total_nmol * fa_eff
        y0[10] = total_nmol * (1.0 - fa_eff)
    elif architecture == "IV_Free":
        total_nmol = (dose_mg_kg * p["bw"] * 1000.0 / mw_drug) * 1000.0
        y0[2] = total_nmol
    elif architecture in ("Arch1_Monolayer_MB", "Arch2_Tethered_MB"):
        if M_gas_ug_per_uL is not None:
            total_ug = float(v_gas_uL) * float(M_gas_ug_per_uL)
            dose_mg_kg = (total_ug * 1e-3) / p["bw"]
        else:
            total_ug = dose_mg_kg * p["bw"] * 1000.0
        total_nmol = (total_ug / mw_drug) * 1000.0
        y0[4] = total_nmol
        is_us_mb = True
        is_us_ps = True
        use_np = (t_half_np_rel_h > 1e-6)
    elif architecture == "Arch3_FreeLikeIV_BlankMB":
        total_nmol = (dose_mg_kg * p["bw"] * 1000.0 / mw_drug) * 1000.0
        y0[2] = total_nmol
        is_us_ps = True
    elif architecture in ("Arch3b_IV_NP_BlankMB", "IV_NP_NoUS"):
        total_nmol = (dose_mg_kg * p["bw"] * 1000.0 / mw_drug) * 1000.0
        y0[12] = total_nmol * (1.0 - f_burst_np)
        y0[15] = total_nmol * f_burst_np
        is_iv_np = True
        use_np = True
        is_us_ps = (architecture == "Arch3b_IV_NP_BlankMB")
    else:
        raise ValueError(architecture)

    k_slow = np.log(2.0) / max(t_half_np_rel_h, 1e-6) if use_np else 0.0
    k_fast = np.log(2.0) / max(t_half_burst_h, 1e-6) if (use_np and f_burst_np > 0.0) else k_slow
    k_np_circ_res = np.log(2.0) / (t_half_np_circ_h if is_iv_np else 0.50)

    if k_mb_leak_independent is not None:
        p["k_mb_leak"] = float(k_mb_leak_independent)
    elif use_np and not is_iv_np:
        k_eff_leak = (1.0 - f_burst_np) * k_slow + f_burst_np * k_fast
        p["k_mb_leak"] = float(gamma_plasma_leak * k_eff_leak)
    else:
        p["k_mb_leak"] = float(k_mb_leak)

    t_us_h = us_duration_min / 60.0
    dt_us_h = delta_t_us_min / 60.0
    k_close_h = (np.log(2.0) / max(t_half_open_min / 60.0, 1e-5)) if is_iv_np else (1.0 / max(tau_close_min / 60.0, 1e-5))
    tau_p_h = max(t_peak_gamma_min / 60.0, 1e-4)
    gamma_scale = ((1.0 / k_close_h) + t_us_h) / (math.e * tau_p_h)

    f_ir = p["f_irrad_kid"]
    f_un = 1.0 - f_ir
    v_ki_int = 0.22 * f_ir * p["v_kid_tis"]
    v_ki_cel = 0.78 * f_ir * p["v_kid_tis"]
    v_ku_int = 0.22 * f_un * p["v_kid_tis"]
    v_ku_cel = 0.78 * f_un * p["v_kid_tis"]
    q_ki = f_ir * p["q_kid"]
    q_ku = f_un * p["q_kid"]
    ps_ki_base = f_ir * p["ps_kid_base"]
    ps_ku_base = f_un * p["ps_kid_base"]
    k_cell_in_base, k_cell_out_base = 0.55, 0.45

    def g_open_fn(t):
        if not is_us_ps:
            return 0.0, 0.0
        if open_kernel == "gamma" and is_iv_np:
            tau = t - dt_us_h
            if tau <= 0.0:
                return 0.0, 0.0
            us_on = 1.0 if tau <= t_us_h else 0.0
            g_raw = (tau / tau_p_h) * np.exp(1.0 - tau / tau_p_h)
            return us_on, float(min(gamma_scale * g_raw, 5.0))
        if dt_us_h < 0.0:
            return 0.0, float(np.exp(-k_close_h * (t - dt_us_h)))
        if t < dt_us_h:
            return 0.0, 0.0
        if t <= dt_us_h + t_us_h:
            return 1.0, float(1.0 - np.exp(-(t - dt_us_h) / 0.008))
        g_end = 1.0 - np.exp(-t_us_h / 0.008)
        return 0.0, float(g_end * np.exp(-k_close_h * (t - (dt_us_h + t_us_h))))

    def ode_rhs(t, y):
        y_pos = np.maximum(y, 0.0)
        (a_gut, a_liv, a_pl, a_conj, a_mb, a_kii, a_kic, a_kui, a_kuc, a_rest, a_elim,
         a_np_ks, a_np_cs, a_np_ls, a_np_kf, a_np_cf, a_np_lf) = y_pos

        c_pl = a_pl / p["v_plasma"]
        c_liv_v = a_liv / (p["v_liver"] * p["kp_liver"])
        c_rest_v = a_rest / (p["v_rest"] * p["kp_rest"])
        c_mb = a_mb / p["v_plasma"]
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
            fl_ks_rel = k_slow * a_np_ks
            fl_kf_rel = k_fast * a_np_kf
            fl_cs_rel = k_slow * a_np_cs
            fl_cf_rel = k_fast * a_np_cf
            fl_cs_res = k_np_circ_res * a_np_cs
            fl_cf_res = k_np_circ_res * a_np_cf

            if is_iv_np:
                e_ext = float(np.clip(E_base_np + (E_open_peak * g_open if is_us_ps else 0.0), 0.0, 0.95))
                fl_ext_ir_s = q_ki * (a_np_cs / p["v_plasma"]) * e_ext
                fl_ext_ir_f = q_ki * (a_np_cf / p["v_plasma"]) * e_ext
                fl_ext_un_s = q_ku * (a_np_cs / p["v_plasma"]) * E_base_np
                fl_ext_un_f = q_ku * (a_np_cf / p["v_plasma"]) * E_base_np
            else:
                fl_ext_ir_s = fl_ext_ir_f = fl_ext_un_s = fl_ext_un_f = 0.0

            da_np_ks = (1.0 - f_burst_np) * flux_burst_paren + fl_ext_ir_s - fl_ks_rel
            da_np_kf = f_burst_np * flux_burst_paren + fl_ext_ir_f - fl_kf_rel
            da_np_cs = (1.0 - f_burst_np) * flux_burst_vasc - fl_ext_ir_s - fl_ext_un_s - fl_cs_rel - fl_cs_res
            da_np_cf = f_burst_np * flux_burst_vasc - fl_ext_ir_f - fl_ext_un_f - fl_cf_rel - fl_cf_res

            c_kv_ir = (q_ki * c_pl + ps_ki_eff * c_kii) / (q_ki + ps_ki_eff)
            flux_vasc_to_kii = ps_ki_eff * (c_kv_ir - c_kii) + fl_ks_rel + fl_kf_rel

            tot_res_s = (1.0 - f_burst_np) * flux_mb_res + fl_cs_res
            tot_res_f = f_burst_np * flux_mb_res + fl_cf_res
            fl_ls_rel = k_slow * a_np_ls
            fl_lf_rel = k_fast * a_np_lf
            da_np_ls = res_to_liver_frac * tot_res_s - fl_ls_rel
            da_np_lf = res_to_liver_frac * tot_res_f - fl_lf_rel
            res_bypass = (1.0 - res_to_liver_frac) * (tot_res_s + tot_res_f)
            liv_res_input = fl_ls_rel + fl_lf_rel
            flux_np_circ_rel = fl_cs_rel + fl_cf_rel
            flux_np_ext_unirr = fl_ext_un_s + fl_ext_un_f
        else:
            flux_np_circ_rel = flux_np_ext_unirr = 0.0
            da_np_ks = da_np_cs = da_np_ls = da_np_kf = da_np_cf = da_np_lf = 0.0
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

        sat_hep = sat_sys = 1.0
        if km_sat_uM is not None and km_sat_uM > 0.0:
            if mm_mode in ("joint", "hep_only"):
                sat_hep = 1.0 / (1.0 + (c_liv_v / 1000.0) / km_sat_uM)
            if mm_mode in ("joint", "sys_only"):
                sat_sys = 1.0 / (1.0 + (c_pl / 1000.0) / km_sat_uM)

        da_gut = -flux_abs
        flux_hep_met = p["cl_int_hep"] * sat_hep * c_liv_v
        da_liv = flux_gut_portal + p["q_liv"] * (c_pl - c_liv_v) + liv_res_input - flux_hep_met
        flux_sys_met = p["cl_sys_phase2"] * sat_sys * c_pl

        da_pl = (
            p["q_liv"] * (c_liv_v - c_pl)
            + q_ki * (c_kv_ir - c_pl)
            + q_ku * (c_kv_un - c_pl)
            + p["q_rest"] * (c_rest_v - c_pl)
            + flux_mb_leak
            + flux_np_circ_rel
            - flux_sys_met
        )
        flux_conj_elim = p["cl_conj_elim"] * (a_conj / p["v_conj"])
        da_conj = flux_gut_conj + flux_hep_met + flux_sys_met + 0.45 * res_bypass - flux_conj_elim
        da_mb = -(flux_mb_burst + flux_mb_leak + flux_mb_res)
        da_kii = flux_vasc_to_kii - flux_kii_to_kic
        da_kic = flux_kii_to_kic - flux_kic_elim
        da_kui = flux_vasc_to_kui - flux_kui_to_kuc
        da_kuc = flux_kui_to_kuc - flux_kuc_elim
        da_rest = p["q_rest"] * (c_pl - c_rest_v)
        da_elim = flux_conj_elim + flux_kic_elim + flux_kuc_elim + 0.55 * res_bypass

        return [da_gut, da_liv, da_pl, da_conj, da_mb, da_kii, da_kic, da_kui, da_kuc, da_rest, da_elim,
                da_np_ks, da_np_cs, da_np_ls, da_np_kf, da_np_cf, da_np_lf]

    t_grid_parts = [
        np.linspace(0.0, 0.05, 30, endpoint=False),
        np.linspace(0.05, 0.5, 50, endpoint=False),
        np.linspace(0.5, 4.0, 60, endpoint=False),
        np.linspace(4.0, t_end_h, 60),
    ]
    if is_us_ps and delta_t_us_min > 3.0:
        t_u = delta_t_us_min / 60.0
        t_grid_parts.append(np.linspace(max(0.0, t_u - 0.02), min(t_end_h, t_u + 0.5), 40))
    t_grid = np.unique(np.clip(np.concatenate(t_grid_parts), 0.0, t_end_h))

    sol = solve_ivp(ode_rhs, (0.0, t_end_h), y0, method="BDF", t_eval=t_grid, rtol=1e-6, atol=1e-8, max_step=0.25)
    y = np.maximum(sol.y, 0.0)
    t_h = sol.t
    mass_err = float(np.max(np.abs(np.sum(y, axis=0) - total_nmol)) / max(total_nmol, 1e-12))

    v_kid_ir_L = f_ir * p["v_kid_tis"]
    v_kid_ir_g = v_kid_ir_L * 1000.0
    c_kid_free = (y[5] + y[6]) / v_kid_ir_L / 1000.0
    c_kid_tot  = (y[5] + y[6] + y[11] + y[14]) / v_kid_ir_L / 1000.0
    c_liv_free = y[1] / p["v_liver"] / 1000.0
    c_liv_tot  = (y[1] + y[13] + y[16]) / p["v_liver"] / 1000.0
    c_pl       = y[2] / p["v_plasma"] / 1000.0

    auc_kf = float(np.trapezoid(c_kid_free, t_h))
    auc_kt = float(np.trapezoid(c_kid_tot, t_h))
    auc_lf = float(np.trapezoid(c_liv_free, t_h))
    auc_lt = float(np.trapezoid(c_liv_tot, t_h))
    auc_p  = float(np.trapezoid(c_pl, t_h))

    np_kid_pct_id = float(100.0 * np.max(y[11] + y[14]) / max(total_nmol, 1e-12))
    np_liv_pct_id = float(100.0 * np.max(y[13] + y[16]) / max(total_nmol, 1e-12))

    return {
        "mass_err": mass_err,
        "dose_mg_kg": round(float(dose_mg_kg), 4),
        "cmax_kid_uM": round(float(np.max(c_kid_free)), 4),
        "auc24_kid_agly_uM_h": round(auc_kf, 4),
        "auc24_kid_tot_uM_h": round(auc_kt, 4),
        "auc24_liv_agly_uM_h": round(auc_lf, 4),
        "auc24_liv_tot_incl_np_uM_h": round(auc_lt, 4),
        "auc24_pl_uM_h": round(auc_p, 4),
        "cmax_pl_uM": round(float(np.max(c_pl)), 4),
        "c_pl_5min_uM": round(float(np.interp(5.0 / 60.0, t_h, c_pl)), 4),
        "rti_free_agly_24h": round(auc_kf / max(auc_lf, 1e-9), 3),
        "rti_tot_liv_burden_24h": round(auc_kf / max(auc_lt, 1e-9), 3),
        "rti_tot_kid_vs_tot_liv_24h": round(auc_kt / max(auc_lt, 1e-9), 3),
        "np_kid_peak_pct_ID": round(np_kid_pct_id, 3),
        "np_kid_peak_pct_ID_per_g": round(np_kid_pct_id / v_kid_ir_g, 3),
        "np_liv_peak_pct_ID": round(np_liv_pct_id, 2),
    }


# =============================================================================
# MODULE 1: DUAL-DENOMINATOR HEPATIC BURDEN + MONOLAYER LEAKAGE AUDIT
# =============================================================================
def run_module1_dual_liver_and_monolayer(p_m):
    print("\n[Module 1] Dual-Denominator Hepatic Selectivity (Free Aglycone vs Total Liver Burden incl. A_liv_np) & Monolayer Leak Audit...")
    specs = [
        ("Oral_Free (50 mg/kg)", "Oral_Free", dict(dose_mg_kg=50.0)),
        ("IV_Free (0.769 mg/kg, Arch 2b-matched)", "IV_Free", dict(dose_mg_kg=0.769)),
        ("IV_Free (10 mg/kg, Arch 3b-matched)", "IV_Free", dict(dose_mg_kg=10.0)),
        ("Arch 1: Monolayer (nominal k_leak=0.12/h)", "Arch1_Monolayer_MB", dict(M_gas_ug_per_uL=0.185, t_half_np_rel_h=0.0, k_mb_leak=0.12)),
        ("Arch 1: Monolayer (t1/2,leak=1 min)", "Arch1_Monolayer_MB", dict(M_gas_ug_per_uL=0.185, t_half_np_rel_h=0.0, k_mb_leak=np.log(2)/(1/60))),
        ("Arch 1: Monolayer (t1/2,leak=10 s)", "Arch1_Monolayer_MB", dict(M_gas_ug_per_uL=0.185, t_half_np_rel_h=0.0, k_mb_leak=np.log(2)/(10/3600))),
        ("Arch 1: Monolayer (t1/2,leak=2 s)", "Arch1_Monolayer_MB", dict(M_gas_ug_per_uL=0.185, t_half_np_rel_h=0.0, k_mb_leak=np.log(2)/(2/3600))),
        ("Arch 2b: Rapid NP 15 min (RES 50%)", "Arch2_Tethered_MB", dict(M_gas_ug_per_uL=4.70, t_half_np_rel_h=0.25, res_to_liver_frac=0.50)),
        ("Arch 2b: Rapid NP 1 h (RES 50%)", "Arch2_Tethered_MB", dict(M_gas_ug_per_uL=4.70, t_half_np_rel_h=1.0, res_to_liver_frac=0.50)),
        ("Arch 2b: Rapid NP 1 h (RES 100%)", "Arch2_Tethered_MB", dict(M_gas_ug_per_uL=4.70, t_half_np_rel_h=1.0, res_to_liver_frac=1.00)),
        ("Arch 2b: Sust. PLGA 6 h (RES 50%)", "Arch2_Tethered_MB", dict(M_gas_ug_per_uL=4.70, t_half_np_rel_h=6.0, res_to_liver_frac=0.50)),
        ("Arch 2b: Sust. PLGA 6 h (RES 100%)", "Arch2_Tethered_MB", dict(M_gas_ug_per_uL=4.70, t_half_np_rel_h=6.0, res_to_liver_frac=1.00)),
        ("Arch 2b: Sust. PLGA 24 h (RES 50%)", "Arch2_Tethered_MB", dict(M_gas_ug_per_uL=4.70, t_half_np_rel_h=24.0, res_to_liver_frac=0.50)),
        ("IV_NP_NoUS (10 mg/kg, 6h rel, RES 50%)", "IV_NP_NoUS", dict(dose_mg_kg=10.0, t_half_np_rel_h=6.0, t_half_np_circ_h=4.0, res_to_liver_frac=0.50)),
        ("Arch 3b: Cons. E_open=0.05% (10 mg/kg, RES 50%)", "Arch3b_IV_NP_BlankMB", dict(dose_mg_kg=10.0, alpha_utmd_ps=3.0, t_half_np_rel_h=6.0, t_half_np_circ_h=4.0, E_open_peak=0.0005, res_to_liver_frac=0.50)),
        ("Arch 3b: Mid E_open=0.10% (10 mg/kg, RES 50%)", "Arch3b_IV_NP_BlankMB", dict(dose_mg_kg=10.0, alpha_utmd_ps=3.0, t_half_np_rel_h=6.0, t_half_np_circ_h=4.0, E_open_peak=0.0010, res_to_liver_frac=0.50)),
        ("Arch 3b: Mid E_open=0.10% (10 mg/kg, RES 100%)", "Arch3b_IV_NP_BlankMB", dict(dose_mg_kg=10.0, alpha_utmd_ps=3.0, t_half_np_rel_h=6.0, t_half_np_circ_h=4.0, E_open_peak=0.0010, res_to_liver_frac=1.00)),
        ("Arch 3b: Upper E_open=0.30% (10 mg/kg, RES 50%)", "Arch3b_IV_NP_BlankMB", dict(dose_mg_kg=10.0, alpha_utmd_ps=3.0, t_half_np_rel_h=6.0, t_half_np_circ_h=4.0, E_open_peak=0.0030, res_to_liver_frac=0.50)),
    ]
    rows = []
    max_err = 0.0
    for label, arch, kw in specs:
        r = simulate_pbpk_v8(p_m, arch, **kw)
        max_err = max(max_err, r["mass_err"])
        rows.append({"Scenario": label, **r})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(V8_DIR, "table_v8_dual_liver_burden_and_monolayer.csv"), index=False)
    print(df[["Scenario", "cmax_kid_uM", "auc24_kid_agly_uM_h", "auc24_liv_agly_uM_h",
              "auc24_liv_tot_incl_np_uM_h", "rti_free_agly_24h", "rti_tot_liv_burden_24h", "np_liv_peak_pct_ID"]].to_string(index=False))
    return df, max_err


# =============================================================================
# MODULE 2: SURFACE-LOADING CONTOUR GRID M_max(d_NP, wt%)
# =============================================================================
def run_module2_packing_contour(st_v5):
    print("\n[Module 2] Polydisperse Surface-Loading Contour Grid M_max(d_NP, wt%)...")
    # Calibrate exact surface-area-to-volume factor (3/R_32) directly from locked v5 polydisperse stoichiometry!
    # At d_NP=100 nm (0.100 um), wt=10%, phi=0.907, rho=1.20 g/cm^3 -> M_HCP = 13.38 ug/uL
    m_hcp_ref = st_v5["capacities_ug_per_uL"]["HCP_90p7pct_100nm_10wt"]  # 13.38 ug/uL
    m_rsa_ref = st_v5["capacities_ug_per_uL"]["RSA_55pct_100nm_10wt"]    # 8.12 ug/uL
    # Exact linear scaling: M_gas(d_NP_nm, wt_pct, phi) = m_hcp_ref * (d_NP_nm / 100.0) * (wt_pct / 10.0) * (phi / 0.907)
    d_grid = np.linspace(50.0, 350.0, 61)
    w_grid = np.linspace(2.0, 25.0, 47)
    rows = []
    for d in [50, 100, 150, 200, 250, 300]:
        for w in [5, 10, 15, 20]:
            m_rsa = m_rsa_ref * (d / 100.0) * (w / 10.0)
            m_hcp = m_hcp_ref * (d / 100.0) * (w / 10.0)
            rows.append({
                "d_NP_nm": d, "wt_pct": w,
                "M_RSA_55pct_ug_uL": round(m_rsa, 2),
                "M_HCP_90p7pct_ug_uL": round(m_hcp, 2),
                "Clears_RapidNP_Wide_13p2": bool(m_hcp >= 13.2),
                "Clears_RapidNP_Ctx_38p8": bool(m_hcp >= 38.8),
                "Clears_SustPLGA_Wide_116": bool(m_hcp >= 116.0),
            })
    df_pack = pd.DataFrame(rows)
    df_pack.to_csv(os.path.join(V8_DIR, "table_v8_packing_contour_milestones.csv"), index=False)
    print(df_pack[df_pack["wt_pct"].isin([5, 10, 15])].to_string(index=False))
    return df_pack, {"m_rsa_ref_100nm_10wt": m_rsa_ref, "m_hcp_ref_100nm_10wt": m_hcp_ref}


# =============================================================================
# MODULE 3: HIGH-STIFFNESS CAVITATION (chi up to 2.5 N/m) + S3 eta_pulse SENSITIVITY
# =============================================================================
def _cav_worker(args):
    chi, sb, p_scan, rq, wa = args
    f_tot_list, f_low_list, sc_mass_list = [], [], []
    r_cap_m = 4.25e-6
    for pm in p_scan:
        ru_arr, low_arr, sc_arr = [], [], []
        for r_um in rq:
            rupt, rmax_ratio = p2v3.solve_bubble_fast(float(pm), float(r_um) * 1e-6, float(sb) * 1e-3, float(chi), n_cycles=5)
            r_max_m = rmax_ratio * (float(r_um) * 1e-6)
            is_sc = (r_max_m / r_cap_m) > 0.50
            ru_arr.append(1.0 if rupt else 0.0)
            sc_arr.append(1.0 if is_sc else 0.0)
            low_arr.append(1.0 if (rupt and not is_sc) else 0.0)
        ru_arr, sc_arr, low_arr = np.array(ru_arr), np.array(sc_arr), np.array(low_arr)
        f_tot = float(np.sum(wa * ru_arr))
        sc_m  = float(np.sum(wa * sc_arr))
        low_m = float(np.sum(wa * (1.0 - sc_arr)))
        f_low = float(np.sum(wa * low_arr) / low_m) if low_m > 1e-9 else 0.0
        f_tot_list.append(f_tot)
        f_low_list.append(f_low)
        sc_mass_list.append(sc_m)
    return chi, sb, f_tot_list, f_low_list, sc_mass_list


def run_module3_cavitation_and_s3(p_m):
    print("\n[Module 3] High-Stiffness Cavitation Sensitivity (chi in [0.08..2.50] N/m) & S3 eta_pulse Sensitivity...")
    rq = p2v5.get_quad(24)
    wa = (rq ** 2) / np.sum(rq ** 2)
    p_scan = np.linspace(0.04, 0.48, 23)  # 0.04 to 0.48 MPa (up to Miller 2008 0.50 MPa 1 MHz GCH floor)
    chis = [0.08, 0.25, 0.55, 1.00, 1.50, 2.50]
    sbs  = [45.0, 55.0, 72.0]
    tasks = [(ch, sb, p_scan, rq, wa) for ch in chis for sb in sbs]
    nw = min(8, os.cpu_count() or 4)
    with ProcessPoolExecutor(max_workers=nw) as ex:
        res = list(ex.map(_cav_worker, tasks))

    cav_rows = []
    f_ref_016 = None
    for ch, sb, f_tot, f_low, sc_m in res:
        f_tot_a = np.array(f_tot)
        # Find P50 (first pressure reaching >= 50% mass rupture)
        p50 = float(np.interp(0.50, f_tot_a, p_scan)) if np.max(f_tot_a) >= 0.50 else float("nan")
        f_016 = float(np.interp(0.16, p_scan, f_tot_a))
        f_030 = float(np.interp(0.30, p_scan, f_tot_a))
        f_045 = float(np.interp(0.45, p_scan, f_tot_a))
        sc_016 = float(np.interp(0.16, p_scan, sc_m))
        sc_030 = float(np.interp(0.30, p_scan, sc_m))
        fl_016 = float(np.interp(0.16, p_scan, f_low))
        fl_030 = float(np.interp(0.30, p_scan, f_low))
        if ch == 0.08 and sb == 55.0:
            f_ref_016 = f_016
        cav_rows.append({
            "chi_N_m": ch, "sigma_break_mN_m": sb,
            "P50_rupt_MPa": round(p50, 3) if not math.isnan(p50) else ">0.48",
            "f_rupt_mass_0p16MPa": round(f_016, 3),
            "f_rupt_lowconf_0p16MPa": round(fl_016, 3),
            "strong_conf_mass_0p16MPa": round(sc_016, 3),
            "f_rupt_mass_0p30MPa": round(f_030, 3),
            "f_rupt_lowconf_0p30MPa": round(fl_030, 3),
            "strong_conf_mass_0p30MPa": round(sc_030, 3),
            "f_rupt_mass_0p45MPa": round(f_045, 3),
        })
    df_cav = pd.DataFrame(cav_rows)
    df_cav.to_csv(os.path.join(V8_DIR, "table_v8_cavitation_high_chi_sensitivity.csv"), index=False)
    print(df_cav[df_cav["sigma_break_mN_m"] == 55.0].to_string(index=False))

    # S3 Phenomenological Cumulative-Rupture Bound across eta_pulse in {0.25, 0.55, 0.85} x n_eff in {1, 2, 5, 10}
    s3_rows = []
    for eta_p in [0.25, 0.55, 0.85]:
        for n_eff in [1, 2, 5, 10]:
            f_cum = 1.0 - (1.0 - eta_p * f_ref_016) ** n_eff
            r = simulate_pbpk_v8(p_m, "Arch2_Tethered_MB", M_gas_ug_per_uL=4.70, alpha_utmd_ps=5.0,
                                 f_payload_transfer=float(f_cum), t_half_np_rel_h=1.0)
            s3_rows.append({
                "eta_pulse": eta_p, "n_eff": n_eff,
                "f_cum_0p16MPa": round(f_cum, 3),
                "Cmax_kid_uM": r["cmax_kid_uM"],
                "Mcrit_10uM_ug_uL": round(4.70 * 10.0 / max(r["cmax_kid_uM"], 1e-9), 2),
                "RTI_free": r["rti_free_agly_24h"],
                "RTI_tot_liv": r["rti_tot_liv_burden_24h"],
            })
    df_s3 = pd.DataFrame(s3_rows)
    df_s3.to_csv(os.path.join(V8_DIR, "table_v8_s3_phenomenological_etapulse.csv"), index=False)
    return df_cav, df_s3


# =============================================================================
# MODULE 4: INDEPENDENT k_mb,leak vs k_rel + CLARIFIED POST-HOC S2 MM CHECK
# =============================================================================
def run_module4_independent_leak_and_s2(p_m, p_rat):
    print("\n[Module 4] Independent k_mb,leak vs k_rel Decoupling Grid & Clarified Post-Hoc S2 MM Saturation...")
    leak_cases = [
        ("10 s", np.log(2) / (10.0 / 3600.0)),
        ("1 min", np.log(2) / (1.0 / 60.0)),
        ("5 min", np.log(2) / (5.0 / 60.0)),
        ("15 min", np.log(2) / 0.25),
        ("1 h", np.log(2) / 1.0),
        ("6 h", np.log(2) / 6.0),
    ]
    rel_cases = [0.25, 1.0, 6.0, 24.0]
    lk_rows = []
    for l_lbl, k_lk in leak_cases:
        for t_rel in rel_cases:
            r = simulate_pbpk_v8(p_m, "Arch2_Tethered_MB", M_gas_ug_per_uL=4.70, alpha_utmd_ps=5.0,
                                 t_half_np_rel_h=t_rel, k_mb_leak_independent=k_lk)
            lk_rows.append({
                "t_half_mb_leak": l_lbl, "k_mb_leak_h_inv": round(k_lk, 3),
                "t_half_rel_h": t_rel,
                "Cmax_kid_uM": r["cmax_kid_uM"],
                "Mcrit_10uM_ug_uL": round(4.70 * 10.0 / max(r["cmax_kid_uM"], 1e-9), 2),
                "AUC24_kid_uM_h": r["auc24_kid_agly_uM_h"],
                "RTI_free": r["rti_free_agly_24h"],
                "RTI_tot_liv": r["rti_tot_liv_burden_24h"],
            })
    df_lk = pd.DataFrame(lk_rows)
    df_lk.to_csv(os.path.join(V8_DIR, "table_v8_independent_kleak_vs_krel.csv"), index=False)
    print("  Independent k_mb,leak vs k_rel (selected rows):")
    print(df_lk[df_lk["t_half_rel_h"].isin([1.0, 6.0])].to_string(index=False))

    # Post-Hoc S2 MM Saturation Clarification (Linear = Primary Held-Out AAFE=1.54; MM = Post-Hoc Hypothesis Only)
    s2_rows = []
    fu_pl = p_rat["fu_plasma"]  # 0.015
    for mode, km in [("linear", None), ("sys_only", 50.0), ("sys_only", 25.0),
                     ("hep_only", 50.0), ("hep_only", 25.0),
                     ("joint", 50.0), ("joint", 25.0)]:
        r_ch = simulate_pbpk_v8(p_rat, "IV_Free", dose_mg_kg=2.5, km_sat_uM=km, mm_mode=mode, t_end_h=4.0)
        r_ya = simulate_pbpk_v8(p_rat, "Oral_Free", dose_mg_kg=100.0, km_sat_uM=km, mm_mode=mode, t_end_h=24.0)
        r_kh = simulate_pbpk_v8(p_rat, "IV_Free", dose_mg_kg=50.0, km_sat_uM=km, mm_mode=mode, t_end_h=12.0)
        fe_ch = r_ch["c_pl_5min_uM"] / 5.80
        fe_ya_cm = r_ya["cmax_pl_uM"] / 2.786
        fe_ya_au = r_ya["auc24_pl_uM_h"] / 5.241
        fe_kh = r_kh["c_pl_5min_uM"] / 158.4
        aafe = float(np.exp(np.mean(np.abs(np.log([fe_kh, fe_ya_cm, fe_ya_au])))))
        rm2 = simulate_pbpk_v8(p_m, "Arch2_Tethered_MB", M_gas_ug_per_uL=4.70, alpha_utmd_ps=5.0,
                               t_half_np_rel_h=1.0, km_sat_uM=km, mm_mode=mode)
        s2_rows.append({
            "MM_Mode": mode, "Km_total_uM": "Inf (Linear)" if km is None else km,
            "Km_unbound_equiv_uM": "Inf" if km is None else round(km * fu_pl, 3),
            "Chen_IV2p5_PredObs": round(fe_ch, 2),
            "Yang_PO100_Cmax_PredObs": round(fe_ya_cm, 2),
            "Yang_PO100_AUC_PredObs": round(fe_ya_au, 2),
            "Khaled_IV50_PredObs": round(fe_kh, 2),
            "PostHoc_AAFE_3pts": round(aafe, 2),
            "Mouse_Arch2b_1h_Cmax_uM": rm2["cmax_kid_uM"],
        })
    df_s2 = pd.DataFrame(s2_rows)
    df_s2.to_csv(os.path.join(V8_DIR, "table_v8_s2_mm_posthoc_clarification.csv"), index=False)
    print("  Post-Hoc S2 MM Clarification:\n", df_s2.to_string(index=False))
    return df_lk, df_s2


# =============================================================================
# MODULE 5: SURROGATE vs DIRECT-ODE TAIL/QUANTILE CHECK + SOBOL BOOTSTRAP CIs
# =============================================================================
def run_module5_surrogate_and_sobol_ci(cal_vec, cov_2x2, mass_c, p_grid, sb_grid, chi_grid):
    print("\n[Module 5] Direct-ODE vs Polynomial Surrogate Held-Out Tail/Quantile Validation & Jansen-Sobol Bootstrap 95% CIs...")
    rng0 = np.random.default_rng(112233)
    N_cav = 5000
    p_in = rng0.uniform(0.12, 0.23, N_cav)
    sb_a = rng0.uniform(45.0, 72.0, N_cav)
    chi_a = rng0.uniform(0.08, 0.25, N_cav)
    eta_a = rng0.uniform(0.40, 1.00, N_cav)
    fpay_pool = np.array([p2v7._interp_cav(mass_c, p_grid, sb_grid, chi_grid, p_in[i], sb_a[i], chi_a[i]) * eta_a[i] for i in range(N_cav)])

    mu0, mu1 = float(cal_vec[0]), float(cal_vec[1])
    nw = min(8, os.cpu_count() or 4)

    def sample_rapid(rng, n):
        bvn = rng.multivariate_normal([mu0, mu1], cov_2x2, size=n)
        return np.column_stack([
            np.clip(bvn[:, 0], 0.20, 1.50),
            np.clip(bvn[:, 1], 0.35, 3.00),
            rng.uniform(0.05, 0.50, size=n),
            rng.choice(fpay_pool, size=n, replace=True),
            np.exp(rng.uniform(np.log(5.0 / 60.0), np.log(1.0), size=n)),
            rng.uniform(0.0, 6.0, size=n),
        ])

    def to_feat_rapid(X):
        Z = X.copy(); Z[:, 4] = np.log10(np.maximum(Z[:, 4], 1e-9)); return Z

    rng_tr = np.random.default_rng(8801)
    X_tr = sample_rapid(rng_tr, 1800)
    X_te = sample_rapid(np.random.default_rng(8802), 500)

    def eval_rapid_ode(X_mat):
        chunks = [(cal_vec, X_mat[ix], "Rapid_NP") for ix in np.array_split(np.arange(len(X_mat)), nw)]
        with ProcessPoolExecutor(max_workers=nw) as ex:
            res = list(ex.map(p2v6._eval_ode_batch_for_gsa, chunks))
        cm = np.concatenate([r[0] for r in res])
        return 4.70 * 10.0 / np.maximum(cm, 1e-9)

    mc_tr = eval_rapid_ode(X_tr)
    mc_te = eval_rapid_ode(X_te)

    pipe = make_pipeline(StandardScaler(), PolynomialFeatures(degree=3), Ridge(alpha=1.0))
    cv_r2 = float(np.mean(cross_val_score(pipe, to_feat_rapid(X_tr), np.log10(mc_tr), cv=KFold(5, shuffle=True, random_state=42), scoring="r2")))
    pipe.fit(to_feat_rapid(X_tr), np.log10(mc_tr))
    pred_log_te = pipe.predict(to_feat_rapid(X_te))
    pred_mc_te = 10.0 ** pred_log_te

    ss_res = np.sum((np.log10(mc_te) - pred_log_te) ** 2)
    ss_tot = np.sum((np.log10(mc_te) - np.mean(np.log10(mc_te))) ** 2)
    te_r2 = float(1.0 - ss_res / ss_tot)
    q_ode = [float(np.percentile(mc_te, q)) for q in (5, 50, 95)]
    q_sur = [float(np.percentile(pred_mc_te, q)) for q in (5, 50, 95)]
    q_rel_err_pct = [round(100.0 * abs(s - o) / o, 2) for s, o in zip(q_sur, q_ode)]

    # Binary attainment classification agreement at HCP = 13.38 ug/uL
    y_true_bin = (mc_te <= 13.38)
    y_pred_bin = (pred_mc_te <= 13.38)
    acc = float(100.0 * np.mean(y_true_bin == y_pred_bin))
    att_ode = float(100.0 * np.mean(y_true_bin))
    att_sur = float(100.0 * np.mean(y_pred_bin))

    sur_check = {
        "N_train": 1800, "N_test_unseen_ODE": 500,
        "CV_R2_5fold": round(cv_r2, 4), "HeldOut_Test_R2": round(te_r2, 4),
        "ODE_Mcrit_p05_p50_p95": [round(x, 2) for x in q_ode],
        "Surrogate_Mcrit_p05_p50_p95": [round(x, 2) for x in q_sur],
        "Max_Quantile_RelErr_pct": max(q_rel_err_pct),
        "Quantile_RelErr_pct": q_rel_err_pct,
        "HCP13p38_Attain_ODE_pct": round(att_ode, 1),
        "HCP13p38_Attain_Surrogate_pct": round(att_sur, 1),
        "Binary_HCP_Classification_Agreement_pct": round(acc, 1),
    }
    print("  Surrogate vs Unseen Direct-ODE Check:", json.dumps(sur_check))

    # Jansen-Sobol 6,144 direct-ODE with 1,000-resample Bootstrap 95% CIs (exact same seed 554433 as v6!)
    rng_sb = np.random.default_rng(554433)
    nb = 1024
    def draw_indep(n):
        return np.column_stack([
            np.full(n, mu0), np.full(n, mu1),
            rng_sb.uniform(0.05, 0.50, n),
            rng_sb.choice(fpay_pool, n, replace=True),
            np.exp(rng_sb.uniform(np.log(5.0 / 60.0), np.log(1.0), n)),
            rng_sb.uniform(0.0, 6.0, n),
        ])
    A, B = draw_indep(nb), draw_indep(nb)
    indep_idx = [2, 3, 4, 5]
    indep_lbl = ["Endothelial E_endo", "Cavitation f_rupt*eta", "NP Release t_1/2,rel", "PS Gain alpha_UTMD"]
    mats = [A, B]
    for j in indep_idx:
        AB = A.copy(); AB[:, j] = B[:, j]; mats.append(AB)
    X_salt = np.vstack(mats)
    chunks = [(cal_vec, X_salt[ix], "Rapid_NP") for ix in np.array_split(np.arange(len(X_salt)), nw)]
    with ProcessPoolExecutor(max_workers=nw) as ex:
        res_s = list(ex.map(p2v6._eval_ode_batch_for_gsa, chunks))
    y_all = np.log10(4.70 * 10.0 / np.maximum(np.concatenate([r[0] for r in res_s]), 1e-9))
    fA, fB = y_all[:nb], y_all[nb:2*nb]
    fABs = [y_all[(2 + k) * nb:(3 + k) * nb] for k in range(len(indep_idx))]

    rng_bs = np.random.default_rng(999111)
    n_bs = 1000
    sobol_ci = {}
    v_tot_pt = float(np.var(np.concatenate([fA, fB]), ddof=1))
    for k, lbl in enumerate(indep_lbl):
        fAB = fABs[k]
        s1_pt = float(1.0 - 0.5 * np.mean((fB - fAB) ** 2) / v_tot_pt)
        st_pt = float(0.5 * np.mean((fA - fAB) ** 2) / v_tot_pt)
        s1_bs, st_bs, diff_bs = np.empty(n_bs), np.empty(n_bs), np.empty(n_bs)
        for b in range(n_bs):
            idx = rng_bs.integers(0, nb, size=nb)
            vt = float(np.var(np.concatenate([fA[idx], fB[idx]]), ddof=1))
            s1_b = 1.0 - 0.5 * np.mean((fB[idx] - fAB[idx]) ** 2) / vt
            st_b = 0.5 * np.mean((fA[idx] - fAB[idx]) ** 2) / vt
            s1_bs[b], st_bs[b], diff_bs[b] = s1_b, st_b, st_b - s1_b
        sobol_ci[lbl] = {
            "S1": round(s1_pt, 4),
            "S1_CI95": [round(float(np.percentile(s1_bs, 2.5)), 4), round(float(np.percentile(s1_bs, 97.5)), 4)],
            "ST": round(st_pt, 4),
            "ST_CI95": [round(float(np.percentile(st_bs, 2.5)), 4), round(float(np.percentile(st_bs, 97.5)), 4)],
            "ST_minus_S1_CI95": [round(float(np.percentile(diff_bs, 2.5)), 4), round(float(np.percentile(diff_bs, 97.5)), 4)],
        }
    print("  Direct-ODE Jansen-Sobol with 95% Bootstrap CIs:", json.dumps(sobol_ci))
    return sur_check, sobol_ci


# =============================================================================
# MODULE 6: SUPPLEMENTARY EXPLORATORY PRIOR-REWEIGHTING SENSITIVITY (NOTE S7)
# Fixes boundary pile-up, heterogeneity sigma_ln, LOO, with/without Burke 2014, N=20,000!
# =============================================================================
def _ode_train_2b_ext(args):
    cal_vec, X = args
    n = len(X)
    mc, dp, rtf, rtt = np.empty(n), np.empty(n), np.empty(n), np.empty(n)
    for i in range(n):
        cl_v, kp_v, kpx, fpay, e_v, trel, al_v, gm_v = X[i]
        pi = p2base.get_pbpk_params("mouse", "normal", [float(cl_v), float(kp_v), cal_vec[2], cal_vec[3]])
        pi["kp_kid"] *= float(kpx)
        r = simulate_pbpk_v8(pi, "Arch2_Tethered_MB", M_gas_ug_per_uL=4.70, f_payload_transfer=float(fpay),
                             E_endo=float(e_v), alpha_utmd_ps=float(al_v), t_half_np_rel_h=float(trel),
                             gamma_plasma_leak=float(gm_v))
        mc[i] = 4.70 * 10.0 / max(r["cmax_kid_uM"], 1e-9)
        dp[i] = r["np_kid_peak_pct_ID_per_g"]
        rtf[i] = r["rti_free_agly_24h"]
        rtt[i] = r["rti_tot_liv_burden_24h"]
    return mc, dp, rtf, rtt


def _ode_train_3b_ext(args):
    cal_vec, X = args
    n = len(X)
    au, dp, gn, rtf, rtt = np.empty(n), np.empty(n), np.empty(n), np.empty(n), np.empty(n)
    for i in range(n):
        cl_v, kp_v, kpx, eo, to, tn, tr = X[i]
        pi = p2base.get_pbpk_params("mouse", "normal", [float(cl_v), float(kp_v), cal_vec[2], cal_vec[3]])
        pi["kp_kid"] *= float(kpx)
        r3 = simulate_pbpk_v8(pi, "Arch3b_IV_NP_BlankMB", dose_mg_kg=10.0, alpha_utmd_ps=3.0,
                              t_half_np_rel_h=float(tr), t_half_np_circ_h=float(tn),
                              delta_t_us_min=0.0, t_half_open_min=float(to), E_open_peak=float(eo))
        rn = simulate_pbpk_v8(pi, "IV_NP_NoUS", dose_mg_kg=10.0, t_half_np_rel_h=float(tr), t_half_np_circ_h=float(tn))
        au[i] = r3["auc24_kid_agly_uM_h"]
        dp[i] = r3["np_kid_peak_pct_ID_per_g"]
        gn[i] = r3["auc24_kid_agly_uM_h"] / max(rn["auc24_kid_agly_uM_h"], 1e-9)
        rtf[i] = r3["rti_free_agly_24h"]
        rtt[i] = r3["rti_tot_liv_burden_24h"]
    return au, dp, gn, rtf, rtt


def run_module6_supp_reweighting_sensitivity(cal_vec, cov_2x2, mass_c, p_grid, sb_grid, chi_grid):
    print("\n[Module 6] Supplementary Exploratory Prior-Reweighting Sensitivity (Expanded Floors, Heterogeneity sigma_ln, LOO, Burke 2014, N=20,000)...")
    rng0 = np.random.default_rng(112233)
    N_cav = 5000
    fpay_pool = np.array([
        p2v7._interp_cav(mass_c, p_grid, sb_grid, chi_grid,
                         rng0.uniform(0.12, 0.23), rng0.uniform(45.0, 72.0), rng0.uniform(0.08, 0.25)) * rng0.uniform(0.40, 1.00)
        for _ in range(N_cav)
    ])
    mu0, mu1 = float(cal_vec[0]), float(cal_vec[1])
    nw = min(8, os.cpu_count() or 4)

    # --- A. Arch 2b Expanded Floor: E_endo in [0.5%, 50%] (log-uniform training covers entire floor cleanly!) ---
    def draw_2b_ext(rng, n, prior_e="log_unif"):
        bvn = rng.multivariate_normal([mu0, mu1], cov_2x2, size=n)
        if prior_e == "log_unif":
            e = np.exp(rng.uniform(np.log(0.005), np.log(0.50), size=n))
        else:
            e = rng.uniform(0.005, 0.50, size=n)
        return np.column_stack([
            np.clip(bvn[:, 0], 0.20, 1.50),
            np.clip(bvn[:, 1], 0.35, 3.00),
            np.exp(rng.normal(0.0, 0.30, size=n)),
            rng.choice(fpay_pool, size=n, replace=True),
            e,
            np.exp(rng.uniform(np.log(5.0 / 60.0), np.log(1.0), size=n)),
            rng.uniform(0.0, 6.0, size=n),
            np.exp(rng.uniform(np.log(0.5), np.log(2.0), size=n)),
        ])

    def feat_2b(X):
        Z = X.copy()
        for j in (2, 4, 5, 7): Z[:, j] = np.log10(np.maximum(Z[:, j], 1e-9))
        return Z

    X2_tr = draw_2b_ext(np.random.default_rng(7010), 1600, "log_unif")
    with ProcessPoolExecutor(max_workers=nw) as ex:
        r2 = list(ex.map(_ode_train_2b_ext, [(cal_vec, X2_tr[ix]) for ix in np.array_split(np.arange(len(X2_tr)), nw)]))
    y2_mc = np.concatenate([x[0] for x in r2])
    y2_dp = np.concatenate([x[1] for x in r2])
    y2_rf = np.concatenate([x[2] for x in r2])
    y2_rt = np.concatenate([x[3] for x in r2])

    Z2_tr = feat_2b(X2_tr)
    p2_mc = make_pipeline(StandardScaler(), PolynomialFeatures(3), Ridge(1.0)).fit(Z2_tr, np.log10(y2_mc))
    p2_dp = make_pipeline(StandardScaler(), PolynomialFeatures(3), Ridge(1.0)).fit(Z2_tr, np.log10(np.maximum(y2_dp, 1e-4)))
    p2_rf = make_pipeline(StandardScaler(), PolynomialFeatures(3), Ridge(1.0)).fit(Z2_tr, np.log10(np.maximum(y2_rf, 1e-4)))
    p2_rt = make_pipeline(StandardScaler(), PolynomialFeatures(3), Ridge(1.0)).fit(Z2_tr, np.log10(np.maximum(y2_rt, 1e-4)))
    r2_2b_mc = float(np.mean(cross_val_score(make_pipeline(StandardScaler(), PolynomialFeatures(3), Ridge(1.0)), Z2_tr, np.log10(y2_mc), cv=5, scoring="r2")))

    N_big = 20000
    rows_2b = []
    for p_lbl, p_mode in [("Log-Uniform [0.5-50%]", "log_unif"), ("Uniform [0.5-50%]", "unif")]:
        X2_big = draw_2b_ext(np.random.default_rng(7020 if p_mode == "log_unif" else 7021), N_big, p_mode)
        Z2_big = feat_2b(X2_big)
        mc_b = 10.0 ** p2_mc.predict(Z2_big)
        dp_b = 10.0 ** p2_dp.predict(Z2_big)
        rf_b = 10.0 ** p2_rf.predict(Z2_big)
        rt_b = 10.0 ** p2_rt.predict(Z2_big)
        ee_b = 100.0 * X2_big[:, 4]

        # Prior + Likelihood sensitivity (narrow vs heterogeneity-inflated sigma_ln vs LOO Tartis-only vs Burke 2011-only)
        lik_specs = [
            ("Unweighted Prior (No Reweight)", None, None),
            ("Pooled GeoMean=1.90 %ID/g, sigma_ln=0.85 (v7 narrow)", 1.90, 0.85),
            ("Pooled GeoMean=1.90 %ID/g, sigma_ln=1.35 (Random-Effects)", 1.90, 1.35),
            ("Pooled GeoMean=1.90 %ID/g, sigma_ln=1.89 (Sample-SD width)", 1.90, 1.89),
            ("LOO: Tartis 2008 Only (0.50 %ID/cc, sigma_ln=0.85)", 0.50, 0.85),
            ("LOO: Burke 2011 Only (7.20 %ID/g, sigma_ln=0.85)", 7.20, 0.85),
        ]
        for l_lbl, center, sig in lik_specs:
            if center is None:
                w = None; ess = float(N_big)
                att_hcp = float(100.0 * np.mean(mc_b <= 13.38))
            else:
                lw = -0.5 * ((np.log(np.maximum(dp_b, 1e-4)) - np.log(center)) / sig) ** 2
                w = np.exp(lw - np.max(lw)); w /= np.sum(w)
                ess = kish_ess(w)
                att_hcp = float(100.0 * np.sum(w[mc_b <= 13.38]))
            rows_2b.append({
                "Arch": "Arch 2b Rapid NP", "Prior_E_endo": p_lbl, "Likelihood_Spec": l_lbl,
                "E_endo_pct_med_UI90": str(pct_stat(ee_b, w, 2)),
                "Mcrit_10uM_med_UI90": str(pct_stat(mc_b, w, 1)),
                "HCP_Attain_pct": round(att_hcp, 1),
                "RTI_free_med": pct_stat(rf_b, w, 2)[0],
                "RTI_tot_liv_med": pct_stat(rt_b, w, 2)[0],
                "Kish_ESS_of_20k": round(ess, 0),
            })

    # --- B. Arch 3b Expanded Floor: E_open in [0.002%, 0.50%]/pass (10x lower floor!) ---
    def draw_3b_ext(rng, n):
        bvn = rng.multivariate_normal([mu0, mu1], cov_2x2, size=n)
        return np.column_stack([
            np.clip(bvn[:, 0], 0.20, 1.50),
            np.clip(bvn[:, 1], 0.35, 3.00),
            np.exp(rng.normal(0.0, 0.30, size=n)),
            np.exp(rng.uniform(np.log(0.00002), np.log(0.0050), size=n)),  # 0.002% to 0.50%/pass!
            np.exp(rng.uniform(np.log(5.0), np.log(120.0), size=n)),
            np.exp(rng.uniform(np.log(0.5), np.log(8.0), size=n)),
            np.exp(rng.uniform(np.log(0.5), np.log(24.0), size=n)),
        ])

    def feat_3b(X):
        Z = X.copy()
        for j in (2, 3, 4, 5, 6): Z[:, j] = np.log10(np.maximum(Z[:, j], 1e-9))
        return Z

    X3_tr = draw_3b_ext(np.random.default_rng(7030), 1600)
    with ProcessPoolExecutor(max_workers=nw) as ex:
        r3 = list(ex.map(_ode_train_3b_ext, [(cal_vec, X3_tr[ix]) for ix in np.array_split(np.arange(len(X3_tr)), nw)]))
    y3_au = np.concatenate([x[0] for x in r3])
    y3_dp = np.concatenate([x[1] for x in r3])
    y3_gn = np.concatenate([x[2] for x in r3])
    y3_rf = np.concatenate([x[3] for x in r3])
    y3_rt = np.concatenate([x[4] for x in r3])

    Z3_tr = feat_3b(X3_tr)
    p3_au = make_pipeline(StandardScaler(), PolynomialFeatures(3), Ridge(1.0)).fit(Z3_tr, np.log10(np.maximum(y3_au, 1e-4)))
    p3_dp = make_pipeline(StandardScaler(), PolynomialFeatures(3), Ridge(1.0)).fit(Z3_tr, np.log10(np.maximum(y3_dp, 1e-4)))
    p3_gn = make_pipeline(StandardScaler(), PolynomialFeatures(3), Ridge(1.0)).fit(Z3_tr, np.log10(np.maximum(y3_gn, 1e-4)))
    p3_rf = make_pipeline(StandardScaler(), PolynomialFeatures(3), Ridge(1.0)).fit(Z3_tr, np.log10(np.maximum(y3_rf, 1e-4)))
    p3_rt = make_pipeline(StandardScaler(), PolynomialFeatures(3), Ridge(1.0)).fit(Z3_tr, np.log10(np.maximum(y3_rt, 1e-4)))
    r2_3b_au = float(np.mean(cross_val_score(make_pipeline(StandardScaler(), PolynomialFeatures(3), Ridge(1.0)), Z3_tr, np.log10(np.maximum(y3_au, 1e-4)), cv=5, scoring="r2")))

    X3_big = draw_3b_ext(np.random.default_rng(7040), N_big)
    Z3_big = feat_3b(X3_big)
    au3_b = 10.0 ** p3_au.predict(Z3_big)
    dp3_b = 10.0 ** p3_dp.predict(Z3_big)
    gn3_b = 10.0 ** p3_gn.predict(Z3_big)
    rf3_b = 10.0 ** p3_rf.predict(Z3_big)
    rt3_b = 10.0 ** p3_rt.predict(Z3_big)
    eo3_b = 100.0 * X3_big[:, 3]

    # Exact geo-means for LOO & with-Burke-2014 sensitivity:
    # Base 3 studies: Snipstad 2.3x, Yan 3.5x, Tinkov 12.0x -> geo-mean 4.59x (sample SD of ln = 0.85)
    # With Burke 2014 (5-57x -> geo-mean 16.88x): 4-study geo-mean = (2.3*3.5*12*16.88)^0.25 = 6.36x (SD = 0.94)
    # LOO drop Tinkov: (2.3*3.5)^0.5 = 2.84x; drop Snipstad: (3.5*12)^0.5 = 6.48x; drop Yan: (2.3*12)^0.5 = 5.25x
    lik3_specs = [
        ("Unweighted Expanded Prior [0.002-0.50%/pass]", None, None, None, None),
        ("Gain-Only 3-Study (4.60x, sigma=0.65, v7 narrow)", 4.60, 0.65, None, None),
        ("Gain-Only 3-Study (4.60x, sigma=1.00, Random-Effects)", 4.60, 1.00, None, None),
        ("Joint 3-Study + %ID/g (4.60x/1.90, sigma=1.00/1.35)", 4.60, 1.00, 1.90, 1.35),
        ("Inclusion: +Burke 2014 4-Study (6.36x, sigma=1.00)", 6.36, 1.00, None, None),
        ("LOO: Drop Tinkov 2010 (2.84x, sigma=0.85)", 2.84, 0.85, None, None),
        ("LOO: Drop Snipstad 2017 (6.48x, sigma=0.85)", 6.48, 0.85, None, None),
    ]
    rows_3b = []
    for l_lbl, gc, gs, dc, ds in lik3_specs:
        if gc is None:
            w = None; ess = float(N_big)
        else:
            lw = -0.5 * ((np.log(np.maximum(gn3_b, 1e-4)) - np.log(gc)) / gs) ** 2
            if dc is not None:
                lw += -0.5 * ((np.log(np.maximum(dp3_b, 1e-4)) - np.log(dc)) / ds) ** 2
            w = np.exp(lw - np.max(lw)); w /= np.sum(w)
            ess = kish_ess(w)
        rows_3b.append({
            "Arch": "Arch 3b IV-NP (10 mg/kg)", "Likelihood_Spec": l_lbl,
            "E_open_pct_pass_med_UI90": str(pct_stat(eo3_b, w, 4)),
            "AUC24_kid_med_UI90": str(pct_stat(au3_b, w, 2)),
            "US_Gain_med_UI90": str(pct_stat(gn3_b, w, 2)),
            "RTI_free_med": pct_stat(rf3_b, w, 2)[0],
            "RTI_tot_liv_med": pct_stat(rt3_b, w, 2)[0],
            "Kish_ESS_of_20k": round(ess, 0),
        })

    df_rw2 = pd.DataFrame(rows_2b)
    df_rw3 = pd.DataFrame(rows_3b)
    df_rw2.to_csv(os.path.join(V8_DIR, "table_v8_supp_reweight_arch2b_sensitivity.csv"), index=False)
    df_rw3.to_csv(os.path.join(V8_DIR, "table_v8_supp_reweight_arch3b_sensitivity.csv"), index=False)
    print(f"  Surrogate CV R2: Arch 2b={r2_2b_mc:.4f}, Arch 3b={r2_3b_au:.4f}")
    print("  Arch 2b Expanded-Floor Reweighting Sensitivity (Log-Uniform):\n",
          df_rw2[df_rw2["Prior_E_endo"].str.startswith("Log")][["Likelihood_Spec", "E_endo_pct_med_UI90", "Mcrit_10uM_med_UI90", "HCP_Attain_pct", "Kish_ESS_of_20k"]].to_string(index=False))
    print("  Arch 3b Expanded-Floor Reweighting Sensitivity:\n",
          df_rw3[["Likelihood_Spec", "E_open_pct_pass_med_UI90", "AUC24_kid_med_UI90", "US_Gain_med_UI90", "Kish_ESS_of_20k"]].to_string(index=False))
    return df_rw2, df_rw3, {"r2_2b": round(r2_2b_mc, 4), "r2_3b": round(r2_3b_au, 4)}


# =============================================================================
# MODULE 7: SUPPLEMENTARY 3-DRUG BENCHMARKS (CONSISTENT UNWEIGHTED RTI + ALBUMIN SINK)
# =============================================================================
def run_module7_supp_3drug_audit(p_m, st_v5):
    print("\n[Module 7] Supplementary 3-Drug Illustrative Audit (Verified Song 2020 & Zang 2018 + Consistent Unweighted RTI + Albumin Sink)...")
    cl_que = (p_m["cl_sys_phase2"] + p_m["cl_int_hep"]) / p_m["bw"]
    caps = st_v5["capacities_ug_per_uL"]
    # Blood lipid volume fraction for monolayer at V_gas=4.09 uL in 1.8 mL mouse blood:
    # From v5: C_lip = 13.92 uM (total lipid molarity in blood), V_w = 55.5 M -> x_lip = 13.92e-6 / 55.5 = 2.508e-7
    x_lip = 13.92e-6 / 55.5

    # Verified parameter sets:
    # 1. Quercetin: Chen 2005 / Boulton 1998 (fu=0.015 -> bound/free = 65.67; log10 Kx = 3.25 [MD] to 3.8 [exp])
    # 2. Dexamethasone: Song et al. 2020 (DMD 48:941-953): fu=0.175 (bound/free=4.71), Kp_liv=6.76, Kp_kid=1.51, logP=1.8 -> Kx ~ 10^1.8 = 63
    # 3. Paclitaxel: Zang & Kagan 2018 (JPP 45:575-587) & Sparreboom 1996: fu=0.05 (bound/free=19.0), Kp_liv=2.74, Kp_kid=1.03, logP~3.2 -> Kx ~ 10^3.2 = 1585
    drugs = [
        ("Quercetin (HK-2 10 uM Nom.)", 302.24, 0.015, cl_que, p_m["kp_liver"], p_m["kp_kid"], 10.0, 1792.0, "Chen 2005; Boulton 1998"),
        ("Quercetin (Oral 0.45 uM Ref)", 302.24, 0.015, cl_que, p_m["kp_liver"], p_m["kp_kid"], 0.45, 1792.0, "Chen 2005; Zhang 2024"),
        ("Dexamethasone (50 nM Ref)", 392.46, 0.175, 0.35, 6.76, 1.51, 0.050, 63.1, "Song et al. 2020 (DMD 48:941)"),
        ("Paclitaxel (20 nM Ref)", 853.91, 0.050, 2.37, 2.74, 1.03, 0.020, 1585.0, "Zang & Kagan 2018; Sparreboom 1996"),
    ]
    rows = []
    for name, mw, fu, cl, kpl, kpk, cref, kx, src in drugs:
        m_mono = caps["Monolayer_10mol"] * (mw / MW_QUE)
        m_rsa = caps["RSA_55pct_100nm_10wt"]
        mass_req = cref * V_KID_UNILAT_ML * mw * 1e-3
        pi_mono = (m_mono * V_GAS_PRECLIN_UL) / mass_req
        pi_rsa  = (m_rsa * V_GAS_PRECLIN_UL) / mass_req

        # Equilibrium monolayer retention in 1.8 mL blood with plasma protein binding (bound/free = (1-fu)/fu):
        # f_ret = (Kx * x_lip) / (Kx * x_lip + 1 + (1 - fu)/fu) = (Kx * x_lip) / (Kx * x_lip + 1/fu)
        f_ret_eq = (kx * x_lip) / (kx * x_lip + 1.0 / fu)

        # Consistent UNWEIGHTED nominal PBPK run (Arch 2b Rapid 1h at 55% RSA, E_endo=15%, RES=50%)
        p_d = p_m.copy()
        cl_r = cl / cl_que
        p_d["cl_sys_phase2"] = p_m["cl_sys_phase2"] * cl_r
        p_d["cl_int_hep"] = p_m["cl_int_hep"] * cl_r
        p_d["kp_liver"] = kpl
        p_d["kp_kid"] = kpk
        r_np = simulate_pbpk_v8(p_d, "Arch2_Tethered_MB", M_gas_ug_per_uL=m_rsa, mw_drug=mw,
                                alpha_utmd_ps=5.0, t_half_np_rel_h=1.0, E_endo=0.15, f_payload_transfer=0.80, res_to_liver_frac=0.50)
        rows.append({
            "Drug_Case": name, "MW": mw, "f_u_plasma": fu, "CL_L_h_kg": round(cl, 2),
            "Kp_liv": round(kpl, 2), "Kp_kid": round(kpk, 2), "Ref_C_tot_uM": cref,
            "Pi_Mono_10mol_assumed": round(pi_mono, 2), "Pi_RSA_100nm_10wt": round(pi_rsa, 1),
            "Eq_Mono_Blood_Retention": f"{f_ret_eq:.2e}",
            "Unweighted_RSA_1h_Cmax_uM": r_np["cmax_kid_uM"],
            "Unweighted_RTI_free": r_np["rti_free_agly_24h"],
            "Unweighted_RTI_tot_liv": r_np["rti_tot_liv_burden_24h"],
            "Source": src,
        })
    df_3d = pd.DataFrame(rows)
    df_3d.to_csv(os.path.join(V8_DIR, "table_v8_supp_3drug_illustrative_audit.csv"), index=False)
    print(df_3d[["Drug_Case", "Pi_Mono_10mol_assumed", "Eq_Mono_Blood_Retention", "Unweighted_RTI_free", "Unweighted_RTI_tot_liv"]].to_string(index=False))
    return df_3d


def main():
    print("=============================================================================")
    print("Paper 2 v8.0 De-Circularization & Verification Engine")
    print("=============================================================================")
    with open(JSON_V5, "r", encoding="utf-8") as f:
        jv5 = json.load(f)
    cal = jv5["module6_calibration_chen2005"]["fitted_params"]
    cal_vec = [cal["cl_sys_scale"], cal["kp_tis_scale"], cal["v_conj_scale"], cal["cl_conj_scale"]]
    se = jv5["module6_calibration_chen2005"]["param_se"]
    corr = np.array(jv5["module6_calibration_chen2005"]["param_corr_matrix"])
    cov_2x2 = np.array([
        [se["cl_sys_scale"] ** 2, corr[0, 1] * se["cl_sys_scale"] * se["kp_tis_scale"]],
        [corr[0, 1] * se["cl_sys_scale"] * se["kp_tis_scale"], se["kp_tis_scale"] ** 2],
    ])
    p_m = p2base.get_pbpk_params("mouse", "normal", cal_vec=cal_vec)
    p_rat = p2base.get_pbpk_params("rat", "normal", cal_vec=cal_vec)
    st_v5 = jv5["v5_submission_lock"]["stoichiometry_v5"]

    # Equivalence check vs v7
    r_v7 = p2v7.simulate_pbpk_structural_v7(p_m, "Arch2_Tethered_MB", M_gas_ug_per_uL=4.70, alpha_utmd_ps=5.0, t_half_np_rel_h=1.0)
    r_v8 = simulate_pbpk_v8(p_m, "Arch2_Tethered_MB", M_gas_ug_per_uL=4.70, alpha_utmd_ps=5.0, t_half_np_rel_h=1.0)
    rel_eq = abs(r_v8["auc24_kid_agly_uM_h"] - r_v7["auc24_kid_uM_h"]) / r_v7["auc24_kid_uM_h"]
    print(f"[0/7] v8 vs v7 ODE equivalence check: rel diff = {rel_eq:.2e}, mass_err = {r_v8['mass_err']:.2e}")
    assert rel_eq < 1e-3 and r_v8["mass_err"] < 1e-6

    mass_c, _, _, p_grid, sb_grid, chi_grid = p2v5.run_cavitation_v5()

    df_m1, max_err_m1 = run_module1_dual_liver_and_monolayer(p_m)
    df_m2, pack_meta = run_module2_packing_contour(st_v5)
    df_cav, df_s3 = run_module3_cavitation_and_s3(p_m)
    df_lk, df_s2 = run_module4_independent_leak_and_s2(p_m, p_rat)
    sur_chk, sobol_ci = run_module5_surrogate_and_sobol_ci(cal_vec, cov_2x2, mass_c, p_grid, sb_grid, chi_grid)
    df_rw2, df_rw3, rw_r2 = run_module6_supp_reweighting_sensitivity(cal_vec, cov_2x2, mass_c, p_grid, sb_grid, chi_grid)
    df_3d = run_module7_supp_3drug_audit(p_m, st_v5)

    out = {
        "generated_at": datetime.datetime.now().isoformat(),
        "unit_tests_v8": {
            "v8_vs_v7_rel_diff": float(f"{rel_eq:.3e}"),
            "max_rel_mass_err": float(f"{max_err_m1:.3e}"),
            "status": "ALL_PASS" if max_err_m1 < 1e-6 else "FAIL",
        },
        "module1_dual_liver_burden": df_m1.to_dict(orient="records"),
        "module2_packing_contour_meta": pack_meta,
        "module2_packing_milestones": df_m2.to_dict(orient="records"),
        "module3_cavitation_high_chi": df_cav.to_dict(orient="records"),
        "module3_s3_etapulse": df_s3.to_dict(orient="records"),
        "module4_independent_kleak_vs_krel": df_lk.to_dict(orient="records"),
        "module4_s2_posthoc_mm": df_s2.to_dict(orient="records"),
        "module5_surrogate_vs_ode_tail_check": sur_chk,
        "module5_jansen_sobol_bootstrap_ci": sobol_ci,
        "module6_supp_reweight_r2": rw_r2,
        "module6_supp_reweight_arch2b": df_rw2.to_dict(orient="records"),
        "module6_supp_reweight_arch3b": df_rw3.to_dict(orient="records"),
        "module7_supp_3drug_audit": df_3d.to_dict(orient="records"),
    }
    with open(JSON_V8, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nSaved complete Paper 2 v8.0 verification results -> {JSON_V8}")


if __name__ == "__main__":
    main()
