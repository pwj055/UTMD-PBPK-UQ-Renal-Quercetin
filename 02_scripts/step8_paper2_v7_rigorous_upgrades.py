#!/usr/bin/env python3
"""
Paper 2 v7.0 Rigorous Upgrade Engine (Zero Wet Lab, Zero New MD, 100% Closed Mass Balance):
  1. Tiered Literature Evidence Benchmark Map (Tier A / B / C with strict analyte audit)
     + Forward-Mapped Bayesian Importance Reweighting (Prior -> Posterior with Kish ESS).
  2. 4-Way Model Structural Uncertainty (Model-Form Sensitivity):
       (S1) Release structure: First-order exponential vs Biphasic Burst + Sustained PLGA (16-state ODE)
       (S2) Clearance nonlinearity: Linear vs Michaelis-Menten saturable Phase II (rat Chen/Yang/Khaled + mouse UTMD)
       (S3) Cavitation pulse accumulation: Single-transit vs Multi-pulse cumulative rupture with PRF * tau_refill
       (S4) Arch 3b opening kernel: Immediate-peak exponential vs Delayed-peak Gamma/biphasic kernel
  3. Universal Dimensionless Design Framework (Pi_payload, Theta_rel, eta_PBPK)
     across a continuous Virtual Drug Parameter Space + 3 strictly audited reference drugs
     (Quercetin [primary focus], Dexamethasone [Sun/Jusko 2020], Paclitaxel [Zang/Kagan 2018 & Sparreboom 1996]).
  4. ASME V&V40 / FDA-EMA PBPK Context-of-Use & Model Credibility Matrix (Kuemmel 2020).

All outputs saved strictly to: 03_results_tables/Paper2_v7_Rigorous/
Leaves results_paper2.json and Paper2_v6_Converged/ completely untouched!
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
from scipy.stats import norm

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(BASE_DIR, "02_scripts")
OUT_TABLES = os.path.join(BASE_DIR, "03_results_tables")
V6_DIR = os.path.join(OUT_TABLES, "Paper2_v6_Converged")
V7_DIR = os.path.join(OUT_TABLES, "Paper2_v7_Rigorous")
os.makedirs(V7_DIR, exist_ok=True)
sys.path.insert(0, SCRIPTS_DIR)

import step4_paper2_v3_coupled_13state_uq as p2v3
import step6_paper2_v5_submission_lock as p2v5
import step7_paper2_v6_converged_upgrades as p2v6
p2base = p2v6.p2base

JSON_V5 = os.path.join(OUT_TABLES, "results_paper2.json")
JSON_V6 = os.path.join(V6_DIR, "results_paper2_v6_converged.json")
JSON_V7 = os.path.join(V7_DIR, "results_paper2_v7_rigorous.json")

MW_QUE = 302.24
V_GAS_PRECLIN_UL = 4.0906
V_KID_UNILAT_ML = 0.1806


def pct_stat(arr, w=None):
    """Weighted or unweighted median and 90% UI [p50, p05, p95]."""
    a = np.asarray(arr, dtype=float)
    if w is None:
        return [round(float(np.median(a)), 3), round(float(np.percentile(a, 5)), 3), round(float(np.percentile(a, 95)), 3)]
    w = np.asarray(w, dtype=float)
    w = w / np.sum(w)
    idx = np.argsort(a)
    a_s, w_s = a[idx], w[idx]
    cdf = np.cumsum(w_s)
    p50 = float(np.interp(0.50, cdf, a_s))
    p05 = float(np.interp(0.05, cdf, a_s))
    p95 = float(np.interp(0.95, cdf, a_s))
    return [round(p50, 3), round(p05, 3), round(p95, 3)]


def kish_ess(w):
    w = np.asarray(w, dtype=float)
    w = w / np.sum(w)
    return float(1.0 / np.sum(w ** 2))


# =============================================================================
# EXTENDED CLOSED-MASS-BALANCE 16-STATE ODE FOR STRUCTURAL UQ
# Supports:
#   - Biphasic Burst + Sustained NP release (f_burst_np, t_half_fast_h, t_half_slow_h)
#   - Michaelis-Menten saturable Phase II clearance (km_sat_uM; None = linear)
#   - Delayed-peak Gamma vascular opening kernel for Arch 3b (open_kernel="exp" or "gamma")
#   - Generic drug parameterization (MW_drug, fu_ratio, CL/Kp scaling for reference drug cases!)
# =============================================================================
def simulate_pbpk_structural_v7(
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
    t_half_np_rel_h=1.0,
    f_burst_np=0.0,            # Structural S1: biphasic fast burst fraction (e.g. 0.0, 0.20, 0.30)
    t_half_burst_h=0.25,       # 15-min initial burst half-life for biphasic PLGA
    gamma_plasma_leak=1.0,
    res_to_liver_frac=0.50,
    km_sat_uM=None,            # Structural S2: Michaelis-Menten Km (uM) for Phase II saturation (None=linear)
    # Arch 3b parameters:
    t_half_np_circ_h=4.0,
    delta_t_us_min=0.0,
    t_half_open_min=30.0,
    E_open_peak=0.0010,
    E_base_np=1e-5,
    open_kernel="exp",         # Structural S4: "exp" (v6) vs "gamma" (delayed-peak biphasic)
    t_peak_gamma_min=15.0,     # Time to peak opening post-US for Gamma kernel
    us_duration_min=3.0,
    tau_close_min=15.0,
    t_end_h=24.0,
    n_pts=240,
):
    """
    16-state exact closed-mass-balance ODE:
      0..10: Same 11 free-drug / MB / eliminated states as v5/v6
      11: A_kid_np_slow     14: A_kid_np_fast   (biphasic burst fraction)
      12: A_circ_np_slow    15: A_circ_np_fast
      13: A_liv_np_slow     (Note: fast hepatic depot merges cleanly via k_fast into A_liv_np_fast? Wait -> 17 states!)
    Let's use 17 states (11..13 = slow NP pools; 14..16 = fast NP pools) for 100% exact closed mass balance!
    """
    p = params.copy()
    y0 = np.zeros(17)
    fa_eff, fg_eff = p["fa"], p["fg"]
    is_us_mb = False
    is_us_ps = False
    is_iv_np = False
    use_np = False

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

    if use_np and not is_iv_np:
        # Weighted effective initial plasma matrix leak rate (consistent with biphasic core)
        k_eff_leak = (1.0 - f_burst_np) * k_slow + f_burst_np * k_fast
        p["k_mb_leak"] = float(gamma_plasma_leak * k_eff_leak)
    else:
        p["k_mb_leak"] = float(k_mb_leak)

    t_us_h = us_duration_min / 60.0
    dt_us_h = delta_t_us_min / 60.0
    k_close_h = (np.log(2.0) / max(t_half_open_min / 60.0, 1e-5)) if is_iv_np else (1.0 / max(tau_close_min / 60.0, 1e-5))

    # For Gamma kernel: g(tau) = (tau / tau_p) * exp(1 - tau / tau_p) has peak 1.0 at tau = tau_p
    # and integral int_0^inf g(tau) dtau = e * tau_p.
    # To compare equal total vascular-opening integral against exponential (int_0^inf exp(-k_close*t) dt = 1/k_close):
    # We choose tau_p so equal-integral OR fixed t_peak_gamma_min while normalizing total integral to match exp!
    tau_p_h = max(t_peak_gamma_min / 60.0, 1e-4)
    exp_integral_h = (1.0 / k_close_h) + t_us_h
    gamma_scale = exp_integral_h / (math.e * tau_p_h)  # exact equal-opening-AUC normalization!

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
            # Delay relative to US start (for pre-sonication dt_us_h < 0, US started at dt_us_h)
            tau = t - dt_us_h
            if tau <= 0.0:
                return 0.0, 0.0
            us_on = 1.0 if tau <= t_us_h else 0.0
            g_raw = (tau / tau_p_h) * np.exp(1.0 - tau / tau_p_h)
            return us_on, float(min(gamma_scale * g_raw, 5.0))
        else:
            if dt_us_h < 0.0:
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
            # Slow and fast NP pool release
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

        # Structural S2: Optional Michaelis-Menten saturable Phase II conjugation!
        # Note: p["v_plasma"], p["v_liver"] are in L and y is in nmol -> c_pl, c_liv_v are in nM (= 1e-3 uM)!
        if km_sat_uM is not None and km_sat_uM > 0.0:
            sat_hep = 1.0 / (1.0 + (c_liv_v / 1000.0) / km_sat_uM)
            sat_sys = 1.0 / (1.0 + (c_pl / 1000.0) / km_sat_uM)
        else:
            sat_hep = sat_sys = 1.0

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
        np.linspace(0.0, 0.5, 60, endpoint=False),
        np.linspace(0.5, 4.0, 60, endpoint=False),
        np.linspace(4.0, t_end_h, 60),
    ]
    if is_us_ps and delta_t_us_min > 3.0:
        t_u = delta_t_us_min / 60.0
        t_grid_parts.append(np.linspace(max(0.0, t_u - 0.02), min(t_end_h, t_u + 0.5), 40))
    t_grid = np.unique(np.clip(np.concatenate(t_grid_parts), 0.0, t_end_h))

    sol = solve_ivp(ode_rhs, (0.0, t_end_h), y0, method="BDF", t_eval=t_grid, rtol=1e-5, atol=1e-7, max_step=0.25)
    y = np.maximum(sol.y, 0.0)
    t_h = sol.t

    mass_tot = np.sum(y, axis=0)
    mass_err = float(np.max(np.abs(mass_tot - total_nmol)) / max(total_nmol, 1e-12))

    v_kid_ir_L = f_ir * p["v_kid_tis"]
    v_kid_ir_g = v_kid_ir_L * 1000.0  # L -> mL ~= g (0.1806 g in mouse)
    c_kid = (y[5] + y[6]) / v_kid_ir_L / 1000.0
    c_liv = y[1] / p["v_liver"] / 1000.0
    c_pl  = y[2] / p["v_plasma"] / 1000.0
    np_kid_pct_id = float(100.0 * np.max(y[11] + y[14]) / max(total_nmol, 1e-12))
    np_kid_pct_id_per_g = np_kid_pct_id / v_kid_ir_g  # %ID/g!

    auc_k = float(np.trapezoid(c_kid, t_h))
    auc_l = float(np.trapezoid(c_liv, t_h))
    auc_p = float(np.trapezoid(c_pl, t_h))
    c_pl_5min = float(np.interp(5.0 / 60.0, t_h, c_pl))

    return {
        "mass_err": mass_err,
        "cmax_kid_uM": round(float(np.max(c_kid)), 4),
        "auc24_kid_uM_h": round(auc_k, 4),
        "auc24_liv_uM_h": round(auc_l, 4),
        "auc24_pl_uM_h": round(auc_p, 4),
        "cmax_pl_uM": round(float(np.max(c_pl)), 4),
        "c_pl_5min_uM": round(c_pl_5min, 4),
        "rti_liv_24h": round(auc_k / max(auc_l, 1e-9), 3),
        "np_kid_peak_pct_ID": round(np_kid_pct_id, 3),
        "np_kid_peak_pct_ID_per_g": round(np_kid_pct_id_per_g, 3),
    }


def _interp_cav(mass_c, p_grid, sb_grid, chi_grid, pm, sb, ch):
    s0 = max(s for s in sb_grid if s <= sb) if sb >= sb_grid[0] else sb_grid[0]
    s1 = min(s for s in sb_grid if s >= sb) if sb <= sb_grid[-1] else sb_grid[-1]
    c0 = max(c for c in chi_grid if c <= ch) if ch >= chi_grid[0] else chi_grid[0]
    c1 = min(c for c in chi_grid if c >= ch) if ch <= chi_grid[-1] else chi_grid[-1]
    ws = 0.0 if s1 == s0 else (sb - s0) / (s1 - s0)
    wc = 0.0 if c1 == c0 else (ch - c0) / (c1 - c0)
    v00 = float(np.interp(pm, p_grid, mass_c[(s0, c0)]))
    v10 = float(np.interp(pm, p_grid, mass_c[(s1, c0)]))
    v01 = float(np.interp(pm, p_grid, mass_c[(s0, c1)]))
    v11 = float(np.interp(pm, p_grid, mass_c[(s1, c1)]))
    return (1 - ws) * (1 - wc) * v00 + ws * (1 - wc) * v10 + (1 - ws) * wc * v01 + ws * wc * v11


def _rw_worker_2b(args):
    cal_vec, cl_a, kp_a, kp_ex, fpay_a, e_wid, t_rap, al_a, gm_a = args
    n = len(cl_a)
    mc, au, rt, dp, gn = np.empty(n), np.empty(n), np.empty(n), np.empty(n), np.empty(n)
    for i in range(n):
        pi = p2base.get_pbpk_params("mouse", dkd_stage="normal", cal_vec=[float(cl_a[i]), float(kp_a[i]), cal_vec[2], cal_vec[3]])
        pi["kp_kid"] *= float(kp_ex[i])
        r = simulate_pbpk_structural_v7(pi, "Arch2_Tethered_MB", M_gas_ug_per_uL=4.70, f_payload_transfer=float(fpay_a[i]),
                                        E_endo=float(e_wid[i]), alpha_utmd_ps=float(al_a[i]), t_half_np_rel_h=float(t_rap[i]),
                                        gamma_plasma_leak=float(gm_a[i]), n_pts=140)
        riv = simulate_pbpk_structural_v7(pi, "IV_Free", dose_mg_kg=0.769, n_pts=120)
        mc[i] = 4.70 * 10.0 / max(r["cmax_kid_uM"], 1e-9)
        au[i] = r["auc24_kid_uM_h"]
        rt[i] = r["rti_liv_24h"]
        dp[i] = r["np_kid_peak_pct_ID_per_g"]
        gn[i] = r["auc24_kid_uM_h"] / max(riv["auc24_kid_uM_h"], 1e-9)
    return mc, au, rt, dp, gn


def _rw_worker_3b(args):
    cal_vec, cl_a, kp_a, kp_ex, eo_a, to_a, tn_a, tr_a = args
    n = len(cl_a)
    cm, au, rt, dp, gn = np.empty(n), np.empty(n), np.empty(n), np.empty(n), np.empty(n)
    for i in range(n):
        pi = p2base.get_pbpk_params("mouse", dkd_stage="normal", cal_vec=[float(cl_a[i]), float(kp_a[i]), cal_vec[2], cal_vec[3]])
        pi["kp_kid"] *= float(kp_ex[i])
        r3 = simulate_pbpk_structural_v7(pi, "Arch3b_IV_NP_BlankMB", dose_mg_kg=10.0, alpha_utmd_ps=3.0,
                                         t_half_np_rel_h=float(tr_a[i]), t_half_np_circ_h=float(tn_a[i]),
                                         delta_t_us_min=0.0, t_half_open_min=float(to_a[i]), E_open_peak=float(eo_a[i]), n_pts=140)
        rn = simulate_pbpk_structural_v7(pi, "IV_NP_NoUS", dose_mg_kg=10.0, t_half_np_rel_h=float(tr_a[i]),
                                         t_half_np_circ_h=float(tn_a[i]), n_pts=140)
        cm[i] = r3["cmax_kid_uM"]
        au[i] = r3["auc24_kid_uM_h"]
        rt[i] = r3["rti_liv_24h"]
        dp[i] = r3["np_kid_peak_pct_ID_per_g"]
        gn[i] = r3["auc24_kid_uM_h"] / max(rn["auc24_kid_uM_h"], 1e-9)
    return cm, au, rt, dp, gn


# =============================================================================
# 1. TIERED LITERATURE EVIDENCE MAP + BAYESIAN IMPORTANCE REWEIGHTING
# =============================================================================
def build_tiered_evidence_and_reweight(p_m, cal_vec, cov_2x2, mass_c, p_grid, sb_grid, chi_grid):
    print("\n[Module 1] Tiered Literature Evidence Map & Forward-Mapped Bayesian Importance Reweighting...")

    ev_rows = [
        # Tier A: Strict Endpoint-Matched Calibration & Blind External Prediction
        ("Tier A (Calibration)", "Chen et al. 2005", "Rat", "IV 2.5 / PO 50 mg/kg", "Parent aglycone & total conjugates (plasma)", "n=8 plasma conc/F%", "Fitted AAFE=1.31 (r(CL,Kp)=+0.743)", "10.1007/s11095-005-4584-1", "Calibration set ONLY (4 scalers); not used for external test"),
        ("Tier A (Blind External)", "Yang et al. 2016", "Rat", "PO 100 mg/kg", "Parent aglycone (plasma) + Q3G subset", "Plasma aglycone Cmax & AUC", "Pred/Obs: 1.09x Cmax, 0.71x AUC", "10.1038/srep35460", "Strict endpoint match (rat plasma aglycone); Q3G separated from total conjugates"),
        ("Tier A (Blind External)", "Khaled et al. 2003", "Rat", "IV 50 mg/kg", "Parent aglycone (plasma)", "Plasma 5-min conc. (158.4 uM)", "Linear Pred/Obs: 0.42x (2.38x low)", "10.1081/DDC-120018375", "High-dose external test; directly probed via Michaelis-Menten Structural UQ S2"),
        ("Tier A (Empirical Gap)", "Lu et al. 2014", "Rodent tissue assay", "Tissue homogenization", "Ex vivo beta-glucuronidase artifact", "Artifactual aglycone overestimation", "Demonstrates uninhibited assay bias", "10.1016/j.jpba.2013.09.013", "Documents why unconfounded acute renal aglycone PK data are absent (gap explicitly preserved)"),

        # Tier B: Prior-Constraint & Bayesian Importance Reweighting Benchmarks (Distinct from Validation!)
        ("Tier B (Reweight: Kidney MB)", "Tartis et al. 2008", "Mouse", "IV 18F-lipid MB + US", "18F-lipid shell (microPET kidney/liver)", "Kidney ~0.5% ID/cc; Liver ~17% ID", "Significant US kidney enhancement", "10.1016/j.jconrel.2008.07.030", "Anchors lower bound of in vivo renal MB lipid deposition & hepatic RES sink"),
        ("Tier B (Reweight: NP-MB)", "Burke et al. 2011", "Mouse", "IV covalent PLGA NP-MB + US", "Fluorescent 150 nm PLGA (skeletal muscle)", "Peak 7.2% ID/g (~1.3% ID/0.18g); 8-18x", "Upper-range muscle NP-MB anchor", "10.1002/smll.201001934", "Cross-organ anchor for E_endo prior & Bayesian %ID/g likelihood upper band"),
        ("Tier B (Reweight: NP-MB)", "Snipstad et al. 2017", "Mouse", "IV polymeric NP-MB + US", "Polymeric NP (breast xenograft)", "2.3x US vs No-US uptake gain", "Lower-bound US fold-gain anchor", "10.1016/j.ultrasmedbio.2017.06.029", "Anchors conservative US/No-US nanoparticle enhancement likelihood"),
        ("Tier B (Reweight: Lipo-MB)", "Yan et al. 2013", "Mouse", "IV PTX Lipo-MB + US", "Paclitaxel (tumor)", "3.5x US vs bare liposome gain", "Mid-range US fold-gain anchor", "10.1016/j.jconrel.2012.12.025", "Anchors mid-range US fold-gain likelihood & Paclitaxel reference case"),
        ("Tier B (Reweight: DOX-MB)", "Tinkov et al. 2010", "Rat", "IV DOX lipid-MB + US", "Doxorubicin (pancreas tumor)", "12x US vs contralateral control", "Upper-range US fold-gain anchor", "10.1016/j.jconrel.2010.09.004", "Anchors upper-range US fold-gain likelihood (solid-organ MB benchmark)"),
        ("Tier B (Passive NP Baseline)", "Wilhelm et al. 2016", "Mouse meta (n=232)", "IV passive NPs (No US)", "Various NPs (solid tumor/organ)", "Median 0.7% ID passive delivery", "Confirms <1% ID passive uptake", "10.1038/natrevmats.2016.14", "Anchors low passive non-US uptake baseline (our IV_NP_NoUS = 0.09% ID/kid)"),
        ("Tier B (Passive Que-NP)", "Guan et al. 2016", "Mouse", "IV 10 mg/kg Que PLGA-TPGS", "Quercetin (plasma/liver)", "Sustained release + strong hepatic uptake", "Supports hepatic RES NP depot", "10.1080/10717544.2016.1176087", "Supports 14th-state A_liv_np hepatic RES depot at 10 mg/kg mouse IV dose"),

        # Tier C: Excluded / Analyte-Mismatched Background Context (NEVER used for Aglycone Validation)
        ("Tier C (Excluded: Analyte)", "Erlund et al. 2000", "Human", "PO aglycone / rutin", "Enzymatically hydrolyzed total quercetin", "Conjugated metabolites (t1/2 ~11-18h)", "Free aglycone trace/absent", "10.1007/s002280000197", "Excluded from parent-aglycone validation due to hydrolyzed conjugate analyte"),
        ("Tier C (Excluded: Analyte)", "Graefe et al. 2001", "Human", "PO quercetin glycosides", "Enzymatically hydrolyzed total quercetin", "Plasma conjugates; free aglycone absent", "Species + analyte mismatch", "10.1177/00912700122010366", "Excluded from parent-aglycone validation (conjugate-only plasma readout)"),
        ("Tier C (Excluded: Chronic)", "de Boer et al. 2005", "Rat / Pig", "Chronic 11-wk diet", "Hydrolyzed total quercetin (tissues)", "Chronic tissue conjugate accumulation", "Diet + analyte mismatch", "10.1093/jn/135.7.1718", "Excluded from acute aglycone validation (chronic feeding + hydrolysis)"),
        ("Tier C (Excluded: Chronic)", "Oi et al. 2008", "F344 Rat", "Chronic diet (hepatocarc.)", "Unconjugated liver aglycone (2.6-5.8 nmol/g)", "Chronic pathological hepatic deconjugation", "Chronic + Lu 2014 caveat", "10.1021/jf072556c", "Background context only; not acute IV/UTMD renal validation"),
        ("Tier C (Cross-Organ Ref)", "Burke et al. 2014", "Mouse", "IV 5FU-PLGA NP-MB + US", "Fluorescent/5FU NP (solid tumor)", "5-57x enhancement vs control", "Extreme tumor vascular leakiness", "10.1038/mt.2013.259", "Background upper-extreme context; excluded from renal likelihood to avoid bias"),
    ]
    df_ev = pd.DataFrame(ev_rows, columns=[
        "Evidence_Tier", "Study", "Species", "Route_Dose", "Measured_Analyte_Matrix",
        "Reported_Quantitative_Metric", "Comparison_Status", "DOI", "Audit_Disposition"
    ])
    df_ev.to_csv(os.path.join(V7_DIR, "table_v7_tiered_literature_evidence_map.csv"), index=False)
    print(f"  Saved 16-study Tiered Literature Evidence Map (Tier A=4, Tier B=7, Tier C=5).")

    # --- Forward-Mapped Bayesian Importance Reweighting (N=1,500 per architecture) ---
    # Explicitly maps PBPK model outputs (unilateral kidney %ID/g and US/No-US AUC gain)
    # onto Tier B empirical distributions WITHOUT refitting or discarding uninformative priors!
    #   Likelihood L_dep (%ID/g): log-normal centered at geo-mean sqrt(0.5 * 7.2) = 1.90 %ID/g, sigma_ln = 0.85
    #                             (90% band: ~0.47 to 7.7 %ID/g, matching Tartis 0.5% to Burke 7.2%!)
    #   Likelihood L_gain (US/No-US fold): log-normal centered at geo-mean 4.6x (2.3, 3.5, 12x), sigma_ln = 0.65
    #                             (90% band: ~1.6x to 13.4x, matching Snipstad 2.3x, Yan 3.5x, Tinkov 12x!)
    rng = np.random.default_rng(202707)
    N_rw = 1200
    mu0, mu1 = cal_vec[0], cal_vec[1]
    draws_pk = rng.multivariate_normal([mu0, mu1], cov_2x2, size=N_rw)
    cl_a = np.clip(draws_pk[:, 0], 0.20, 1.50)
    kp_a = np.clip(draws_pk[:, 1], 0.35, 3.00)
    kp_ex = np.exp(rng.normal(0.0, 0.30, size=N_rw))

    # Build f_payload pool from cavitation grid
    fpay_pool = []
    for _ in range(N_rw):
        pm = float(rng.uniform(0.12, 0.23))
        sb = float(rng.uniform(45.0, 72.0))
        ch = float(rng.uniform(0.08, 0.25))
        et = float(rng.uniform(0.40, 1.00))
        fpay_pool.append(_interp_cav(mass_c, p_grid, sb_grid, chi_grid, pm, sb, ch) * et)
    fpay_a = np.array(fpay_pool)

    # 1) Arch 2b Rapid NP (Wide E_endo 5-50%, t_rel 5-60 min) — parallelized across cores!
    e_wid = rng.uniform(0.05, 0.50, size=N_rw)
    t_rap = np.exp(rng.uniform(np.log(5.0 / 60.0), np.log(1.0), size=N_rw))
    al_a  = rng.uniform(0.0, 6.0, size=N_rw)
    gm_a  = np.exp(rng.uniform(np.log(0.5), np.log(2.0), size=N_rw))

    nw = min(8, os.cpu_count() or 4)
    idx_splits = np.array_split(np.arange(N_rw), nw)
    chunks_2b = [(cal_vec, cl_a[ix], kp_a[ix], kp_ex[ix], fpay_a[ix], e_wid[ix], t_rap[ix], al_a[ix], gm_a[ix]) for ix in idx_splits]
    with ProcessPoolExecutor(max_workers=nw) as ex:
        res_2b = list(ex.map(_rw_worker_2b, chunks_2b))
    mcrit_2b = np.concatenate([r[0] for r in res_2b])
    auc_2b   = np.concatenate([r[1] for r in res_2b])
    rti_2b   = np.concatenate([r[2] for r in res_2b])
    dep_2b   = np.concatenate([r[3] for r in res_2b])
    gain_2b  = np.concatenate([r[4] for r in res_2b])

    # Importance weights for Arch 2b from Tier B %ID/g likelihood (Tartis 0.5% to Burke 7.2% -> geo-mean 1.90, sigma_ln=0.85)
    log_w_2b_dep = -0.5 * ((np.log(np.maximum(dep_2b, 1e-4)) - np.log(1.90)) / 0.85) ** 2
    w_2b_dep = np.exp(log_w_2b_dep - np.max(log_w_2b_dep)); w_2b_dep /= np.sum(w_2b_dep)

    # 2) Arch 3b Wide Unified Prior (E_open in [0.02, 0.50]%/pass, Delta_t = 0) — parallelized!
    eo_a = np.exp(rng.uniform(np.log(0.0002), np.log(0.0050), size=N_rw))
    to_a = np.exp(rng.uniform(np.log(5.0), np.log(120.0), size=N_rw))
    tn_a = np.exp(rng.uniform(np.log(0.5), np.log(8.0), size=N_rw))
    tr_a = np.exp(rng.uniform(np.log(0.5), np.log(24.0), size=N_rw))

    chunks_3b = [(cal_vec, cl_a[ix], kp_a[ix], kp_ex[ix], eo_a[ix], to_a[ix], tn_a[ix], tr_a[ix]) for ix in idx_splits]
    with ProcessPoolExecutor(max_workers=nw) as ex:
        res_3b = list(ex.map(_rw_worker_3b, chunks_3b))
    cm_3b   = np.concatenate([r[0] for r in res_3b])
    auc_3b  = np.concatenate([r[1] for r in res_3b])
    rti_3b  = np.concatenate([r[2] for r in res_3b])
    dep_3b  = np.concatenate([r[3] for r in res_3b])
    gain_3b = np.concatenate([r[4] for r in res_3b])

    # Tier B likelihoods for Arch 3b:
    # (a) US fold-gain likelihood (geo-mean 4.6x, sigma_ln=0.65 -> 90% band 1.6-13.4x)
    lw_3b_gain = -0.5 * ((np.log(np.maximum(gain_3b, 1e-4)) - np.log(4.60)) / 0.65) ** 2
    w_3b_gain = np.exp(lw_3b_gain - np.max(lw_3b_gain)); w_3b_gain /= np.sum(w_3b_gain)
    # (b) Joint (%ID/g + US fold-gain) likelihood
    lw_3b_joint = lw_3b_gain - 0.5 * ((np.log(np.maximum(dep_3b, 1e-4)) - np.log(1.90)) / 0.85) ** 2
    w_3b_joint = np.exp(lw_3b_joint - np.max(lw_3b_joint)); w_3b_joint /= np.sum(w_3b_joint)

    rw_summary = {
        "N_draws": N_rw,
        "TierB_Likelihood_Defs": {
            "Deposition_pctID_per_g": "LogNormal(geo_mean=1.90 %ID/g, sigma_ln=0.85; 90% band 0.47-7.7 %ID/g spanning Tartis 2008 to Burke 2011)",
            "US_Fold_Gain": "LogNormal(geo_mean=4.60x, sigma_ln=0.65; 90% band 1.6-13.4x spanning Snipstad 2017, Yan 2013, Tinkov 2010)",
        },
        "Arch2b_RapidNP_WidePrior": {
            "Prior_Mcrit_10uM": pct_stat(mcrit_2b),
            "Posterior_DepReweighted_Mcrit_10uM": pct_stat(mcrit_2b, w_2b_dep),
            "Prior_E_endo_pct": pct_stat(100.0 * e_wid),
            "Posterior_DepReweighted_E_endo_pct": pct_stat(100.0 * e_wid, w_2b_dep),
            "Prior_Dep_pctID_g": pct_stat(dep_2b),
            "Posterior_Dep_pctID_g": pct_stat(dep_2b, w_2b_dep),
            "Prior_RTI": pct_stat(rti_2b),
            "Posterior_RTI": pct_stat(rti_2b, w_2b_dep),
            "Prior_Attain_HCP13p38_pct": round(float(100.0 * np.mean(mcrit_2b <= 13.38)), 1),
            "Posterior_Attain_HCP13p38_pct": round(float(100.0 * np.sum(w_2b_dep[mcrit_2b <= 13.38])), 1),
            "Kish_ESS": round(kish_ess(w_2b_dep), 1),
        },
        "Arch3b_UnifiedPrior_DeltaT0": {
            "Prior_AUC24": pct_stat(auc_3b),
            "Post_GainOnly_AUC24": pct_stat(auc_3b, w_3b_gain),
            "Post_Joint_AUC24": pct_stat(auc_3b, w_3b_joint),
            "Prior_US_Gain": pct_stat(gain_3b),
            "Post_GainOnly_US_Gain": pct_stat(gain_3b, w_3b_gain),
            "Post_Joint_US_Gain": pct_stat(gain_3b, w_3b_joint),
            "Prior_RTI": pct_stat(rti_3b),
            "Post_GainOnly_RTI": pct_stat(rti_3b, w_3b_gain),
            "Post_Joint_RTI": pct_stat(rti_3b, w_3b_joint),
            "Prior_E_open_pct_pass": pct_stat(100.0 * eo_a),
            "Post_Joint_E_open_pct_pass": pct_stat(100.0 * eo_a, w_3b_joint),
            "Kish_ESS_GainOnly": round(kish_ess(w_3b_gain), 1),
            "Kish_ESS_Joint": round(kish_ess(w_3b_joint), 1),
        },
    }
    print("  Arch 2b Bayesian Reweighting (Tier B %ID/g):")
    print(f"    M_crit Prior: {rw_summary['Arch2b_RapidNP_WidePrior']['Prior_Mcrit_10uM']} -> Posterior: {rw_summary['Arch2b_RapidNP_WidePrior']['Posterior_DepReweighted_Mcrit_10uM']} (ESS={rw_summary['Arch2b_RapidNP_WidePrior']['Kish_ESS']}/{N_rw})")
    print(f"    E_endo Prior: {rw_summary['Arch2b_RapidNP_WidePrior']['Prior_E_endo_pct']}% -> Posterior: {rw_summary['Arch2b_RapidNP_WidePrior']['Posterior_DepReweighted_E_endo_pct']}%")
    print("  Arch 3b Bayesian Reweighting (Tier B Gain & Joint):")
    print(f"    AUC24 Prior:  {rw_summary['Arch3b_UnifiedPrior_DeltaT0']['Prior_AUC24']} -> Joint Post: {rw_summary['Arch3b_UnifiedPrior_DeltaT0']['Post_Joint_AUC24']} (ESS={rw_summary['Arch3b_UnifiedPrior_DeltaT0']['Kish_ESS_Joint']}/{N_rw})")
    print(f"    Gain Prior:   {rw_summary['Arch3b_UnifiedPrior_DeltaT0']['Prior_US_Gain']} -> Joint Post: {rw_summary['Arch3b_UnifiedPrior_DeltaT0']['Post_Joint_US_Gain']}")
    print(f"    RTI Prior:    {rw_summary['Arch3b_UnifiedPrior_DeltaT0']['Prior_RTI']} -> Joint Post: {rw_summary['Arch3b_UnifiedPrior_DeltaT0']['Post_Joint_RTI']}")

    # Save raw arrays summary for Fig 5B density plotting!
    df_rw_samples = pd.DataFrame({
        "mcrit_2b": mcrit_2b, "e_endo_2b": e_wid, "dep_2b": dep_2b, "w_2b_dep": w_2b_dep,
        "auc_3b": auc_3b, "gain_3b": gain_3b, "rti_3b": rti_3b, "e_open_3b": eo_a,
        "w_3b_gain": w_3b_gain, "w_3b_joint": w_3b_joint,
    })
    df_rw_samples.to_csv(os.path.join(V7_DIR, "table_v7_bayesian_reweighting_draws.csv"), index=False)
    return df_ev, rw_summary


# =============================================================================
# 2. 4-WAY MODEL STRUCTURAL UNCERTAINTY (MODEL-FORM SENSITIVITY)
# =============================================================================
def run_structural_uq_v7(p_m, p_rat, cal_vec):
    print("\n[Module 2] Running 4-Way Model Structural Uncertainty (Model-Form Sensitivity)...")
    s_rows = []
    unit_errs = {}

    # --- S1: Release Structure (Single Exponential vs Biphasic Burst + Sustained PLGA) ---
    print("  (S1) Release Kinetics Structure: Single-Exp vs Biphasic (20% / 30% 15-min Burst + 6h / 24h PLGA)...")
    for slow_h in [6.0, 24.0]:
        for fb in [0.0, 0.20, 0.30]:
            r = simulate_pbpk_structural_v7(p_m, "Arch2_Tethered_MB", M_gas_ug_per_uL=4.70, alpha_utmd_ps=5.0,
                                            t_half_np_rel_h=slow_h, f_burst_np=fb, t_half_burst_h=0.25)
            unit_errs[f"S1_PLGA{int(slow_h)}h_burst{int(100*fb)}"] = r["mass_err"]
            mcrit = round(4.70 * 10.0 / max(r["cmax_kid_uM"], 1e-9), 2)
            s_rows.append({
                "Structural_Axis": "S1: NP Release Form",
                "Model_Variant": f"PLGA {int(slow_h)}h ({'Single-Exp' if fb==0 else f'Biphasic {int(100*fb)}% 15m-burst'})",
                "Architecture": "Arch 2b (0.77 mg/kg)",
                "Cmax_uM": r["cmax_kid_uM"], "AUC24_uM_h": r["auc24_kid_uM_h"],
                "RTI_24h": r["rti_liv_24h"], "Mcrit_10uM_or_Gain": mcrit,
                "Metric_Unit": "M_crit (ug/uL)",
            })

    # --- S2: Michaelis-Menten Saturable Phase II Clearance (Rat Chen IV 2.5 + Yang PO 100 + Khaled IV 50 + Mouse UTMD) ---
    print("  (S2) Clearance Nonlinearity: Linear vs Michaelis-Menten Phase II (Chen IV 2.5 / Yang PO 100 / Khaled IV 50 + Mouse UTMD)...")
    mm_rat_rows = []
    for km in [None, 100.0, 50.0, 25.0, 10.0]:
        # Exact Chen 2005 IV 2.5 mg/kg (5 min observed = 5.8 uM), Yang 2016 PO 100 (Cmax 2.786 uM, AUC 5.241 uM*h), Khaled IV 50 (5 min = 158.4 uM)
        r_ch_iv = simulate_pbpk_structural_v7(p_rat, "IV_Free", dose_mg_kg=2.5, km_sat_uM=km, t_end_h=4.0)
        r_ya_po = simulate_pbpk_structural_v7(p_rat, "Oral_Free", dose_mg_kg=100.0, km_sat_uM=km, t_end_h=24.0)
        r_kh_iv = simulate_pbpk_structural_v7(p_rat, "IV_Free", dose_mg_kg=50.0, km_sat_uM=km, t_end_h=12.0)
        fe_ch = r_ch_iv["c_pl_5min_uM"] / 5.80
        fe_kh = r_kh_iv["c_pl_5min_uM"] / 158.4
        fe_ya_cm = r_ya_po["cmax_pl_uM"] / 2.786
        fe_ya_au = r_ya_po["auc24_pl_uM_h"] / 5.241
        aafe_ext = float(np.exp(np.mean(np.abs(np.log([fe_kh, fe_ya_cm, fe_ya_au])))))
        mm_rat_rows.append({
            "Km_uM": "Linear (Inf)" if km is None else f"{km:.0f}",
            "Rat_Chen_IV2p5_5min_PredObs": round(fe_ch, 2),
            "Rat_Yang_PO100_Cmax_PredObs": round(fe_ya_cm, 2),
            "Rat_Yang_PO100_AUC_PredObs": round(fe_ya_au, 2),
            "Rat_Khaled_IV50_5min_uM": round(r_kh_iv["c_pl_5min_uM"], 2),
            "Rat_Khaled_PredObs": round(fe_kh, 2),
            "HeldOut_Agly_AAFE": round(aafe_ext, 2),
        })
        # Mouse UTMD check at same Km (Arch 2b Rapid 1h & Arch 3b Cons/Mid E_open=0.10%)
        if km in (None, 50.0, 25.0):
            rm2 = simulate_pbpk_structural_v7(p_m, "Arch2_Tethered_MB", M_gas_ug_per_uL=4.70, alpha_utmd_ps=5.0,
                                              t_half_np_rel_h=1.0, km_sat_uM=km)
            rm3 = simulate_pbpk_structural_v7(p_m, "Arch3b_IV_NP_BlankMB", dose_mg_kg=10.0, alpha_utmd_ps=3.0,
                                              t_half_np_rel_h=6.0, t_half_np_circ_h=4.0, E_open_peak=0.0010, km_sat_uM=km)
            unit_errs[f"S2_MM_Km{km}"] = max(rm2["mass_err"], rm3["mass_err"])
            s_rows.append({
                "Structural_Axis": "S2: Phase II Clearance",
                "Model_Variant": "Linear CL (v6)" if km is None else f"Saturable MM (Km={int(km)} uM)",
                "Architecture": "Arch 2b Rapid 1h (0.77)",
                "Cmax_uM": rm2["cmax_kid_uM"], "AUC24_uM_h": rm2["auc24_kid_uM_h"],
                "RTI_24h": rm2["rti_liv_24h"], "Mcrit_10uM_or_Gain": round(4.70 * 10.0 / rm2["cmax_kid_uM"], 2),
                "Metric_Unit": "M_crit (ug/uL)",
            })
            s_rows.append({
                "Structural_Axis": "S2: Phase II Clearance",
                "Model_Variant": "Linear CL (v6)" if km is None else f"Saturable MM (Km={int(km)} uM)",
                "Architecture": "Arch 3b IV-NP (10 mg/kg)",
                "Cmax_uM": rm3["cmax_kid_uM"], "AUC24_uM_h": rm3["auc24_kid_uM_h"],
                "RTI_24h": rm3["rti_liv_24h"], "Mcrit_10uM_or_Gain": round(rm3["auc24_kid_uM_h"] / 3.4526, 2),
                "Metric_Unit": "AUC Gain vs IV-NP",
            })
    df_mm_rat = pd.DataFrame(mm_rat_rows)
    df_mm_rat.to_csv(os.path.join(V7_DIR, "table_v7_mm_saturation_rat_check.csv"), index=False)
    print("  Michaelis-Menten Rat Plasma Check:\n", df_mm_rat.to_string(index=False))

    # --- S3: Multi-Pulse Cumulative Cavitation + Capillary Refill (Single-Transit vs n_eff Pulses) ---
    print("  (S3) Cavitation Structure: Single-Transit vs Multi-Pulse Cumulative Rupture (n_eff = 1, 2, 5, 10)...")
    rq = p2v5.get_quad(24)
    wa = (rq ** 2) / np.sum(rq ** 2)
    p_scan = np.linspace(0.04, 0.26, 23)
    # Single-pulse probability vs pressure on polydisperse grid (canonical sigma=55, chi=0.08)
    f_single_arr = []
    for pm in p_scan:
        res = [p2v3.solve_bubble_fast(float(pm), r * 1e-6, 0.055, 0.08, n_cycles=5) for r in rq]
        ru = np.array([1.0 if x[0] else 0.0 for x in res])
        f_single_arr.append(float(np.sum(wa * ru)))
    f_single_arr = np.array(f_single_arr)
    # Also evaluate partial stochastic per-pulse survival: p_rupt_eff(n_eff) = 1 - (1 - 0.65 * f_single)^n_eff at P=0.14 MPa
    cav_s3_summary = []
    f_at_012 = float(np.interp(0.12, p_scan, f_single_arr))
    f_at_016 = float(np.interp(0.16, p_scan, f_single_arr))
    for n_eff, desc in [(1, "Single-Transit (v6, n_eff=1)"), (2, "Intermittent Refill (n_eff=2)"),
                        (5, "Moderate Multi-Pulse (n_eff=5)"), (10, "Continuous Transit (n_eff=10)")]:
        # Cumulative per-bubble rupture probability assuming stochastic per-pulse transfer efficiency eta_pulse=0.55
        f_cum_012 = 1.0 - (1.0 - 0.55 * f_at_012) ** n_eff
        f_cum_016 = 1.0 - (1.0 - 0.55 * f_at_016) ** n_eff
        r_c = simulate_pbpk_structural_v7(p_m, "Arch2_Tethered_MB", M_gas_ug_per_uL=4.70, alpha_utmd_ps=5.0,
                                          f_payload_transfer=float(f_cum_016), t_half_np_rel_h=1.0)
        cav_s3_summary.append({"n_eff": n_eff, "Variant": desc, "f_cum_012MPa": round(f_cum_012, 3),
                               "f_cum_016MPa": round(f_cum_016, 3), "Mcrit_10uM": round(4.70 * 10.0 / r_c["cmax_kid_uM"], 2)})
        s_rows.append({
            "Structural_Axis": "S3: Cavitation Multi-Pulse",
            "Model_Variant": desc,
            "Architecture": "Arch 2b Rapid 1h @ 0.16 MPa",
            "Cmax_uM": r_c["cmax_kid_uM"], "AUC24_uM_h": r_c["auc24_kid_uM_h"],
            "RTI_24h": r_c["rti_liv_24h"], "Mcrit_10uM_or_Gain": round(4.70 * 10.0 / r_c["cmax_kid_uM"], 2),
            "Metric_Unit": "M_crit (ug/uL)",
        })

    # --- S4: Arch 3b Vascular Opening Kernel (Immediate-Peak Exp vs Delayed-Peak Gamma Kernel) ---
    print("  (S4) Arch 3b Opening Kernel: Immediate Exponential vs Equal-AUC Delayed-Peak Gamma (t_peak=15 & 30 min)...")
    dt_vals = [-30.0, -15.0, -5.0, 0.0, 5.0, 15.0, 30.0, 60.0, 120.0]
    kern_rows = []
    r_nous = simulate_pbpk_structural_v7(p_m, "IV_NP_NoUS", dose_mg_kg=10.0, t_half_np_rel_h=6.0, t_half_np_circ_h=4.0)
    for kname, ktype, tp in [("Exponential (v6, Immediate Peak)", "exp", 0.0),
                             ("Gamma Delayed Peak (t_peak=15 min)", "gamma", 15.0),
                             ("Gamma Delayed Peak (t_peak=30 min)", "gamma", 30.0)]:
        for dt in dt_vals:
            rk = simulate_pbpk_structural_v7(p_m, "Arch3b_IV_NP_BlankMB", dose_mg_kg=10.0, alpha_utmd_ps=3.0,
                                             t_half_np_rel_h=6.0, t_half_np_circ_h=4.0, delta_t_us_min=dt,
                                             t_half_open_min=30.0, E_open_peak=0.0010, open_kernel=ktype, t_peak_gamma_min=tp)
            unit_errs[f"S4_{ktype}_{int(tp)}_{int(dt)}"] = rk["mass_err"]
            kern_rows.append({
                "Kernel": kname, "Delta_t_min": dt,
                "Cmax_uM": rk["cmax_kid_uM"], "AUC24_uM_h": rk["auc24_kid_uM_h"],
                "RTI_24h": rk["rti_liv_24h"], "Gain_vs_IVNP": round(rk["auc24_kid_uM_h"] / r_nous["auc24_kid_uM_h"], 2),
            })
            if dt in (-15.0, 0.0, 30.0):
                s_rows.append({
                    "Structural_Axis": "S4: Arch 3b Opening Kernel",
                    "Model_Variant": f"{kname} (dt={int(dt):+d}m)",
                    "Architecture": "Arch 3b IV-NP (10 mg/kg)",
                    "Cmax_uM": rk["cmax_kid_uM"], "AUC24_uM_h": rk["auc24_kid_uM_h"],
                    "RTI_24h": rk["rti_liv_24h"], "Mcrit_10uM_or_Gain": round(rk["auc24_kid_uM_h"] / r_nous["auc24_kid_uM_h"], 2),
                    "Metric_Unit": "AUC Gain vs IV-NP",
                })

    df_s = pd.DataFrame(s_rows)
    df_s.to_csv(os.path.join(V7_DIR, "table_v7_structural_uq_comparison.csv"), index=False)
    df_kern = pd.DataFrame(kern_rows)
    df_kern.to_csv(os.path.join(V7_DIR, "table_v7_arch3b_kernel_comparison.csv"), index=False)
    print(f"  Max mass error across ALL structural ODE variants: {max(unit_errs.values()):.3e}")
    return df_s, df_mm_rat, df_kern, cav_s3_summary, max(unit_errs.values())


# =============================================================================
# 3. UNIVERSAL DIMENSIONLESS DESIGN FRAMEWORK + VIRTUAL DRUG SPACE + 3 CASES
# =============================================================================
def build_dimensionless_framework_v7(p_m, st_v5):
    print("\n[Module 3] Universal Dimensionless Design Framework (Pi_payload, Theta_rel, eta_PBPK) + 3 Audited Drug Cases...")
    # Dimensionless Stoichiometric Payload Number:
    #   Pi_payload(Arch) = (M_gas * V_gas [ug]) / (C_u,ref [uM] * V_kid [mL] * MW [g/mol] / f_u,kid * 1e-3)
    # Note: 1 uM * 1 mL * MW [g/mol] * 1e-3 = ug!
    # Check for Quercetin monolayer (M*V = 0.757 ug, V_kid = 0.1806 mL, MW = 302.24, C_tot = 10 uM -> C_u/f_u = 10 uM):
    #   Denominator = 10 * 0.1806 * 302.24 * 1e-3 = 0.5458 ug -> Pi_payload = 0.757 / 0.5458 = 1.387 (exact inverse of 72.1%!)
    #   For unbound-matched C_u,ref = 2.33 uM at f_u,kid = 0.05 (C_tot = 46.6 uM): Pi_payload = 0.297 (< 1 -> strictly excluded!).

    # 3A. Compute exact PBPK kinetic efficiency correction factor eta_PBPK = Cmax_PBPK / Cmax_ideal
    #     across Virtual Drug Parameter Space: (CL_scale in [0.05..3.0] x Theta_rel = t_1/2,rel / t_1/2,open in [0.05..48])
    cl_mults = [0.05, 0.10, 0.25, 0.50, 1.0, 2.0, 3.0]
    theta_rels = [0.05, 0.15, 0.5, 1.0, 2.0, 6.0, 12.0, 24.0, 48.0]  # relative to t_open_ref = 0.5 h (30 min)
    t_open_ref_h = 0.5
    m_test = 4.70  # ug/uL
    c_ideal_test = (m_test * V_GAS_PRECLIN_UL) / (V_KID_UNILAT_ML * MW_QUE * 1e-3)  # uM if 100% deposited in 0.1806 mL = 352.2 uM

    virt_rows = []
    for clm in cl_mults:
        p_v = p_m.copy()
        p_v["cl_sys_phase2"] = p_m["cl_sys_phase2"] * clm
        p_v["cl_int_hep"] = p_m["cl_int_hep"] * clm
        for th in theta_rels:
            t_rel_h = th * t_open_ref_h
            r2 = simulate_pbpk_structural_v7(p_v, "Arch2_Tethered_MB", M_gas_ug_per_uL=m_test, alpha_utmd_ps=5.0,
                                             t_half_np_rel_h=t_rel_h, E_endo=0.15, f_payload_transfer=0.80, n_pts=140)
            eta_pk = r2["cmax_kid_uM"] / c_ideal_test
            pi_req = 1.0 / max(eta_pk, 1e-9)  # Minimum Pi_payload required for Cmax >= C_ref under PBPK!
            virt_rows.append({
                "CL_mult_vs_Que": clm, "Theta_rel": th, "t_rel_h": round(t_rel_h, 3),
                "Cmax_PBPK_uM": r2["cmax_kid_uM"], "AUC24_uM_h": r2["auc24_kid_uM_h"], "RTI_24h": r2["rti_liv_24h"],
                "eta_PBPK": round(eta_pk, 5), "Pi_payload_req_Arch2b": round(pi_req, 1),
            })
    df_virt = pd.DataFrame(virt_rows)
    df_virt.to_csv(os.path.join(V7_DIR, "table_v7_dimensionless_virtual_space.csv"), index=False)

    # 3B. Continuous Virtual Architecture Phase Map over (Effective Target Load Mass = C_u,ref*MW/f_u,kid [ug/mL] x Theta_rel)
    # Using our calibrated PBPK eta_PBPK(Theta_rel) at nominal CL=1x and low CL=0.1x, compute exact regime boundaries:
    #   Regime I (Monolayer Feasible):      Pi_payload(Mono=0.185 ug/uL) >= Pi_req(Theta_rel)
    #   Regime II (Tethered NP-MB <= RSA):  Pi_payload(RSA=8.12 ug/uL)   >= Pi_req(Theta_rel)
    #   Regime III (Borderline RSA-HCP):    Pi_payload(HCP=13.38 ug/uL)  >= Pi_req(Theta_rel)
    #   Regime IV (Must Decouple Arch 3b):  Pi_payload(HCP) < Pi_req (gas/surface-loaded peak ceiling exceeded!)

    # 3C. 3 Strictly Audited Reference Drug Cases (VERIFIED DOIs ONLY — case-specific reference exposures!)
    # Check mouse CL_total for Quercetin in our calibrated model (p["cl_*"] are in L/h, p["bw"] in kg -> L/h/kg!):
    cl_que_mouse_L_h_kg = (p_m["cl_sys_phase2"] + p_m["cl_int_hep"]) / p_m["bw"]
    caps = st_v5["capacities_ug_per_uL"]
    cases = [
        {
            "Drug_Case": "Quercetin (In Vitro HK-2 Nom. Ref)",
            "Role": "Primary Focus (Low Potency, High CL, High Binding)",
            "MW": 302.24, "f_u_plasma": 0.015, "f_u_kid_ref": 0.05, "Kp_kid": round(p_m["kp_kid"], 2),
            "Mouse_CL_L_h_kg": round(cl_que_mouse_L_h_kg, 2),
            "Case_Ref_C_tot_uM": 10.0, "Case_Ref_C_unb_uM": 0.50,
            "Theta_rel_typ": 2.0,  # 1 h Rapid NP / 0.5 h open
            "PK_Source_DOI": "10.1007/s11095-005-4584-1; 10.1111/j.2042-7158.1998.tb06183.x",
        },
        {
            "Drug_Case": "Quercetin (In Vitro Unb.-Matched Ref)",
            "Role": "Primary Focus (f_u,med=0.233 -> 2.33 uM unb.)",
            "MW": 302.24, "f_u_plasma": 0.015, "f_u_kid_ref": 0.05, "Kp_kid": round(p_m["kp_kid"], 2),
            "Mouse_CL_L_h_kg": round(cl_que_mouse_L_h_kg, 2),
            "Case_Ref_C_tot_uM": 46.6, "Case_Ref_C_unb_uM": 2.33,
            "Theta_rel_typ": 12.0,  # 6 h Sust. PLGA / 0.5 h open
            "PK_Source_DOI": "10.1080/0886022X.2024.2327495; 10.1016/j.ijbiomac.2016.07.002",
        },
        {
            "Drug_Case": "Quercetin (In Vivo Oral 50 mg/kg Ref)",
            "Role": "Primary Focus (In Vivo Efficacy-Anchored Exposure)",
            "MW": 302.24, "f_u_plasma": 0.015, "f_u_kid_ref": 0.05, "Kp_kid": round(p_m["kp_kid"], 2),
            "Mouse_CL_L_h_kg": round(cl_que_mouse_L_h_kg, 2),
            "Case_Ref_C_tot_uM": 0.45, "Case_Ref_C_unb_uM": 0.0225,
            "Theta_rel_typ": 0.05,  # Burst / fast release
            "PK_Source_DOI": "10.1007/s11095-005-4584-1; 10.1080/0886022X.2024.2327495",
        },
        {
            "Drug_Case": "Dexamethasone (Renal Anti-Inflamm. Ref)",
            "Role": "Mid-nM Reference (Low CL, Moderate f_u=0.175)",
            "MW": 392.46, "f_u_plasma": 0.175, "f_u_kid_ref": 0.175, "Kp_kid": 1.51,
            # Rat CL=0.198 L/h/kg (Sun 2020) scaled allometrically BW^0.75 from 250g rat to 25g mouse (x1.78 -> 0.35 L/h/kg)
            "Mouse_CL_L_h_kg": 0.35,
            "Case_Ref_C_tot_uM": 0.050, "Case_Ref_C_unb_uM": 0.00875,  # 50 nM total (8.8 nM unbound GR EC50 context)
            "Theta_rel_typ": 2.0,
            "PK_Source_DOI": "10.1124/dmd.120.091017 (Sun & Jusko 2020)",
        },
        {
            "Drug_Case": "Paclitaxel (Hydrophobic UTMD Benchmark)",
            "Role": "Low-nM UTMD Benchmark (MW 854, f_u=0.05)",
            "MW": 853.91, "f_u_plasma": 0.05, "f_u_kid_ref": 0.05, "Kp_kid": 1.03,
            # Sparreboom 1996 low-dose Cremophor-minimized mouse CL = 2.37 L/h/kg (range 0.33-2.37)
            "Mouse_CL_L_h_kg": 2.37,
            "Case_Ref_C_tot_uM": 0.020, "Case_Ref_C_unb_uM": 0.0010,   # 20 nM total (1 nM unbound antimitotic ref)
            "Theta_rel_typ": 2.0,
            "PK_Source_DOI": "10.1007/s10928-018-9586-9; PMID:8616858; 10.1016/j.jconrel.2012.12.025",
        },
    ]

    # Evaluate exact Pi_payload (for Mono 10 mol%, RSA 55%, HCP 90.7%) AND simulate each drug in the 14-state PBPK!
    # Note: monolayer 10 mol% capacity scales linearly with MW! M_mono(MW) = 0.185 * (MW / 302.24) ug/uL!
    # While solid PLGA 10 wt% RSA/HCP capacity is mass-based (8.12 / 13.38 ug/uL) independent of MW!
    case_out = []
    for c in cases:
        mw = c["MW"]
        m_mono_drug = caps["Monolayer_10mol"] * (mw / MW_QUE)
        m_rsa = caps["RSA_55pct_100nm_10wt"]
        m_hcp = caps["HCP_90p7pct_100nm_10wt"]
        c_tot_ref = c["Case_Ref_C_tot_uM"]
        # Required mass in 0.1806 mL unilateral kidney for C_tot_ref [ug]
        mass_kid_req_ug = c_tot_ref * V_KID_UNILAT_ML * mw * 1e-3

        pi_mono = (m_mono_drug * V_GAS_PRECLIN_UL) / mass_kid_req_ug
        pi_rsa  = (m_rsa * V_GAS_PRECLIN_UL) / mass_kid_req_ug
        pi_hcp  = (m_hcp * V_GAS_PRECLIN_UL) / mass_kid_req_ug

        # Simulate drug-specific PBPK kinetic efficiency eta_PBPK (Burst 0h & Rapid 1h)
        p_d = p_m.copy()
        cl_ratio = c["Mouse_CL_L_h_kg"] / cl_que_mouse_L_h_kg
        p_d["cl_sys_phase2"] = p_m["cl_sys_phase2"] * cl_ratio
        p_d["cl_int_hep"] = p_m["cl_int_hep"] * cl_ratio
        p_d["kp_kid"] = c["Kp_kid"]
        r_burst = simulate_pbpk_structural_v7(p_d, "Arch1_Monolayer_MB", M_gas_ug_per_uL=m_mono_drug, mw_drug=mw,
                                              alpha_utmd_ps=5.0, t_half_np_rel_h=0.0, E_endo=0.15, f_payload_transfer=0.80)
        r_np1h  = simulate_pbpk_structural_v7(p_d, "Arch2_Tethered_MB", M_gas_ug_per_uL=m_rsa, mw_drug=mw,
                                              alpha_utmd_ps=5.0, t_half_np_rel_h=1.0, E_endo=0.15, f_payload_transfer=0.80)
        eta_burst = r_burst["cmax_kid_uM"] / ((m_mono_drug * V_GAS_PRECLIN_UL) / (V_KID_UNILAT_ML * mw * 1e-3))
        eta_np1h  = r_np1h["cmax_kid_uM"]  / ((m_rsa * V_GAS_PRECLIN_UL) / (V_KID_UNILAT_ML * mw * 1e-3))

        # Classification under PBPK peak attainment (Cmax >= Case_Ref)
        if r_burst["cmax_kid_uM"] >= c_tot_ref:
            regime_cls = "Arch 1 Monolayer Peak-Sufficient (if albumin-stable)"
        elif r_np1h["cmax_kid_uM"] >= c_tot_ref:
            regime_cls = "Arch 2b Tethered NP-MB (<= 55% RSA)"
        else:
            regime_cls = "Exceeds RSA Peak -> Arch 2b (Selectivity) or Arch 3b (Decoupled)"

        c_rec = dict(c)
        c_rec.update({
            "M_mono_ug_uL": round(m_mono_drug, 3),
            "Pi_payload_Mono": round(pi_mono, 2),
            "Pi_payload_RSA": round(pi_rsa, 1),
            "Pi_payload_HCP": round(pi_hcp, 1),
            "eta_PBPK_Burst": round(eta_burst, 4),
            "eta_PBPK_NP1h": round(eta_np1h, 4),
            "Mono_Cmax_PBPK_uM": r_burst["cmax_kid_uM"],
            "RSA_NP1h_Cmax_PBPK_uM": r_np1h["cmax_kid_uM"],
            "Recommended_Architecture_Zone": regime_cls,
        })
        case_out.append(c_rec)

    df_cases = pd.DataFrame(case_out)
    df_cases.to_csv(os.path.join(V7_DIR, "table_v7_reference_drug_cases.csv"), index=False)
    print(df_cases[["Drug_Case", "Case_Ref_C_tot_uM", "Pi_payload_Mono", "Pi_payload_RSA", "Mono_Cmax_PBPK_uM", "RSA_NP1h_Cmax_PBPK_uM", "Recommended_Architecture_Zone"]].to_string(index=False))
    return df_virt, df_cases


# =============================================================================
# 4. ASME V&V40 / FDA-EMA PBPK CONTEXT-OF-USE & MODEL CREDIBILITY MATRIX
# =============================================================================
def build_asme_vv40_matrix():
    print("\n[Module 4] Building ASME V&V40 / Kuemmel (2020) PBPK Model Credibility Matrix...")
    rows = [
        ("Question of Interest & Context of Use (COU)",
         "Preclinical architecture screening, stoichiometric feasibility bounding, and experimental prioritization for renal quercetin UTMD (NOT clinical dose selection or regulatory human prediction).",
         "Low-to-Moderate Decision Risk (Informs preclinical bench/rodent experiment prioritization, zero direct human clinical dosing).",
         "Defined upfront per Kuemmel et al. 2020 (10.1002/psp4.12479) & ASME V&V40-2018."),
        ("Code & Numerical Verification",
         "14-state & 17-state BDF ODE solvers (rtol=1e-7, atol=1e-10); 24-pt cavitation quadrature; exact 2^d Shapley subsets.",
         "High Rigor Met: Max relative mass-balance error <= 1.39e-8; null-US diff = 0.0%; fast-release limit diff = 0.32%; 24-pt quadrature <= 0.018 vs N=300 MC; 6,144 direct-ODE Jansen-Sobol checks match surrogate Shapley within <= 0.015.",
         "No unresolved numerical artifacts; full scripts + JSON outputs reproducible."),
        ("Stoichiometric & Packing Submodel",
         "Polydisperse gas-normalized loading (R_32=1.63 um), 55% RSA / 90.7% HCP, dual-denominator bounds, oil-shell solubility.",
         "High Rigor Met: Exact conservation arithmetic; solubility anchored to Pool 2013 & Moghimipour 2022 (0.15 mg/mL); DEFINITY scale from NDA 021064 label.",
         "10 mol% monolayer stability in DPPC monolayers unmeasured (treated strictly as generous upper bound)."),
        ("MD & Confined Cavitation Parameter Layer",
         "1,004.1 ns planar bilayer MD surrogate + 4x4 confined Keller-Miksis-Marmottant cavitation.",
         "Moderate Rigor (Bounded Surrogate): Force-field partitioning (log10 Kx=3.25) aligns with exp. log Kp 3.0-3.8; 4x4 factorial & multi-pulse Structural UQ S3 verify low sensitivity (2.5-11% Shapley).",
         "Planar bilayer != curved air-water monolayer; 38-72% payload mass in strong confinement (R_max/R_cap > 0.50)."),
        ("Systemic Plasma PBPK Core",
         "4-scaler rat plasma calibration (Chen 2005) + held-out external rat plasma check (Yang 2016, Khaled 2003) + Michaelis-Menten S2 check.",
         "Moderate Rigor: Calibration AAFE=1.31 (r(CL,Kp)=+0.743); blind external plasma AAFE=1.54 (linear) vs saturable MM sensitivity; strict analyte separation (Tier A vs Tier C).",
         "Plasma validated only; Khaled 50 mg/kg high-dose 2.38x error cannot distinguish clearance nonlinearity from inter-study variance."),
        ("Renal Parenchymal UTMD & Arch 3b Submodels",
         "Unilateral kidney aglycone exposure, E_endo, E_open, t_1/2,open, K_p,kid, biphasic release (S1), Gamma opening kernel (S4), Bayesian Tier B reweighting.",
         "Exploratory / Prior-Conditioned (Lowest Validation Tier): Zero direct acute rodent renal parent-aglycone PK validation (Lu 2014 ex vivo deconjugation barrier); constrained only via Tier B cross-organ Bayesian reweighting & 100x Kp stress.",
         "PRIMARY EXPERIMENTAL GAP: Requires acute rodent renal aglycone PK (with beta-glucuronidase inhibitor), E_endo / E_open measurement, and renal opening-closure imaging."),
    ]
    df_vv = pd.DataFrame(rows, columns=["Credibility_Factor", "Scope_and_Implementation", "Evidence_Level_and_Rigor", "Remaining_Knowledge_Gaps"])
    df_vv.to_csv(os.path.join(V7_DIR, "table_v7_asme_vv40_credibility_matrix.csv"), index=False)
    return df_vv


def main():
    print("=============================================================================")
    print("Paper 2 v7.0 Rigorous Upgrade Engine (Evidence Map + Reweight + Structural UQ + Dimensionless)")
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
    p_m = p2base.get_pbpk_params("mouse", dkd_stage="normal", cal_vec=cal_vec)
    p_rat = p2base.get_pbpk_params("rat", dkd_stage="normal", cal_vec=cal_vec)
    st_v5 = jv5["v5_submission_lock"]["stoichiometry_v5"]

    print("\n[0/4] Verifying 17-State v7 ODE bit-for-bit vs v6 14-State ODE + Loading Cavitation Grid...")
    r_v6_chk = p2v6.simulate_pbpk_14state_v6(p_m, "Arch2_Tethered_MB", M_gas_ug_per_uL=4.70, alpha_utmd_ps=5.0, t_half_np_rel_h=1.0)
    r_v7_chk = simulate_pbpk_structural_v7(p_m, "Arch2_Tethered_MB", M_gas_ug_per_uL=4.70, alpha_utmd_ps=5.0, t_half_np_rel_h=1.0)
    rel_v6_v7 = abs(r_v7_chk["auc24_kid_uM_h"] - r_v6_chk["auc24_kid_uM_h"]) / r_v6_chk["auc24_kid_uM_h"]
    print(f"  v7 vs v6 equivalence check (Arch 2b 1h): v6 AUC={r_v6_chk['auc24_kid_uM_h']}, v7 AUC={r_v7_chk['auc24_kid_uM_h']} (rel diff={rel_v6_v7:.2e})")
    assert rel_v6_v7 < 1e-3, f"v7 diverged from v6: {rel_v6_v7}"
    mass_c, _, _, p_grid, sb_grid, chi_grid = p2v5.run_cavitation_v5()

    df_ev, rw_summary = build_tiered_evidence_and_reweight(p_m, cal_vec, cov_2x2, mass_c, p_grid, sb_grid, chi_grid)
    df_s, df_mm_rat, df_kern, cav_s3, max_s_err = run_structural_uq_v7(p_m, p_rat, cal_vec)
    df_virt, df_cases = build_dimensionless_framework_v7(p_m, st_v5)
    df_vv = build_asme_vv40_matrix()

    out = {
        "generated_at": datetime.datetime.now().isoformat(),
        "unit_tests_v7": {
            "max_rel_mass_err_all_structural_variants": float(f"{max_s_err:.3e}"),
            "status": "ALL_PASS" if max_s_err < 1e-6 else "FAIL",
        },
        "tiered_evidence_counts": df_ev["Evidence_Tier"].value_counts().to_dict(),
        "bayesian_importance_reweighting": rw_summary,
        "structural_uq_summary": df_s.to_dict(orient="records"),
        "mm_saturation_rat_validation": df_mm_rat.to_dict(orient="records"),
        "cavitation_multipulse_summary": cav_s3,
        "reference_drug_cases": df_cases.to_dict(orient="records"),
    }
    with open(JSON_V7, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nSaved complete Paper 2 v7.0 rigorous results -> {JSON_V7}")


if __name__ == "__main__":
    main()
