#!/usr/bin/env python3
"""
Paper 2 v5.0 Final Submission-Lock Unified Engine:
  - 14-state 24-h closed-mass-balance ODE adding State 13 (A_liv_np: hepatic RES NP depot releasing at k_rel)
  - Physically consistent NP pre-US plasma leakage: for solid-core NP-MB, k_mb_leak = gamma_plasma * k_rel
    (gamma_plasma ~ LogU[0.5, 2.0]); for monolayer/liposome/burst, albumin-sink desorption (10 s - 5.8 h)
  - Strictly non-overlapping release priors:
      (1) Idealized Free-Drug Burst Ceiling (0 h, non-PLGA)
      (2) Rapid/Triggered NP Release (5-60 min)
      (3) Sustained PLGA Release (2-48 h, Anwer 2016 literature timescale)
  - BOTH unvalidated E_endo scenarios side-by-side:
      Contextual (2-15%, informed by Burke 2011 muscle %ID/g context) AND Wide (5-50%)
  - Kinetics-independent single-kidney mass-conservation bounds for BOTH denominators:
      whole-kidney parenchyma (0.1806 mL) AND renal interstitium (0.0397 mL = 22%)
  - BOTH packing benchmarks: assumed 55% RSA (8.12 ug/uL) AND 90.7% HCP geometric bound (13.39 ug/uL)
  - Unified f_u,med = 0.233 nominal (from 20 g/L FBS albumin = 5% of 40 g/L human plasma; MC U[0.10, 0.30])
  - Restored Oral_Free (50 mg/kg) + Polydisperse Arch 1 Monolayer & Arch 2a Lipo-MB PBPK exposures
  - Sustained-duration metric (T > C_thresh over 24 h) AND Equal-Renal-AUC IV_Free Equivalent Dose (D_IV,eq)
  - Strong-confinement audit reporting BOTH bubble-number fraction AND payload-mass fraction > 0.50
  - Symmetric Free-Like IV + Blank MB/US vs. Dose-Matched Free-Like IV (10 & 14.5 mg/kg)
"""
import os
import sys
import json
import datetime
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.stats import spearmanr, norm, beta as beta_dist

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(BASE_DIR, "02_scripts")
OUT_TABLES = os.path.join(BASE_DIR, "03_results_tables")
JSON_PATH = os.path.join(OUT_TABLES, "results_paper2.json")

sys.path.insert(0, SCRIPTS_DIR)
import step2_paper2_cavitation_and_pbpk_v2 as p2base
import step4_paper2_v3_coupled_13state_uq as p2v3

MW_QUE = 302.24
NA = 6.02214076e23
A_LIPID_NM2 = 0.50
R_CAP_UM = 4.25
R_MIN_UM, R_MAX_UM = 0.60, 2.50
R_MED_UM, SIGMA_LNR = 1.25, 0.35
V_GAS_PRECLIN_UL = 4.090615434  # 163.6 uL/kg gas in 25 g mouse
RSA_PCT = 55.0
HCP_PCT = 90.69  # pi / (2 * sqrt(3))
PLGA_RHO = 1.20
NP_100_FG = (4.0 / 3.0) * np.pi * (50e-7) ** 3 * PLGA_RHO * 1e15   # 0.6283 fg
NP_150_FG = (4.0 / 3.0) * np.pi * (75e-7) ** 3 * PLGA_RHO * 1e15   # 2.1206 fg
NP_100_AREA = np.pi * (0.05) ** 2   # 0.007854 um^2
NP_150_AREA = np.pi * (0.075) ** 2  # 0.017671 um^2
FU_MED_NOM = 1.0 / (1.0 + 0.05 * 65.67)  # 0.23346 -> unified 0.233!


def get_quad(n_quad=24):
    q = (np.arange(n_quad) + 0.5) / n_quad
    return np.clip(np.exp(np.log(R_MED_UM) + SIGMA_LNR * norm.ppf(q)), R_MIN_UM, R_MAX_UM)


def compute_stoichiometry_v5(v_kid_irrad_mL=0.1806, int_frac=0.22):
    q_hi = (np.arange(100000) + 0.5) / 100000.0
    r_hi = np.clip(np.exp(np.log(R_MED_UM) + SIGMA_LNR * norm.ppf(q_hi)), R_MIN_UM, R_MAX_UM)
    e_r2 = float(np.mean(r_hi ** 2))
    e_r3 = float(np.mean(r_hi ** 3))
    r32 = e_r3 / e_r2
    e_v_fL = (4.0 / 3.0) * np.pi * e_r3
    v_125_fL = (4.0 / 3.0) * np.pi * (R_MED_UM ** 3)
    area_125 = 4.0 * np.pi * (R_MED_UM ** 2)
    sauter_fac = R_MED_UM / r32

    def mono_gas(r_eff, x_mol):
        n_lip = (3.0 / r_eff) * 1e15 / A_LIPID_NM2
        return (x_mol * n_lip / NA) * MW_QUE * 1e6

    m_mono_10_poly = mono_gas(r32, 0.10)
    m_mono_5_poly = mono_gas(r32, 0.05)
    tot_mono_ug = V_GAS_PRECLIN_UL * m_mono_10_poly

    v_int_mL = v_kid_irrad_mL * int_frac  # 0.03973 mL
    c_100_whole = (tot_mono_ug * 1e3) / (MW_QUE * v_kid_irrad_mL)
    c_100_int = (tot_mono_ug * 1e3) / (MW_QUE * v_int_mL)

    c_unb_46p6 = 10.0 * FU_MED_NOM / 0.05  # 46.69 uM (unified f_u,med=0.233, f_u,tis=0.05)

    # Packing ceilings (55% RSA & 90.7% HCP)
    def pack_gas(cov_pct, np_area, np_fg, wt_frac):
        n_125 = (cov_pct / 100.0) * area_125 / np_area
        fg_125 = n_125 * np_fg * wt_frac
        return round((fg_125 / v_125_fL) * sauter_fac, 2), int(round(n_125)), round(fg_125, 1)

    rsa_100_10, rsa_n100, rsa_fg100 = pack_gas(RSA_PCT, NP_100_AREA, NP_100_FG, 0.10)
    hcp_100_10, hcp_n100, hcp_fg100 = pack_gas(HCP_PCT, NP_100_AREA, NP_100_FG, 0.10)
    rsa_150_5, rsa_n150, rsa_fg150 = pack_gas(RSA_PCT, NP_150_AREA, NP_150_FG, 0.05)
    hcp_150_5, hcp_n150, hcp_fg150 = pack_gas(HCP_PCT, NP_150_AREA, NP_150_FG, 0.05)

    m_lipo_poly = (5.99 / v_125_fL) * sauter_fac
    m_comp50_poly = (50.0 / v_125_fL) * sauter_fac
    m_burke_150_5 = (518.0 * NP_150_FG * 0.05 / v_125_fL) * sauter_fac

    # Static strong-confinement tail: BOTH bubble-number fraction AND payload-mass fraction (L proportional to R^2)!
    w_mass = (r_hi ** 2) / np.sum(r_hi ** 2)
    static_wall_num_pct = float(100.0 * np.mean(r_hi > 0.5 * R_CAP_UM))
    static_wall_mass_pct = float(100.0 * np.sum(w_mass[r_hi > 0.5 * R_CAP_UM]))

    return {
        "Sauter_R32_um": round(r32, 3),
        "N_MB_poly_at_4p09uL": f"{(V_GAS_PRECLIN_UL * 1e9) / e_v_fL:.3e}",
        "V_kid_whole_mL": round(v_kid_irrad_mL, 4),
        "V_kid_interstitial_mL": round(v_int_mL, 4),
        "static_R0_gt_0p5Rcap_num_pct": round(static_wall_num_pct, 2),
        "static_R0_gt_0p5Rcap_mass_pct": round(static_wall_mass_pct, 2),
        "mono_10mol_poly_ug_uL": round(m_mono_10_poly, 3),
        "mono_5mol_poly_ug_uL": round(m_mono_5_poly, 3),
        "total_mono_10mol_ug": round(tot_mono_ug, 3),
        "kinetics_independent_bounds": {
            "whole_kidney_100pct_Cmax_uM": round(c_100_whole, 2),
            "whole_kidney_req_dep_pct_10_25_46p7uM": [
                round(100.0 * 10.0 / c_100_whole, 1),
                round(100.0 * 25.0 / c_100_whole, 1),
                round(100.0 * c_unb_46p6 / c_100_whole, 1),
            ],
            "interstitial_100pct_Cmax_uM": round(c_100_int, 2),
            "interstitial_req_dep_pct_10_25_46p7uM": [
                round(100.0 * 10.0 / c_100_int, 1),
                round(100.0 * 25.0 / c_100_int, 1),
                round(100.0 * c_unb_46p6 / c_100_int, 1),
            ],
        },
        "capacities_ug_per_uL": {
            "Monolayer_10mol": round(m_mono_10_poly, 3),
            "Lipo_MB": round(m_lipo_poly, 3),
            "NP_MB_Comparator_50fgRef": round(m_comp50_poly, 2),
            "Burke_518x150nm_5wt": round(m_burke_150_5, 2),
            "RSA_55pct_100nm_10wt": rsa_100_10,
            "HCP_90p7pct_100nm_10wt": hcp_100_10,
            "RSA_55pct_150nm_5wt": rsa_150_5,
            "HCP_90p7pct_150nm_5wt": hcp_150_5,
        },
        "packing_counts_at_1p25um": {
            "RSA_55_100nm": {"N": rsa_n100, "fg_10wt": rsa_fg100},
            "HCP_90p7_100nm": {"N": hcp_n100, "fg_10wt": hcp_fg100},
            "RSA_55_150nm": {"N": rsa_n150, "fg_5wt": rsa_fg150},
            "HCP_90p7_150nm": {"N": hcp_n150, "fg_5wt": hcp_fg150},
        },
        "unified_fu_med_proxy": {
            "nominal": round(FU_MED_NOM, 3),
            "mc_prior": [0.10, 0.30],
            "unbound_at_10uM_uM": round(10.0 * FU_MED_NOM, 2),
            "equiv_renal_total_at_fu0p05_uM": round(c_unb_46p6, 1),
        },
        "FDA_Definity_25g_mouse": {
            "susp_uL": 0.25, "max_MB": "3.00e+06", "gas_uL": 0.0375,
            "gas_uL_per_kg": 1.5, "preclin_over_Definity": 109.1
        }
    }


def _cav_worker_v5(args):
    sb_mN, ch_Nm, rq, p_grid = args
    w = (rq ** 2) / np.sum(rq ** 2)
    f_mass, f_lowconf_totden, f_wall_num, f_wall_mass = [], [], [], []
    for pm in p_grid:
        res = [p2v3.solve_bubble_fast(pm, r * 1e-6, sb_mN * 1e-3, ch_Nm, n_cycles=5) for r in rq]
        ru = np.array([1.0 if x[0] else 0.0 for x in res])
        wl = np.array([1.0 if (x[1] / R_CAP_UM) > 0.50 else 0.0 for x in res])
        f_mass.append(float(np.sum(w * ru)))
        # Denominator explicitly = TOTAL population payload mass!
        f_lowconf_totden.append(float(np.sum(w * ru * (1.0 - wl))))
        f_wall_num.append(float(np.mean(wl)))
        f_wall_mass.append(float(np.sum(w * wl)))
    return sb_mN, ch_Nm, f_mass, f_lowconf_totden, f_wall_num, f_wall_mass


def run_cavitation_v5():
    rq = get_quad(24)
    sb_grid = [36.0, 45.0, 55.0, 72.0]
    chi_grid = [0.08, 0.12, 0.25, 0.55]
    p_grid = [0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.22, 0.26, 0.30, 0.35, 0.45]
    tasks = [(sb, ch, rq, p_grid) for sb in sb_grid for ch in chi_grid]
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
        res = list(ex.map(_cav_worker_v5, tasks))
    mass_c = {(r[0], r[1]): r[2] for r in res}
    lowc_c = {(r[0], r[1]): r[3] for r in res}
    wnum_c = {(r[0], r[1]): r[4] for r in res}
    wmas_c = {(r[0], r[1]): r[5] for r in res}
    # Summary of strong-confinement number vs payload-mass fractions at canonical (55, 0.08)
    w_summary = {}
    for pm in [0.10, 0.12, 0.16, 0.18, 0.22, 0.26]:
        idx = p_grid.index(pm)
        w_summary[f"{pm:.2f}MPa"] = {
            "wall_bubble_num_pct": round(100.0 * wnum_c[(55.0, 0.08)][idx], 1),
            "wall_payload_mass_pct": round(100.0 * wmas_c[(55.0, 0.08)][idx], 1),
            "f_rupt_mass": round(mass_c[(55.0, 0.08)][idx], 3),
            "f_rupt_lowconf_totden": round(lowc_c[(55.0, 0.08)][idx], 3),
        }
    return mass_c, lowc_c, w_summary, p_grid, sb_grid, chi_grid


# =============================================================================
# 14-STATE 24-H CLOSED-MASS-BALANCE ODE (STATE 13 = A_liv_np HEPATIC RES DEPOT!)
# =============================================================================
def simulate_pbpk_14state_v5(
    params,
    architecture="Arch2_Tethered_MB",
    dose_mg_kg=1.0,
    v_gas_uL=V_GAS_PRECLIN_UL,
    M_gas_ug_per_uL=None,
    f_payload_transfer=0.80,
    E_endo=0.15,
    alpha_utmd_ps=5.0,
    k_mb_leak=0.12,
    t_half_np_rel_h=0.0,
    gamma_plasma_leak=1.0,       # For solid-core NP-MB (t_half>0): k_mb_leak = gamma_plasma_leak * k_rel!
    res_to_liver_frac=0.50,      # RES-associated hepatic-release scenario (0 / 0.5 / 1.0)
    us_duration_min=3.0,
    tau_close_min=15.0,
    t_end_h=24.0,
    n_pts=200,
):
    """
    14-state closed-mass-balance ODE (t = 0..24 h):
      0: A_gut_lumen      5: A_kid_irrad_int   10: A_eliminated
      1: A_liver_agly     6: A_kid_irrad_cell  11: A_kid_irrad_np  (captured intact NPs)
      2: A_plasma_agly    7: A_kid_unirr_int   12: A_np_circ       (uncaptured circ. NPs)
      3: A_conj_systemic  8: A_kid_unirr_cell  13: A_liv_np        (RES hepatic NP depot!)
      4: A_mb_payload     9: A_rest_agly
    """
    p = params.copy()
    y0 = np.zeros(14)
    fa_eff, fg_eff = p["fa"], p["fg"]
    is_us_mb = False
    is_us_ps = False
    use_np = (t_half_np_rel_h > 1e-6) and (architecture in ("Arch1_Monolayer_MB", "Arch2_Tethered_MB"))
    k_np_rel = np.log(2.0) / t_half_np_rel_h if use_np else 0.0
    k_np_circ_res = np.log(2.0) / 0.50  # 30-min RES clearance half-life for uncaptured circulating NPs

    # Physically coupled plasma leakage for solid-core NP-MB!
    if use_np:
        p["k_mb_leak"] = float(gamma_plasma_leak * k_np_rel)
    else:
        p["k_mb_leak"] = float(k_mb_leak)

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
    elif architecture == "Arch3_FreeLikeIV_BlankMB":
        total_nmol = (dose_mg_kg * p["bw"] * 1000.0 / MW_QUE) * 1000.0
        y0[2] = total_nmol
        is_us_ps = True
    else:
        raise ValueError(architecture)

    t_us_h = us_duration_min / 60.0
    tau_close_h = tau_close_min / 60.0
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

    def ode_rhs(t, y):
        a_gut, a_liv, a_pl, a_conj, a_mb, a_kii, a_kic, a_kui, a_kuc, a_rest, a_elim, a_np_kid, a_np_circ, a_np_liv = np.maximum(y, 0.0)
        c_pl = a_pl / p["v_plasma"]
        c_liv_v = a_liv / (p["v_liver"] * p["kp_liver"])
        c_rest_v = a_rest / (p["v_rest"] * p["kp_rest"])
        c_mb = a_mb / p["v_plasma"]
        c_kii = a_kii / (v_ki_int * p["kp_kid"])
        c_kui = a_kui / (v_ku_int * p["kp_kid"])

        flux_abs = p["ka"] * a_gut
        flux_gut_portal = flux_abs * fg_eff
        flux_gut_conj = flux_abs * (1.0 - fg_eff)

        if is_us_ps:
            if t <= t_us_h:
                us_on = 1.0
                ps_gain = 1.0 + alpha_utmd_ps * (1.0 - np.exp(-t / 0.008))
            else:
                us_on = 0.0
                ps_gain = 1.0 + alpha_utmd_ps * np.exp(-(t - t_us_h) / tau_close_h)
        else:
            us_on = 0.0
            ps_gain = 1.0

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
            da_np_kid = flux_burst_paren - flux_np_kid_rel
            da_np_circ = flux_burst_vasc - flux_np_circ_rel - flux_np_circ_res
            c_kv_ir = (q_ki * c_pl + ps_ki_eff * c_kii) / (q_ki + ps_ki_eff)
            flux_vasc_to_kii = ps_ki_eff * (c_kv_ir - c_kii) + flux_np_kid_rel

            # Hepatic RES NP depot releases free aglycone at the SAME rate k_np_rel!
            tot_res = flux_mb_res + flux_np_circ_res
            res_to_liv_np = res_to_liver_frac * tot_res
            res_bypass = (1.0 - res_to_liver_frac) * tot_res
            flux_np_liv_rel = k_np_rel * a_np_liv
            da_np_liv = res_to_liv_np - flux_np_liv_rel
            liv_res_input = flux_np_liv_rel
        else:
            flux_np_circ_rel = 0.0
            flux_np_circ_res = 0.0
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
        flux_vasc_to_kui = ps_ku_eff * (c_kv_un - c_kui)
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

    t_eval = np.concatenate([np.linspace(0.0, 0.5, 70, endpoint=False),
                             np.linspace(0.5, 4.0, 60, endpoint=False),
                             np.linspace(4.0, t_end_h, max(50, n_pts - 130))])
    sol = solve_ivp(ode_rhs, (0.0, t_end_h), y0, method="BDF", t_eval=t_eval, rtol=1.5e-4, atol=1e-6)
    t_h = sol.t
    mass_err = float(np.max(np.abs(np.sum(sol.y, axis=0) - total_nmol)) / max(total_nmol, 1e-12))

    c_kid = (sol.y[5] + sol.y[6]) / (f_ir * p["v_kid_tis"]) / 1000.0
    c_int = sol.y[5] / v_ki_int / 1000.0
    c_liv = sol.y[1] / p["v_liver"] / 1000.0
    c_pl = sol.y[2] / p["v_plasma"] / 1000.0

    auc_k = float(np.trapezoid(c_kid, t_h))
    auc_l = float(np.trapezoid(c_liv, t_h))
    auc_p = float(np.trapezoid(c_pl, t_h))
    dt = np.diff(t_h)
    t_above = {}
    for thr in [0.5, 1.0, 2.5, 5.0, 10.0]:
        t_above[f"T_gt_{thr}uM_h"] = round(float(np.sum(dt * (0.5 * (c_kid[:-1] >= thr) + 0.5 * (c_kid[1:] >= thr)))), 2)

    return {
        "dose_mg_kg": round(float(dose_mg_kg), 4),
        "mass_err": mass_err,
        "cmax_kid_uM": round(float(np.max(c_kid)), 4),
        "cmax_int_uM": round(float(np.max(c_int)), 4),
        "auc24_kid_uM_h": round(auc_k, 4),
        "auc24_liv_uM_h": round(auc_l, 4),
        "auc24_pl_uM_h": round(auc_p, 4),
        "rti_liv_24h": round(auc_k / max(auc_l, 1e-9), 2),
        "t_above_h": t_above,
    }


def _mc_chunk_v5(args):
    (cal_vec, cl_a, kp_a, kp_ex_a, e_a, fpay_a, alpha_a, kl_a, th_a, gam_a, res_f, arch, dose_val, m_ref) = args
    n = len(cl_a)
    ck, ak, al, ap, t1 = np.empty(n), np.empty(n), np.empty(n), np.empty(n), np.empty(n)
    for i in range(n):
        p_i = p2base.get_pbpk_params("mouse", dkd_stage="normal",
                                     cal_vec=[float(cl_a[i]), float(kp_a[i]), cal_vec[2], cal_vec[3]])
        p_i["kp_kid"] *= float(kp_ex_a[i])
        if arch == "Arch2_Tethered_MB":
            r = simulate_pbpk_14state_v5(
                p_i, "Arch2_Tethered_MB", v_gas_uL=V_GAS_PRECLIN_UL, M_gas_ug_per_uL=m_ref,
                f_payload_transfer=float(fpay_a[i]), E_endo=float(e_a[i]), alpha_utmd_ps=float(alpha_a[i]),
                k_mb_leak=float(kl_a[i]), t_half_np_rel_h=float(th_a[i]), gamma_plasma_leak=float(gam_a[i]),
                res_to_liver_frac=res_f, t_end_h=24.0, n_pts=140
            )
        elif arch == "Arch3_FreeLikeIV_BlankMB":
            r = simulate_pbpk_14state_v5(
                p_i, "Arch3_FreeLikeIV_BlankMB", dose_mg_kg=float(dose_val),
                alpha_utmd_ps=float(alpha_a[i]), res_to_liver_frac=res_f, t_end_h=24.0, n_pts=140
            )
        else:
            r = simulate_pbpk_14state_v5(
                p_i, "IV_Free", dose_mg_kg=float(dose_val), res_to_liver_frac=res_f, t_end_h=24.0, n_pts=140
            )
        ck[i], ak[i], al[i], ap[i], t1[i] = r["cmax_kid_uM"], r["auc24_kid_uM_h"], r["auc24_liv_uM_h"], r["auc24_pl_uM_h"], r["t_above_h"]["T_gt_1.0uM_h"]
    return ck, ak, al, ap, t1


def exact_ci(flags):
    flags = np.asarray(flags, dtype=int)
    n, k = len(flags), int(np.sum(flags))
    if k == 0:
        ub = 100.0 * (1.0 - 0.05 ** (1.0 / n))
        return {"k_of_N": f"0/{n}", "pct": 0.0, "ci95": f"< {ub:.2f}% (1-sided 95% MC UB)"}
    lo = 100.0 * beta_dist.ppf(0.025, k, n - k + 1)
    hi = 100.0 * beta_dist.ppf(0.975, k + 1, n - k)
    return {"k_of_N": f"{k}/{n}", "pct": round(100.0 * k / n, 2), "ci95": f"{lo:.1f}–{hi:.1f}%"}


def run_mc_v5(cal_vec, cov_2x2, mass_c, lowc_c, p_grid, sb_grid, chi_grid, st):
    rng = np.random.default_rng(202705)
    N = 2000
    n_workers = min(8, os.cpu_count() or 4)
    caps = st["capacities_ug_per_uL"]
    m_ref = caps["NP_MB_Comparator_50fgRef"]   # 4.70 ug/uL
    m_mono = caps["Monolayer_10mol"]           # 0.185 ug/uL
    m_rsa = caps["RSA_55pct_100nm_10wt"]       # 8.12 ug/uL
    m_hcp = caps["HCP_90p7pct_100nm_10wt"]     # 13.39 ug/uL

    draws_cal = rng.multivariate_normal([cal_vec[0], cal_vec[1]], cov_2x2, size=N)
    cl_a = np.clip(draws_cal[:, 0], 0.20, 1.50)
    kp_a = np.clip(draws_cal[:, 1], 0.35, 3.00)
    kp_nom = np.exp(rng.normal(0.0, 0.30, size=N))
    kp_100x = 10 ** rng.uniform(-1.0, 1.0, size=N)  # 0.1x - 10x

    e_ctx = rng.uniform(0.02, 0.15, size=N)  # Contextual (Burke-informed) unvalidated scenario
    e_wid = rng.uniform(0.05, 0.50, size=N)  # Wide unvalidated scenario
    alpha_a = rng.uniform(0.0, 6.0, size=N)
    kl_burst = np.exp(rng.uniform(np.log(0.12), np.log(np.log(2.0) / (10.0 / 3600.0)), size=N))  # 10s - 5.8h for burst/mono
    gam_pl = np.exp(rng.uniform(np.log(0.5), np.log(2.0), size=N))  # Coupled plasma/tissue matrix ratio for NP-MB!
    fu_tis = rng.uniform(0.015, 0.050, size=N)
    fu_med = rng.uniform(0.10, 0.30, size=N)

    p_in = rng.uniform(0.12, 0.23, size=N)
    sb_a = rng.uniform(45.0, 72.0, size=N)
    chi_a = rng.uniform(0.08, 0.25, size=N)
    eta_a = rng.uniform(0.40, 1.00, size=N)

    def interp(cdict):
        out = np.empty(N)
        for i in range(N):
            s0 = max(s for s in sb_grid if s <= sb_a[i]) if sb_a[i] >= sb_grid[0] else sb_grid[0]
            s1 = min(s for s in sb_grid if s >= sb_a[i]) if sb_a[i] <= sb_grid[-1] else sb_grid[-1]
            c0 = max(c for c in chi_grid if c <= chi_a[i]) if chi_a[i] >= chi_grid[0] else chi_grid[0]
            c1 = min(c for c in chi_grid if c >= chi_a[i]) if chi_a[i] <= chi_grid[-1] else chi_grid[-1]
            ws = 0.0 if s1 == s0 else (sb_a[i] - s0) / (s1 - s0)
            wc = 0.0 if c1 == c0 else (chi_a[i] - c0) / (c1 - c0)
            v00 = float(np.interp(p_in[i], p_grid, cdict[(s0, c0)]))
            v10 = float(np.interp(p_in[i], p_grid, cdict[(s1, c0)]))
            v01 = float(np.interp(p_in[i], p_grid, cdict[(s0, c1)]))
            v11 = float(np.interp(p_in[i], p_grid, cdict[(s1, c1)]))
            out[i] = (1 - ws) * (1 - wc) * v00 + ws * (1 - wc) * v10 + (1 - ws) * wc * v01 + ws * wc * v11
        return out

    f_mass = interp(mass_c)
    f_lowc = interp(lowc_c)
    fpay_mass = f_mass * eta_a
    fpay_lowc = f_lowc * eta_a

    # STRICTLY NON-OVERLAPPING RELEASE PRIORS!
    th_0 = np.zeros(N)
    th_rapid = np.exp(rng.uniform(np.log(5.0 / 60.0), np.log(1.0), size=N))    # 5 - 60 min (non-overlapping!)
    th_sust = np.exp(rng.uniform(np.log(2.0), np.log(48.0), size=N))           # 2 - 48 h (sustained PLGA!)

    def eval_arm(lbl, kp_ex, e_a, fpay, th_a, arch="Arch2_Tethered_MB", dose_v=1.0):
        chunks = []
        step = N // n_workers
        for w in range(n_workers):
            s, e = w * step, (N if w == n_workers - 1 else (w + 1) * step)
            chunks.append((cal_vec, cl_a[s:e], kp_a[s:e], kp_ex[s:e], e_a[s:e], fpay[s:e],
                           alpha_a[s:e], kl_burst[s:e], th_a[s:e], gam_pl[s:e], 0.50, arch, dose_v, m_ref))
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            res = list(ex.map(_mc_chunk_v5, chunks))
        return tuple(np.concatenate([r[k] for r in res]) for k in range(5))

    # Dose-matched IV_Free at exact comparator dose (0.7689 mg/kg) for equal-exposure & gain ratios!
    d_comp = (V_GAS_PRECLIN_UL * m_ref * 1e-3) / 0.025
    ck_ivm, ak_ivm, al_ivm, ap_ivm, _ = eval_arm("IV_matched", kp_nom, e_wid, fpay_mass, th_0, "IV_Free", d_comp)

    def summarize(lbl, kp_ex, e_a, fpay, th_a):
        ck, ak, al, ap, t1 = eval_arm(lbl, kp_ex, e_a, fpay, th_a)
        m10 = m_ref * (10.0 / np.maximum(ck, 1e-9))
        m25 = m_ref * (25.0 / np.maximum(ck, 1e-9))
        c_unb = 10.0 * (fu_med / fu_tis)
        munb = m_ref * (c_unb / np.maximum(ck, 1e-9))
        mauc = m_ref * (240.0 / np.maximum(ak, 1e-9))
        rti = ak / np.maximum(al, 1e-9)
        g_cmax = ck / np.maximum(ck_ivm, 1e-9)
        g_auc = ak / np.maximum(ak_ivm, 1e-9)
        # Equal-renal-AUC IV_Free equivalent dose (mg/kg) & liver AUC ratio (IV_eq / UTMD)!
        d_iv_eq = d_comp * g_auc
        liv_ratio_eq = (al_ivm * g_auc) / np.maximum(al, 1e-9)

        fg_per_ug_uL = 50.0 / m_ref
        med_m10 = float(np.median(m10))
        eq_n100 = int(round((med_m10 * fg_per_ug_uL) / (NP_100_FG * 0.10)))
        eq_cov = round(100.0 * eq_n100 * NP_100_AREA / (4.0 * np.pi * R_MED_UM ** 2), 1)
        out = {
            "Prior_Regime": lbl,
            "Mcrit_10uM": {"med": round(med_m10, 2), "p05": round(float(np.percentile(m10, 5)), 2),
                           "p95": round(float(np.percentile(m10, 95)), 2),
                           "UI90_ratio": round(float(np.percentile(m10, 95) / np.percentile(m10, 5)), 1)},
            "Mcrit_25uM_med": round(float(np.median(m25)), 1),
            "Mcrit_unb_med_UI90": [round(float(np.median(munb)), 1), round(float(np.percentile(munb, 5)), 1), round(float(np.percentile(munb, 95)), 1)],
            "Mcrit_auc240_med": round(float(np.median(mauc)), 1),
            "Equiv_100nm_10wt_cov_pct": eq_cov,
            "Equiv_100nm_N": eq_n100,
            "Attain_Mono_0p185": exact_ci(m10 <= m_mono),
            "Attain_Comp_4p70": exact_ci(m10 <= m_ref),
            "Attain_RSA55_8p12": exact_ci(m10 <= m_rsa),
            "Attain_HCP91_13p39": exact_ci(m10 <= m_hcp),
            "Attain_Comp_unb": exact_ci(munb <= m_ref),
            "Attain_Comp_auc240": exact_ci(mauc <= m_ref),
            "Cmax_gain_vs_IV_med_UI90": [round(float(np.median(g_cmax)), 2), round(float(np.percentile(g_cmax, 5)), 2), round(float(np.percentile(g_cmax, 95)), 2)],
            "AUC_gain_vs_IV_med_UI90": [round(float(np.median(g_auc)), 2), round(float(np.percentile(g_auc, 5)), 2), round(float(np.percentile(g_auc, 95)), 2)],
            "Equal_AUC_IV_dose_mgkg_med_UI90": [round(float(np.median(d_iv_eq)), 1), round(float(np.percentile(d_iv_eq, 5)), 1), round(float(np.percentile(d_iv_eq, 95)), 1)],
            "Equal_AUC_Liv_Sparing_ratio_med_UI90": [round(float(np.median(liv_ratio_eq)), 1), round(float(np.percentile(liv_ratio_eq, 5)), 1), round(float(np.percentile(liv_ratio_eq, 95)), 1)],
            "RTI_24h_med_UI90": [round(float(np.median(rti)), 2), round(float(np.percentile(rti, 5)), 2), round(float(np.percentile(rti, 95)), 2)],
            "T_gt_1uM_h_med_UI90": [round(float(np.median(t1)), 2), round(float(np.percentile(t1, 5)), 2), round(float(np.percentile(t1, 95)), 2)],
        }
        return out, m10, munb

    r_burst_ctx, m10_b_ctx, _ = summarize("Burst_0h_nonPLGA (Contextual E_endo 2-15%)", kp_nom, e_ctx, fpay_mass, th_0)
    r_burst_wid, m10_b_wid, _ = summarize("Burst_0h_nonPLGA (Wide E_endo 5-50%)", kp_nom, e_wid, fpay_mass, th_0)
    r_rapid_ctx, m10_r_ctx, mu_r_ctx = summarize("Rapid_NP_5-60min (Contextual E_endo 2-15%)", kp_nom, e_ctx, fpay_mass, th_rapid)
    r_rapid_wid, m10_r_wid, mu_r_wid = summarize("Rapid_NP_5-60min (Wide E_endo 5-50%)", kp_nom, e_wid, fpay_mass, th_rapid)
    r_sust_ctx, m10_s_ctx, mu_s_ctx = summarize("Sustained_PLGA_2-48h (Contextual E_endo 2-15%)", kp_nom, e_ctx, fpay_mass, th_sust)
    r_sust_wid, m10_s_wid, mu_s_wid = summarize("Sustained_PLGA_2-48h (Wide E_endo 5-50%)", kp_nom, e_wid, fpay_mass, th_sust)
    r_lowc_wid, _, _ = summarize("Rapid_NP_5-60min + LowConf_Only (Wide E_endo)", kp_nom, e_wid, fpay_lowc, th_rapid)
    r_100kp_wid, _, _ = summarize("Rapid_NP_5-60min + 100x_Kp_Stress (0.1x-10x)", kp_100x, e_wid, fpay_mass, th_rapid)

    regimes = [r_burst_ctx, r_burst_wid, r_rapid_ctx, r_rapid_wid, r_sust_ctx, r_sust_wid, r_lowc_wid, r_100kp_wid]

    # Symmetric Free-Like IV + Blank MB/US vs Dose-Matched Free-Like IV (10 & 14.5 mg/kg)
    ck_iv10, ak_iv10, _, _, _ = eval_arm("IV10", kp_nom, e_wid, fpay_mass, th_0, "IV_Free", 10.0)
    ck_a310, ak_a310, _, _, _ = eval_arm("A3_10", kp_nom, e_wid, fpay_mass, th_0, "Arch3_FreeLikeIV_BlankMB", 10.0)
    ck_iv145, ak_iv145, al_iv145, _, _ = eval_arm("IV145", kp_nom, e_wid, fpay_mass, th_0, "IV_Free", 14.5)
    ck_a3145, ak_a3145, al_a3145, _, _ = eval_arm("A3_145", kp_nom, e_wid, fpay_mass, th_0, "Arch3_FreeLikeIV_BlankMB", 14.5)
    c_unb = 10.0 * (fu_med / fu_tis)
    g_a3_cm = ck_a3145 / np.maximum(ck_iv145, 1e-9)
    g_a3_au = ak_a3145 / np.maximum(ak_iv145, 1e-9)
    arch3_vs_iv = {
        "IV_10_Cmax": [round(float(np.median(ck_iv10)), 2), round(float(np.percentile(ck_iv10, 5)), 2), round(float(np.percentile(ck_iv10, 95)), 2)],
        "A3_10_Cmax": [round(float(np.median(ck_a310)), 2), round(float(np.percentile(ck_a310, 5)), 2), round(float(np.percentile(ck_a310, 95)), 2)],
        "A3_10_attain10": exact_ci(ck_a310 >= 10.0),
        "IV_10_attain10": exact_ci(ck_iv10 >= 10.0),
        "IV_14p5_Cmax": [round(float(np.median(ck_iv145)), 2), round(float(np.percentile(ck_iv145, 5)), 2), round(float(np.percentile(ck_iv145, 95)), 2)],
        "A3_14p5_Cmax": [round(float(np.median(ck_a3145)), 2), round(float(np.percentile(ck_a3145, 5)), 2), round(float(np.percentile(ck_a3145, 95)), 2)],
        "A3_14p5_attain10": exact_ci(ck_a3145 >= 10.0),
        "IV_14p5_attain10": exact_ci(ck_iv145 >= 10.0),
        "A3_14p5_attain_unb": exact_ci(ck_a3145 >= c_unb),
        "US_net_Cmax_gain": [round(float(np.median(g_a3_cm)), 2), round(float(np.percentile(g_a3_cm, 5)), 2), round(float(np.percentile(g_a3_cm, 95)), 2)],
        "US_net_AUC_gain": [round(float(np.median(g_a3_au)), 2), round(float(np.percentile(g_a3_au, 5)), 2), round(float(np.percentile(g_a3_au, 95)), 2)],
        "A3_RTI_med_UI90": [round(float(np.median(ak_a3145 / al_a3145)), 2), round(float(np.percentile(ak_a3145 / al_a3145, 5)), 2), round(float(np.percentile(ak_a3145 / al_a3145, 95)), 2)],
    }

    # Global Spearman sensitivity (Sustained PLGA 2-48h Unbound, coupled gamma_plasma!)
    sp = {
        "PLGA Release t_1/2,rel (2-48 h)": round(float(spearmanr(th_sust, mu_s_wid).statistic), 3),
        "Renal Kp Uncertainty": round(float(spearmanr(kp_a * kp_nom, mu_s_wid).statistic), 3),
        "Endothelial Capture E_endo (5-50%)": round(float(spearmanr(e_wid, mu_s_wid).statistic), 3),
        "Tissue Unbound f_u,tis (0.015-0.05)": round(float(spearmanr(fu_tis, mu_s_wid).statistic), 3),
        "Medium Proxy f_u,med (0.10-0.30)": round(float(spearmanr(fu_med, mu_s_wid).statistic), 3),
        "Systemic Clearance Scale": round(float(spearmanr(cl_a, mu_s_wid).statistic), 3),
        "Mass-Weighted f_rupt,mass*eta": round(float(spearmanr(fpay_mass, mu_s_wid).statistic), 3),
        "Plasma/Tissue Release Ratio gamma": round(float(spearmanr(gam_pl, mu_s_wid).statistic), 3),
        "PS Gain alpha_UTMD (0-6)": round(float(spearmanr(alpha_a, mu_s_wid).statistic), 3),
    }

    # Continuous M_crit(C_ref) from 0.25 to 30 uM (including Oral_Free 0.45 uM and Monolayer threshold ~0.8 uM!)
    c_grid = [0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0]
    cr_rows = []
    for cr in c_grid:
        s = cr / 10.0
        cr_rows.append({
            "C_ref_uM": cr,
            "Burst_Wid_Med": round(float(np.median(m10_b_wid * s)), 3),
            "Burst_Wid_P05": round(float(np.percentile(m10_b_wid * s, 5)), 3),
            "Burst_Wid_P95": round(float(np.percentile(m10_b_wid * s, 95)), 3),
            "Rapid_Wid_Med": round(float(np.median(m10_r_wid * s)), 2),
            "Rapid_Wid_P05": round(float(np.percentile(m10_r_wid * s, 5)), 2),
            "Rapid_Wid_P95": round(float(np.percentile(m10_r_wid * s, 95)), 2),
            "Sust_Wid_Med": round(float(np.median(m10_s_wid * s)), 2),
            "Sust_Wid_P05": round(float(np.percentile(m10_s_wid * s, 5)), 2),
            "Sust_Wid_P95": round(float(np.percentile(m10_s_wid * s, 95)), 2),
            "Rapid_Ctx_Med": round(float(np.median(m10_r_ctx * s)), 2),
            "Sust_Ctx_Med": round(float(np.median(m10_s_ctx * s)), 2),
        })
    pd.DataFrame(cr_rows).to_csv(os.path.join(OUT_TABLES, "paper2_v5_Mcrit_Cref_curves.csv"), index=False)

    # Monolayer sufficient C_ref threshold (where median Burst_Wid_Med == 0.185 ug/uL)
    mono_c_thresh = round(10.0 * (m_mono / float(np.median(m10_b_wid))), 2)
    return {
        "n_draws": N,
        "monolayer_sufficient_Cref_uM": mono_c_thresh,
        "prior_sensitivity_table": regimes,
        "arch3_vs_iv_free": arch3_vs_iv,
        "spearman_sustained_unbound": sp,
        "continuous_Mcrit_Cref": cr_rows,
    }


def main():
    print("=================================================================")
    print("Paper 2 v5.0 Submission-Lock 14-State Unified Engine")
    print("=================================================================")
    with open(JSON_PATH, "r", encoding="utf-8") as f:
        j_master = json.load(f)
    cal = j_master["module6_calibration_chen2005"]["fitted_params"]
    cal_vec = [cal["cl_sys_scale"], cal["kp_tis_scale"], cal["v_conj_scale"], cal["cl_conj_scale"]]
    se = j_master["module6_calibration_chen2005"]["param_se"]
    corr = np.array(j_master["module6_calibration_chen2005"]["param_corr_matrix"])
    cov_2x2 = np.array([
        [se["cl_sys_scale"] ** 2, corr[0, 1] * se["cl_sys_scale"] * se["kp_tis_scale"]],
        [corr[0, 1] * se["cl_sys_scale"] * se["kp_tis_scale"], se["kp_tis_scale"] ** 2],
    ])
    p_m = p2base.get_pbpk_params("mouse", dkd_stage="normal", cal_vec=cal_vec)
    v_kid_mL = p_m["f_irrad_kid"] * p_m["v_kid_tis"] * 1000.0

    print("\n[1/4] Stoichiometry, Dual-Denominator Bounds, & RSA/HCP Ceilings...")
    st = compute_stoichiometry_v5(v_kid_mL, 0.22)
    print(f"  Whole-kidney (0.1806 mL) req dep (10/25/46.7 uM): {st['kinetics_independent_bounds']['whole_kidney_req_dep_pct_10_25_46p7uM']}%")
    print(f"  Interstitial (0.0397 mL) req dep (10/25/46.7 uM): {st['kinetics_independent_bounds']['interstitial_req_dep_pct_10_25_46p7uM']}%")
    print(f"  Static R0>0.5Rcap: {st['static_R0_gt_0p5Rcap_num_pct']}% by count | {st['static_R0_gt_0p5Rcap_mass_pct']}% by payload mass")
    print(f"  RSA 55% = {st['capacities_ug_per_uL']['RSA_55pct_100nm_10wt']} ug/uL | HCP 90.7% = {st['capacities_ug_per_uL']['HCP_90p7pct_100nm_10wt']} ug/uL")

    print("\n[2/4] 4x4 Mass-Weighted Cavitation & Strong-Confinement Mass Fraction...")
    mass_c, lowc_c, w_sum, p_grid, sb_grid, chi_grid = run_cavitation_v5()
    print("  Strong-confinement number vs payload-mass %:", json.dumps(w_sum))

    print("\n[3/4] Deterministic 14-State 24-h Comparisons (Oral_Free, Monolayer, Lipo-MB, NP-MB w/ Hepatic NP Depot, Equal-AUC IV Dose)...")
    caps = st["capacities_ug_per_uL"]
    m_comp = caps["NP_MB_Comparator_50fgRef"]
    d_comp = (V_GAS_PRECLIN_UL * m_comp * 1e-3) / 0.025
    r_oral = simulate_pbpk_14state_v5(p_m, "Oral_Free", dose_mg_kg=50.0)
    r_iv_m = simulate_pbpk_14state_v5(p_m, "IV_Free", dose_mg_kg=d_comp)
    r_iv_10 = simulate_pbpk_14state_v5(p_m, "IV_Free", dose_mg_kg=10.0)
    r_mono = simulate_pbpk_14state_v5(p_m, "Arch1_Monolayer_MB", M_gas_ug_per_uL=caps["Monolayer_10mol"], t_half_np_rel_h=0.0, res_to_liver_frac=0.50)
    r_lipo = simulate_pbpk_14state_v5(p_m, "Arch2_Tethered_MB", M_gas_ug_per_uL=caps["Lipo_MB"], t_half_np_rel_h=0.0, res_to_liver_frac=0.50)

    # Unit tests (0 h burst AND 1 h 14-state NP hepatic depot)
    r_u0 = simulate_pbpk_14state_v5(p_m, "Arch2_Tethered_MB", M_gas_ug_per_uL=m_comp, f_payload_transfer=0.0, k_mb_leak=0.0, res_to_liver_frac=0.0)
    r_u1 = simulate_pbpk_14state_v5(p_m, "Arch2_Tethered_MB", M_gas_ug_per_uL=m_comp, t_half_np_rel_h=1.0, res_to_liver_frac=0.50)
    r_u2 = simulate_pbpk_14state_v5(p_m, "Arch2_Tethered_MB", M_gas_ug_per_uL=m_comp, t_half_np_rel_h=0.0, res_to_liver_frac=0.50)
    unit_tests = {
        "max_rel_mass_err_14state_1h": r_u1["mass_err"],
        "max_rel_mass_err_burst_0h": r_u2["mass_err"],
        "linearity_err_pct": round(abs((r_u2["cmax_kid_uM"] / r_mono["cmax_kid_uM"]) / (m_comp / caps["Monolayer_10mol"]) - 1.0) * 100.0, 4),
        "zero_burst_leak_res_cmax": r_u0["cmax_kid_uM"],
    }
    print("  Unit tests:", unit_tests)

    det_rows = [
        {"Arm": "Oral_Free (50 mg/kg, In Vivo Ref)", "Dose_mg_kg": 50.0, "Cmax_uM": r_oral["cmax_kid_uM"],
         "AUC24": r_oral["auc24_kid_uM_h"], "T_gt_0p5h": r_oral["t_above_h"]["T_gt_0.5uM_h"],
         "T_gt_1h": r_oral["t_above_h"]["T_gt_1.0uM_h"], "RTI_24h": r_oral["rti_liv_24h"],
         "Gain_Cmax_IV": "—", "Equal_AUC_IV_mgkg": round(d_comp * (r_oral["auc24_kid_uM_h"] / r_iv_m["auc24_kid_uM_h"]), 2),
         "Mcrit_10_ug_uL": "—"},
        {"Arm": "Free-Like IV (0.77 mg/kg, Matched)", "Dose_mg_kg": round(d_comp, 3), "Cmax_uM": r_iv_m["cmax_kid_uM"],
         "AUC24": r_iv_m["auc24_kid_uM_h"], "T_gt_0p5h": r_iv_m["t_above_h"]["T_gt_0.5uM_h"],
         "T_gt_1h": r_iv_m["t_above_h"]["T_gt_1.0uM_h"], "RTI_24h": r_iv_m["rti_liv_24h"],
         "Gain_Cmax_IV": 1.0, "Equal_AUC_IV_mgkg": round(d_comp, 3), "Mcrit_10_ug_uL": "—"},
        {"Arm": "Free-Like IV (10.0 mg/kg)", "Dose_mg_kg": 10.0, "Cmax_uM": r_iv_10["cmax_kid_uM"],
         "AUC24": r_iv_10["auc24_kid_uM_h"], "T_gt_0p5h": r_iv_10["t_above_h"]["T_gt_0.5uM_h"],
         "T_gt_1h": r_iv_10["t_above_h"]["T_gt_1.0uM_h"], "RTI_24h": r_iv_10["rti_liv_24h"],
         "Gain_Cmax_IV": 1.0, "Equal_AUC_IV_mgkg": 10.0, "Mcrit_10_ug_uL": "—"},
        {"Arm": "Arch 1: Monolayer (0.185 ug/uL, 0 h)", "Dose_mg_kg": r_mono["dose_mg_kg"], "Cmax_uM": r_mono["cmax_kid_uM"],
         "AUC24": r_mono["auc24_kid_uM_h"], "T_gt_0p5h": r_mono["t_above_h"]["T_gt_0.5uM_h"],
         "T_gt_1h": r_mono["t_above_h"]["T_gt_1.0uM_h"], "RTI_24h": r_mono["rti_liv_24h"],
         "Gain_Cmax_IV": round(r_mono["cmax_kid_uM"] / (r_iv_m["cmax_kid_uM"] * (r_mono["dose_mg_kg"] / d_comp)), 1),
         "Equal_AUC_IV_mgkg": round(d_comp * (r_mono["auc24_kid_uM_h"] / r_iv_m["auc24_kid_uM_h"]), 2), "Mcrit_10_ug_uL": 2.42},
        {"Arm": "Arch 2a: Lipo-MB (0.563 ug/uL, 0 h)", "Dose_mg_kg": r_lipo["dose_mg_kg"], "Cmax_uM": r_lipo["cmax_kid_uM"],
         "AUC24": r_lipo["auc24_kid_uM_h"], "T_gt_0p5h": r_lipo["t_above_h"]["T_gt_0.5uM_h"],
         "T_gt_1h": r_lipo["t_above_h"]["T_gt_1.0uM_h"], "RTI_24h": r_lipo["rti_liv_24h"],
         "Gain_Cmax_IV": round(r_lipo["cmax_kid_uM"] / (r_iv_m["cmax_kid_uM"] * (r_lipo["dose_mg_kg"] / d_comp)), 1),
         "Equal_AUC_IV_mgkg": round(d_comp * (r_lipo["auc24_kid_uM_h"] / r_iv_m["auc24_kid_uM_h"]), 2), "Mcrit_10_ug_uL": 2.42},
    ]
    for lbl, th in [("Arch 2b: Burst Ceiling (0 h, non-PLGA)", 0.0),
                    ("Arch 2b: Rapid NP (15 min)", 0.25),
                    ("Arch 2b: Rapid NP (1 h)", 1.0),
                    ("Arch 2b: Sustained PLGA (6 h)", 6.0),
                    ("Arch 2b: Sustained PLGA (24 h)", 24.0)]:
        rr = simulate_pbpk_14state_v5(p_m, "Arch2_Tethered_MB", M_gas_ug_per_uL=m_comp, t_half_np_rel_h=th, res_to_liver_frac=0.50)
        det_rows.append({
            "Arm": lbl, "Dose_mg_kg": rr["dose_mg_kg"], "Cmax_uM": rr["cmax_kid_uM"],
            "AUC24": rr["auc24_kid_uM_h"], "T_gt_0p5h": rr["t_above_h"]["T_gt_0.5uM_h"],
            "T_gt_1h": rr["t_above_h"]["T_gt_1.0uM_h"], "RTI_24h": rr["rti_liv_24h"],
            "Gain_Cmax_IV": round(rr["cmax_kid_uM"] / r_iv_m["cmax_kid_uM"], 2),
            "Equal_AUC_IV_mgkg": round(d_comp * (rr["auc24_kid_uM_h"] / r_iv_m["auc24_kid_uM_h"]), 1),
            "Mcrit_10_ug_uL": round(m_comp * 10.0 / rr["cmax_kid_uM"], 1),
        })
    df_det = pd.DataFrame(det_rows)
    df_det.to_csv(os.path.join(OUT_TABLES, "paper2_v5_deterministic_arms.csv"), index=False)
    print(df_det.to_string(index=False))

    # RES hepatic NP depot routing sensitivity (0 / 50 / 100%) across 0 h, 1 h, 6 h, 24 h
    res_sens = []
    for lbl, th in [("Burst_0h", 0.0), ("Rapid_1h", 1.0), ("PLGA_6h", 6.0), ("PLGA_24h", 24.0)]:
        for rf in [0.0, 0.5, 1.0]:
            rr = simulate_pbpk_14state_v5(p_m, "Arch2_Tethered_MB", M_gas_ug_per_uL=m_comp, t_half_np_rel_h=th, res_to_liver_frac=rf)
            res_sens.append({"Regime": lbl, "RES_Frac": rf, "Cmax": rr["cmax_kid_uM"],
                             "AUC_Kid": rr["auc24_kid_uM_h"], "AUC_Liv": rr["auc24_liv_uM_h"], "RTI_24h": rr["rti_liv_24h"]})
    print("\n  14-State Hepatic RES NP Depot Sensitivity (0 / 50 / 100%):")
    print(pd.DataFrame(res_sens).to_string(index=False))

    print("\n[4/4] Coupled N=2,000 Non-Overlapping MC UQ (Contextual + Wide E_endo, Coupled Leakage, 14-State RES Depot)...")
    mc_v5 = run_mc_v5(cal_vec, cov_2x2, mass_c, lowc_c, p_grid, sb_grid, chi_grid, st)
    for r in mc_v5["prior_sensitivity_table"]:
        m = r["Mcrit_10uM"]
        print(f"  {r['Prior_Regime'][:44]:44s} | M10={m['med']:6.1f} ({m['p05']:4.1f}-{m['p95']:6.1f}) | Cov={r['Equiv_100nm_10wt_cov_pct']:5.1f}% | 4.70={r['Attain_Comp_4p70']['pct']:5.1f}% | RSA={r['Attain_RSA55_8p12']['pct']:5.1f}% | HCP={r['Attain_HCP91_13p39']['pct']:5.1f}% | RTI={r['RTI_24h_med_UI90'][0]:4.1f} | D_IVeq={r['Equal_AUC_IV_dose_mgkg_med_UI90'][0]:4.1f}")
    print("\n  Monolayer sufficient C_ref threshold:", mc_v5["monolayer_sufficient_Cref_uM"], "uM")
    print("  Arch 3 vs Dose-Matched IV:", json.dumps(mc_v5["arch3_vs_iv_free"], indent=2))
    print("  Spearman (Sustained 2-48h Unbound):", json.dumps(mc_v5["spearman_sustained_unbound"], indent=2))

    j_master["v5_submission_lock"] = {
        "generated_at": datetime.datetime.now().isoformat(),
        "stoichiometry_v5": st,
        "cavitation_strong_confinement_v5": w_sum,
        "unit_tests_14state_v5": unit_tests,
        "deterministic_arms_v5": det_rows,
        "res_hepatic_np_depot_sensitivity": res_sens,
        "coupled_mc_uq_v5": mc_v5,
    }
    with open(JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(j_master, f, indent=2)
    print(f"\nSaved Paper 2 v5.0 submission-lock results -> {JSON_PATH}")


if __name__ == "__main__":
    main()
