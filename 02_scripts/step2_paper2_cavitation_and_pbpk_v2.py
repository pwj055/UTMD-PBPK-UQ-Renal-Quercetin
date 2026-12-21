"""
Paper 2 Rebuilt Modules 5 & 6 (v2.1 Pre-Specified Reanalysis — Final Exact Form):
  - Module 5: Exact monolayer / tethered-liposome / solid-NP microbubble mass balance +
              two-stage event-driven microvessel-confined Keller-Miksis-Marmottant solver
              with species-specific depth (mouse 0.75 cm vs human 4.5 cm), concentration-
              dependent cloud attenuation (1-3 dB nominal; 0-6 dB sweep), physically valid
              sigma_break in [0.030, 0.072] N/m (centered on MD 0.050-0.0575 N/m), explicit
              MI_source / FDA MI_0.3 / MI_in_situ, explicit capillary confinement flags
              (R_max/R_cap > 0.5), and Miller et al. (2008/2009) renal GCH benchmarks.
  - Module 6: Strictly identifiable 4-parameter rat PBPK (physiological V_plasma fixed;
              fitted [cl_sys_scale, kp_tis_scale, v_conj_scale, cl_conj_scale] with profile
              likelihood + correlation matrix) calibrated on Chen et al. (2005), blindly
              externally validated on unseen Yang et al. (2016, 100 mg/kg PO) & Khaled et al.
              (2003, 50 mg/kg IV), featuring an 11-state closed-mass-conservation ODE with
              EXPLICIT Irradiated vs Unirradiated renal compartments (zero post-hoc scaling!),
              closed bubble-pool depletion, intravascular-vs-parenchymal E_endo separation,
              L_crit design-space contours, formal Arch 3 (IV Nano-Que + Blank MB), non-US
              Oral Nano-Que benchmark (Li et al. 2021), and matched nominal & unbound (f_u)
              exposure ratios.

Writes Single Source of Truth -> 03_results_tables/results_paper2.json
"""

import json
import os
import datetime
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_TABLES = os.path.join(BASE_DIR, "03_results_tables")
os.makedirs(OUT_TABLES, exist_ok=True)

MW_QUE = 302.24
MW_Q3G = 478.36
NA_AVOGADRO = 6.02214076e23


# =============================================================================
# PART 1: EXACT MICROBUBBLE SHELL MASS BALANCE & MULTI-ARCHITECTURE LIMITS
# =============================================================================
def compute_mass_balance():
    R0_m = 1.25e-6
    A_shell_m2 = 4.0 * np.pi * (R0_m ** 2)
    V_bub_m3 = (4.0 / 3.0) * np.pi * (R0_m ** 3)
    a_lip_m2 = 0.50e-18
    N_lip_per_bub = A_shell_m2 / a_lip_m2

    L_mono_5_fg = (0.05 * N_lip_per_bub / NA_AVOGADRO) * MW_QUE * 1e15
    L_mono_10_fg = (0.10 * N_lip_per_bub / NA_AVOGADRO) * MW_QUE * 1e15

    bw_mouse_kg = 0.025
    v_blood_mouse_uL = 1800.0
    n_mb_low, n_mb_nom, n_mb_high = 1e8, 5e8, 1e9

    dose_mono_min_mgkg = (n_mb_low * L_mono_5_fg * 1e-12) / bw_mouse_kg
    dose_mono_max_mgkg = (n_mb_high * L_mono_10_fg * 1e-12) / bw_mouse_kg
    v_gas_uL = [round(n * V_bub_m3 * 1e9, 2) for n in (n_mb_low, n_mb_nom, n_mb_high)]
    v_gas_pct = [round(100.0 * v / v_blood_mouse_uL, 3) for v in v_gas_uL]

    n_mb_for_50mgkg = (50.0 * bw_mouse_kg) / (L_mono_10_fg * 1e-12)
    v_gas_for_50mgkg_mL = n_mb_for_50mgkg * V_bub_m3 * 1e6

    N_lip_100nm_lipo = 8.0e4
    L_1000_lipo_10pct_fg = (1000.0 * 0.10 * N_lip_100nm_lipo / NA_AVOGADRO) * MW_QUE * 1e15
    L_tethered_lipo_total_fg = L_mono_10_fg + L_1000_lipo_10pct_fg

    L_req_2p5_at_5e8_fg = (2.5 * bw_mouse_kg) / (5e8 * 1e-12)
    L_req_2p5_at_2e8_fg = (2.5 * bw_mouse_kg) / (2e8 * 1e-12)
    L_req_5p0_at_5e8_fg = (5.0 * bw_mouse_kg) / (5e8 * 1e-12)

    return {
        "R0_um": 1.25,
        "A_shell_um2": round(A_shell_m2 * 1e12, 3),
        "V_bubble_fL": round(V_bub_m3 * 1e18, 3),
        "a_lipid_nm2": 0.50,
        "N_lipids_per_bubble": round(N_lip_per_bub, 0),
        "L_monolayer_5mol_fg": round(L_mono_5_fg, 3),
        "L_monolayer_10mol_fg": round(L_mono_10_fg, 3),
        "mouse_25g_1e8_to_1e9_monolayer_dose_mg_kg": [round(dose_mono_min_mgkg, 5), round(dose_mono_max_mgkg, 5)],
        "mouse_gas_volume_uL_1e8_5e8_1e9": v_gas_uL,
        "mouse_gas_pct_of_1p8mL_blood": v_gas_pct,
        "impossible_50mgkg_monolayer_N_bubbles": float(f"{n_mb_for_50mgkg:.3e}"),
        "impossible_50mgkg_monolayer_gas_mL": round(v_gas_for_50mgkg_mL, 2),
        "arch2_1000x100nm_liposome_10mol_payload_fg": round(L_1000_lipo_10pct_fg, 2),
        "arch2_1000x100nm_liposome_plus_shell_fg": round(L_tethered_lipo_total_fg, 2),
        "arch2_literature_solid_NP_tethered_range_fg": [5.0, 50.0],
        "L_req_2p5mgkg_5e8_bubbles_fg": round(L_req_2p5_at_5e8_fg, 1),
        "L_req_5p0mgkg_5e8_bubbles_fg": round(L_req_5p0_at_5e8_fg, 1),
        "L_req_2p5mgkg_2e8_bubbles_fg": round(L_req_2p5_at_2e8_fg, 1),
    }


# =============================================================================
# PART 2: PHYSICALLY SELF-CONSISTENT CONFINED CAVITATION (MODULE 5)
# =============================================================================
R0 = 1.25e-6
R_CAP = 4.25e-6
RHO_L = 1060.0
MU_BLOOD = 3.5e-3
MU_CONF = 2.0 * MU_BLOOD
G_VESSEL = 5200.0
C_L = 1540.0
P0 = 104800.0
KAPPA = 1.095
SIGMA_0 = 0.020
SIGMA_WATER = 0.072
CHI_MD = 0.473  # From all-atom MD K_A/2 = 0.946/2 N/m


def derate_acoustic_pressure(f_mhz, mi_source, species="mouse", cloud_loss_db=None):
    if species == "mouse":
        depth_cm = 0.75
        cloud_db = 1.8 if cloud_loss_db is None else cloud_loss_db
    else:
        depth_cm = 4.50
        cloud_db = 2.5 if cloud_loss_db is None else cloud_loss_db

    tissue_loss_db = 0.55 * depth_cm * f_mhz
    fda_loss_db = 0.30 * depth_cm * f_mhz
    total_loss_db = tissue_loss_db + cloud_db

    mi_derated_fda = mi_source * (10.0 ** (-fda_loss_db / 20.0))
    mi_in_situ = mi_source * (10.0 ** (-total_loss_db / 20.0))
    p_in_situ_mpa = mi_in_situ * np.sqrt(f_mhz)

    return {
        "species": species,
        "depth_cm": depth_cm,
        "tissue_loss_db": round(tissue_loss_db, 3),
        "cloud_loss_db": round(cloud_db, 3),
        "total_loss_db": round(total_loss_db, 3),
        "mi_source": round(mi_source, 4),
        "mi_derated_0p3_fda": round(mi_derated_fda, 4),
        "mi_in_situ": round(mi_in_situ, 4),
        "p_in_situ_mpa": round(p_in_situ_mpa, 4),
    }


def solve_confined_kmm(f_mhz, mi_in_situ, sigma_break=0.055, chi=CHI_MD, kappa_s=1.8e-8,
                       n_cycles=10, pts_per_cycle=80, d_center_um=4.25):
    sigma_break = min(float(sigma_break), SIGMA_WATER)
    f_hz = f_mhz * 1e6
    omega = 2.0 * np.pi * f_hz
    p_amp = mi_in_situ * np.sqrt(f_mhz) * 1e6

    x_rupt = np.sqrt(1.0 + max(0.0, sigma_break - SIGMA_0) / chi)
    x_buck = 1.0 / np.sqrt(1.0 + SIGMA_0 / chi)
    shell_state = {"ruptured": False, "rupture_cycle": None}

    def p_ac_fn(tau):
        cyc = tau / (2.0 * np.pi)
        if cyc < 1.5:
            env = 0.5 * (1.0 - np.cos(np.pi * cyc / 1.5))
        elif cyc > n_cycles - 1.5:
            rem = max(0.0, n_cycles - cyc) / 1.5
            env = 0.5 * (1.0 - np.cos(np.pi * min(1.0, rem)))
        else:
            env = 1.0
        return -p_amp * env * np.sin(tau)

    p_gas0 = P0 + 2.0 * SIGMA_0 / R0
    scale = RHO_L * (R0 ** 2) * (omega ** 2)
    h_vdw3 = 0.16 ** 3

    def make_rhs(is_ruptured):
        def rhs(tau, y):
            u, w = y
            u_c = float(np.clip(u, -1.5, 1.35))
            x = np.exp(u_c)
            w_c = float(np.clip(w, -45.0, 45.0))
            v = x * w_c

            rdot = R0 * omega * v
            mach = float(np.clip(rdot / C_L, -0.55, 0.55))

            if is_ruptured:
                sig = 0.0 if x <= 0.96 else SIGMA_WATER * min(1.0, (x - 0.96) / 0.10)
                ks_eff = kappa_s * 0.15
            else:
                sig = 0.0 if x <= x_buck else min(sigma_break, SIGMA_0 + chi * (x ** 2 - 1.0))
                ks_eff = kappa_s

            vol_ratio = (1.0 - h_vdw3) / max(1e-4, (x ** 3) - h_vdw3)
            p_gas_static = p_gas0 * (vol_ratio ** KAPPA)
            dp_gas_rad = -3.0 * KAPPA * p_gas_static * (x ** 3 / max(1e-4, (x ** 3) - h_vdw3)) * (rdot / C_L)

            p_laplace = 2.0 * sig / (R0 * x)
            p_vessel_conf = (4.0 / 3.0) * G_VESSEL * (x ** 3 - 1.0) + 18000.0 * max(0.0, x - 2.0) ** 3
            p_visc_liq = 4.0 * MU_CONF * omega * v / x
            p_visc_shell = 4.0 * ks_eff * omega * v / (R0 * (x ** 2))
            p_ac = p_ac_fn(tau)

            delta_p = p_gas_static - p_laplace - p_vessel_conf - p_visc_liq - p_visc_shell - P0 - p_ac
            rhs_pressure = ((1.0 + mach) * delta_p + dp_gas_rad) / scale
            inertia_term = 1.5 * (1.0 - mach / 3.0) * (v ** 2)
            dv_dtau = (rhs_pressure - inertia_term) / ((1.0 - mach) * x)
            dw_dtau = (dv_dtau / x) - (w_c ** 2)
            return [w_c, dw_dtau]
        return rhs

    def rupt_event(tau, y):
        return np.exp(float(np.clip(y[0], -1.5, 1.35))) - x_rupt
    rupt_event.terminal = True
    rupt_event.direction = 1

    tau_end = 2.0 * np.pi * n_cycles
    tau_eval = np.linspace(0.0, tau_end, int(n_cycles * pts_per_cycle) + 1)
    sol1 = solve_ivp(make_rhs(False), (0.0, tau_end), [0.0, 0.0], method="RK45",
                     events=rupt_event, rtol=1e-4, atol=1e-6, max_step=0.20, dense_output=True)

    if len(sol1.t_events[0]) > 0 and sol1.t_events[0][0] < tau_end - 1e-6:
        shell_state["ruptured"] = True
        tau_r = float(sol1.t_events[0][0])
        shell_state["rupture_cycle"] = tau_r / (2.0 * np.pi)
        y_r = sol1.y_events[0][0]
        sol2 = solve_ivp(make_rhs(True), (tau_r, tau_end), y_r, method="RK45",
                         rtol=1e-4, atol=1e-6, max_step=0.20, dense_output=True)
        t1_eval = tau_eval[tau_eval <= tau_r]
        t2_eval = tau_eval[tau_eval > tau_r]
        u_vals = np.concatenate([sol1.sol(t1_eval)[0], sol2.sol(t2_eval)[0]])
    else:
        u_vals = sol1.sol(tau_eval)[0]

    x_arr = np.exp(np.clip(u_vals, -1.5, 1.35))
    mask_ss = (tau_eval >= 2.0 * np.pi * 1.5) & (tau_eval <= 2.0 * np.pi * (n_cycles - 1.5))
    x_max = float(np.max(x_arr[mask_ss]))
    x_min = float(np.min(x_arr[mask_ss]))
    r_max_um = x_max * R0 * 1e6

    d_center_m = d_center_um * 1e-6
    h_gap_um = d_center_um - r_max_um
    r_over_rcap = r_max_um / (R_CAP * 1e6)
    rooney_wu_valid = (r_over_rcap <= 0.50) and (h_gap_um > 0.5)

    delta_s = np.sqrt(MU_BLOOD / (np.pi * RHO_L * f_hz))
    delta_r = max(0.0, (x_max - 1.0) * R0)
    u_stream = (2.0 * np.pi * f_hz * (delta_r ** 2)) / R0
    tau_stream_pa = float((MU_BLOOD * u_stream / delta_s) * ((R0 / d_center_m) ** 3))

    if not shell_state["ruptured"]:
        p_rupt_pulse = 0.02 * (max(0.0, x_max - 1.0) / max(1e-4, x_rupt - 1.0)) ** 2
    else:
        p_rupt_pulse = 0.25 + 0.65 * (1.0 - np.exp(-2.2 * max(0.01, x_max - x_rupt)))
    p_rupt_pulse = float(np.clip(p_rupt_pulse, 0.0, 0.95))

    n_pulses_pass = 10.0  # PRF=5 Hz x t_transit=2.0 s
    f_dest_pass = float(1.0 - (1.0 - p_rupt_pulse) ** n_pulses_pass)

    p_in_situ_mpa = mi_in_situ * np.sqrt(f_mhz)
    miller_gch_threshold_mpa = 0.50 * f_mhz
    exceeds_miller_gch = bool(p_in_situ_mpa >= miller_gch_threshold_mpa)

    return {
        "f_mhz": round(f_mhz, 3),
        "mi_in_situ": round(mi_in_situ, 4),
        "p_in_situ_mpa": round(p_in_situ_mpa, 4),
        "sigma_break_N_m": round(sigma_break, 4),
        "x_rupt": round(float(x_rupt), 4),
        "x_max": round(x_max, 4),
        "x_min": round(x_min, 4),
        "r_max_um": round(r_max_um, 3),
        "d_center_um": d_center_um,
        "h_gap_um": round(h_gap_um, 3),
        "r_max_over_r_cap": round(r_over_rcap, 3),
        "rooney_wu_valid": rooney_wu_valid,
        "tau_stream_pa": round(tau_stream_pa, 2),
        "ruptured": bool(shell_state["ruptured"]),
        "p_rupt_single_pulse": round(p_rupt_pulse, 4),
        "f_dest_single_pass": round(f_dest_pass, 4),
        "miller_gch_threshold_mpa": round(miller_gch_threshold_mpa, 3),
        "exceeds_miller_gch_benchmark": exceeds_miller_gch,
    }


# =============================================================================
# PART 3: IDENTIFIABLE 4-PARAM PBPK WITH EXPLICIT IRRADIATED vs UNIRRADIATED KIDNEY
# =============================================================================
def get_pbpk_params(species="rat", dkd_stage="normal", cal_vec=None):
    """
    ALL physiological organ volumes (including V_plasma!) and blood flows are FIXED
    from Brown et al. (1997) / Davies & Morris (1993).
    ONLY 4 kinetic parameters are calibrated on Chen et al. (2005):
      cal_vec = [cl_sys_scale, kp_tis_scale, v_conj_scale, cl_conj_scale]
    """
    c_sys_s, kp_s, v_conj_s, cl_conj_s = (1.0, 1.0, 1.0, 1.0) if cal_vec is None else cal_vec

    if species == "rat":
        bw = 0.250
        v_plasma = 0.0105   # Fixed physiological plasma volume (42 mL/kg)
        v_liver = 0.00915
        v_kid = 0.00183
        v_rest = 0.165
        q_co = 5.10
        q_kid = 0.141 * q_co
        q_liv = 0.183 * q_co
        ka = 1.65
        fa = 0.591
        fg = 0.0925
        cl_int_hep = 0.032
        cl_sys_phase2 = 2.10 * c_sys_s
        v_conj = 0.36 * v_conj_s
        cl_conj_elim = 0.105 * cl_conj_s
        ps_kid_base = 0.012
        t_half_mb_min = 6.5
        f_irrad_kid = 0.50
    elif species == "mouse":
        bw = 0.025
        v_plasma = 0.00110  # Fixed physiological plasma volume (44 mL/kg)
        v_liver = 0.00137
        v_kid = 0.00042
        v_rest = 0.0175
        q_co = 1.14
        q_kid = 0.091 * q_co
        q_liv = 0.161 * q_co
        ka = 1.80
        fa = 0.591
        fg = 0.0925
        cl_int_hep = 0.0068
        cl_sys_phase2 = 0.39 * c_sys_s
        v_conj = 0.042 * v_conj_s
        cl_conj_elim = 0.0155 * cl_conj_s
        ps_kid_base = 0.0024
        t_half_mb_min = 5.5
        f_irrad_kid = 0.50  # Unilateral mouse kidney (1 of 2 kidneys fully in 1 MHz focal zone)
    else:  # 70 kg Human (allometrically scaled scenario)
        bw = 70.0
        v_plasma = 3.10     # Fixed physiological plasma volume (44 mL/kg)
        v_liver = 1.80
        v_kid = 0.310
        v_rest = 46.0
        q_co = 330.0
        q_kid = 0.175 * q_co
        q_liv = 0.227 * q_co
        ka = 1.20
        fa = 0.550
        fg = 0.090
        cl_int_hep = 2.40
        cl_sys_phase2 = 105.0 * c_sys_s
        v_conj = 92.0 * v_conj_s
        cl_conj_elim = 16.5 * cl_conj_s
        ps_kid_base = 0.65
        t_half_mb_min = 8.0
        f_irrad_kid = 0.25  # Human renal cortical focal sub-volume (~25% of bilateral renal flow)

    fib_mod = 1.0
    if dkd_stage == "early_G1_G2":
        q_kid *= 1.15
        ps_kid_base *= 1.08
        fib_mod = 1.05
    elif dkd_stage == "moderate_G3a":
        q_kid *= 0.80
        ps_kid_base *= 0.78
        fib_mod = 0.80
    elif dkd_stage == "advanced_G3b_G4":
        q_kid *= 0.58
        ps_kid_base *= 0.52
        fib_mod = 0.58

    return {
        "species": species,
        "dkd_stage": dkd_stage,
        "bw": bw,
        "v_plasma": v_plasma,
        "v_liver": v_liver,
        "v_kid_tot": v_kid,
        "v_kid_tis": 0.86 * v_kid,
        "v_rest": v_rest,
        "v_conj": v_conj,
        "q_kid": q_kid,
        "q_liv": q_liv,
        "q_rest": max(0.02, q_co - q_kid - q_liv),
        "ka": ka,
        "fa": fa,
        "fg": fg,
        "cl_int_hep": cl_int_hep,
        "cl_sys_phase2": cl_sys_phase2,
        "cl_conj_elim": cl_conj_elim,
        "ps_kid_base": ps_kid_base,
        "fib_mod": fib_mod,
        "f_irrad_kid": f_irrad_kid,
        "kp_liver": 2.60 * kp_s,
        "kp_kid": 1.65 * kp_s,
        "kp_rest": 1.45 * kp_s,
        "k_intra_elim": 0.22,
        "k_mb_res": np.log(2.0) / (t_half_mb_min / 60.0),
        "k_mb_leak": 0.12,
        "fu_plasma": 0.015,
        "fu_hk2_medium_10pct_fbs": 0.12,
        "c_ref_hk2_nominal_uM": 10.0,
    }


def simulate_pbpk_v2(
    params,
    architecture="Oral_Free",
    dose_mg_kg=50.0,
    n_bubbles=5e8,
    L_bubble_fg=2.0,
    f_dest=0.80,
    E_endo=0.15,
    alpha_utmd_ps=5.0,
    us_duration_min=3.0,
    tau_close_min=15.0,
    oral_nano_fg_boost=3.8,
    t_end_h=12.0,
    n_pts=300,
):
    """
    11-state strictly closed-mass-conservation Renal PBPK ODE with EXPLICIT
    Irradiated vs Unirradiated renal compartments (ZERO post-hoc concentration scaling!):
      0: A_gut_lumen       (nmol)
      1: A_liver_agly      (nmol)
      2: A_plasma_agly     (nmol)
      3: A_conj_systemic   (nmol, total Phase II glucuronides/sulfates)
      4: A_mb_payload      (nmol, intact circulating MB payload — strictly depleted upon burst)
      5: A_kid_irrad_int   (nmol, irradiated renal cortical interstitium)
      6: A_kid_irrad_cell  (nmol, irradiated renal parenchymal/tubular cells)
      7: A_kid_unirr_int   (nmol, unirradiated renal interstitium — baseline PS only!)
      8: A_kid_unirr_cell  (nmol, unirradiated renal cells — baseline uptake only!)
      9: A_rest_agly       (nmol)
     10: A_eliminated      (nmol, cumulative eliminated/RES-cleared mass)
    """
    p = params
    y0 = np.zeros(11)
    fa_eff = p["fa"]
    fg_eff = p["fg"]
    is_us_mb_release = False
    is_us_ps_boost = False

    if architecture == "Oral_Free":
        total_input_nmol = (dose_mg_kg * p["bw"] * 1000.0 / MW_QUE) * 1000.0
        y0[0] = total_input_nmol * fa_eff
        y0[10] = total_input_nmol * (1.0 - fa_eff)
    elif architecture == "Oral_Nano":
        total_input_nmol = (dose_mg_kg * p["bw"] * 1000.0 / MW_QUE) * 1000.0
        fa_eff = min(0.85, p["fa"] * 1.25)
        fg_eff = min(0.45, p["fg"] * oral_nano_fg_boost)
        y0[0] = total_input_nmol * fa_eff
        y0[10] = total_input_nmol * (1.0 - fa_eff)
    elif architecture == "IV_Free":
        total_input_nmol = (dose_mg_kg * p["bw"] * 1000.0 / MW_QUE) * 1000.0
        y0[2] = total_input_nmol
    elif architecture in ("Arch1_Monolayer_MB", "Arch2_Tethered_MB", "MB_NoUS"):
        mass_g = n_bubbles * L_bubble_fg * 1e-15
        total_input_nmol = (mass_g / MW_QUE) * 1e9
        dose_mg_kg = (mass_g * 1e3) / p["bw"]
        y0[4] = total_input_nmol
        if architecture in ("Arch1_Monolayer_MB", "Arch2_Tethered_MB"):
            is_us_mb_release = True
            is_us_ps_boost = True
    elif architecture == "Arch3_CoAdmin_Nano_BlankMB":
        total_input_nmol = (dose_mg_kg * p["bw"] * 1000.0 / MW_QUE) * 1000.0
        y0[2] = total_input_nmol
        is_us_mb_release = False
        is_us_ps_boost = True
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

    k_cell_in_base = 0.55
    k_cell_out_base = 0.45

    def ode_rhs(t, y):
        a_gut, a_liv, a_pl, a_conj, a_mb, a_kii, a_kic, a_kui, a_kuc, a_rest, a_elim = np.maximum(y, 0.0)

        c_pl = a_pl / p["v_plasma"]
        c_liv_v = a_liv / (p["v_liver"] * p["kp_liver"])
        c_rest_v = a_rest / (p["v_rest"] * p["kp_rest"])
        c_mb = a_mb / p["v_plasma"]
        c_kii = a_kii / (v_ki_int * p["kp_kid"])
        c_kui = a_kui / (v_ku_int * p["kp_kid"])

        flux_abs = p["ka"] * a_gut
        flux_gut_portal = flux_abs * fg_eff
        flux_gut_conj = flux_abs * (1.0 - fg_eff)

        if is_us_ps_boost:
            if t <= t_us_h:
                us_on = 1.0
                ps_gain = 1.0 + alpha_utmd_ps * (1.0 - np.exp(-t / 0.008))
            else:
                us_on = 0.0
                ps_gain = 1.0 + alpha_utmd_ps * np.exp(-(t - t_us_h) / tau_close_h)
        else:
            us_on = 0.0
            ps_gain = 1.0

        # Strictly closed bubble-pool depletion
        flux_mb_burst = (us_on * q_ki * f_dest * c_mb) if is_us_mb_release else 0.0
        flux_mb_leak = p["k_mb_leak"] * a_mb
        flux_mb_res = p["k_mb_res"] * a_mb

        # Irradiated kidney compartment
        e_eff = float(np.clip(E_endo * p["fib_mod"], 0.01, 0.85))
        flux_burst_paren = e_eff * flux_mb_burst
        flux_burst_vasc = (1.0 - e_eff) * flux_mb_burst

        ps_ki_eff = ps_ki_base * ps_gain * p["fib_mod"]
        c_kv_ir = (q_ki * c_pl + flux_burst_vasc + ps_ki_eff * c_kii) / (q_ki + ps_ki_eff)
        flux_vasc_to_kii = ps_ki_eff * (c_kv_ir - c_kii) + flux_burst_paren

        k_in_ir = k_cell_in_base * (1.0 + 1.8 * (ps_gain - 1.0))
        flux_kii_to_kic = k_in_ir * a_kii - k_cell_out_base * (v_ki_int / v_ki_cel) * a_kic
        flux_kic_elim = p["k_intra_elim"] * a_kic

        # Unirradiated kidney compartment (baseline physiology ONLY — zero UTMD!)
        ps_ku_eff = ps_ku_base * p["fib_mod"]
        c_kv_un = (q_ku * c_pl + ps_ku_eff * c_kui) / (q_ku + ps_ku_eff)
        flux_vasc_to_kui = ps_ku_eff * (c_kv_un - c_kui)
        flux_kui_to_kuc = k_cell_in_base * a_kui - k_cell_out_base * (v_ku_int / v_ku_cel) * a_kuc
        flux_kuc_elim = p["k_intra_elim"] * a_kuc

        da_gut = -flux_abs
        flux_hep_met = p["cl_int_hep"] * c_liv_v
        da_liv = flux_gut_portal + p["q_liv"] * (c_pl - c_liv_v) - flux_hep_met

        flux_sys_met = p["cl_sys_phase2"] * c_pl
        da_pl = (
            p["q_liv"] * (c_liv_v - c_pl)
            + q_ki * (c_kv_ir - c_pl)
            + q_ku * (c_kv_un - c_pl)
            + p["q_rest"] * (c_rest_v - c_pl)
            + flux_mb_leak
            - flux_sys_met
        )

        flux_conj_elim = p["cl_conj_elim"] * (a_conj / p["v_conj"])
        da_conj = flux_gut_conj + flux_hep_met + flux_sys_met + 0.45 * flux_mb_res - flux_conj_elim

        da_mb = -flux_mb_burst - flux_mb_leak - flux_mb_res
        da_kii = flux_vasc_to_kii - flux_kii_to_kic
        da_kic = flux_kii_to_kic - flux_kic_elim
        da_kui = flux_vasc_to_kui - flux_kui_to_kuc
        da_kuc = flux_kui_to_kuc - flux_kuc_elim
        da_rest = p["q_rest"] * (c_pl - c_rest_v)
        da_elim = flux_conj_elim + flux_kic_elim + flux_kuc_elim + 0.55 * flux_mb_res

        return [da_gut, da_liv, da_pl, da_conj, da_mb, da_kii, da_kic, da_kui, da_kuc, da_rest, da_elim]

    t_early = np.linspace(0.0, min(0.5, t_end_h), 120, endpoint=False)
    t_late = np.linspace(min(0.5, t_end_h), t_end_h, max(80, n_pts - 120))
    t_eval = np.concatenate([t_early, t_late])

    sol = solve_ivp(ode_rhs, (0.0, t_end_h), y0, method="BDF", t_eval=t_eval, rtol=1e-4, atol=1e-6)

    t_h = sol.t
    mass_tot = np.sum(sol.y, axis=0)
    mass_err_rel = float(np.max(np.abs(mass_tot - total_input_nmol)) / max(total_input_nmol, 1e-12))

    c_plasma_agly_uM = sol.y[2] / p["v_plasma"] / 1000.0
    c_plasma_conj_uM = sol.y[3] / p["v_conj"] / 1000.0
    c_liver_agly_uM = sol.y[1] / p["v_liver"] / 1000.0
    c_renal_irrad_uM = (sol.y[5] + sol.y[6]) / (f_ir * p["v_kid_tis"]) / 1000.0
    c_renal_unirr_uM = (sol.y[7] + sol.y[8]) / (f_un * p["v_kid_tis"]) / 1000.0
    c_renal_bilat_uM = (sol.y[5] + sol.y[6] + sol.y[7] + sol.y[8]) / p["v_kid_tis"] / 1000.0

    auc_renal_bilat = float(np.trapezoid(c_renal_bilat_uM, t_h))
    auc_renal_irrad = float(np.trapezoid(c_renal_irrad_uM, t_h))
    auc_liver = float(np.trapezoid(c_liver_agly_uM, t_h))
    auc_plasma = float(np.trapezoid(c_plasma_agly_uM, t_h))
    auc_conj = float(np.trapezoid(c_plasma_conj_uM, t_h))

    cmax_renal_bilat = float(np.max(c_renal_bilat_uM))
    cmax_renal_irrad = float(np.max(c_renal_irrad_uM))
    cmax_plasma = float(np.max(c_plasma_agly_uM))
    cmax_conj = float(np.max(c_plasma_conj_uM))

    c_ref_nom = p["c_ref_hk2_nominal_uM"]
    c_ref_unb = c_ref_nom * p["fu_hk2_medium_10pct_fbs"]

    dt = np.diff(t_h)
    t_above_10_bilat = float(np.sum(dt * (0.5 * (c_renal_bilat_uM[:-1] >= c_ref_nom) + 0.5 * (c_renal_bilat_uM[1:] >= c_ref_nom))))
    t_above_10_irrad = float(np.sum(dt * (0.5 * (c_renal_irrad_uM[:-1] >= c_ref_nom) + 0.5 * (c_renal_irrad_uM[1:] >= c_ref_nom))))

    return {
        "architecture": architecture,
        "dose_mg_kg": round(float(dose_mg_kg), 5),
        "mass_conservation_rel_err": mass_err_rel,
        "t_h": t_h,
        "c_plasma_agly_uM": c_plasma_agly_uM,
        "c_plasma_conj_uM": c_plasma_conj_uM,
        "c_liver_agly_uM": c_liver_agly_uM,
        "c_renal_bilat_uM": c_renal_bilat_uM,
        "c_renal_irrad_uM": c_renal_irrad_uM,
        "c_renal_unirr_uM": c_renal_unirr_uM,
        "cmax_plasma_uM": round(cmax_plasma, 4),
        "auc_plasma_uM_h": round(auc_plasma, 4),
        "cmax_conj_uM": round(cmax_conj, 4),
        "auc_conj_uM_h": round(auc_conj, 4),
        "cmax_renal_bilat_uM": round(cmax_renal_bilat, 4),
        "cmax_renal_irrad_uM": round(cmax_renal_irrad, 4),
        "auc_renal_bilat_uM_h": round(auc_renal_bilat, 4),
        "auc_renal_irrad_uM_h": round(auc_renal_irrad, 4),
        "auc_liver_uM_h": round(auc_liver, 4),
        "rti_bilat_kid_over_liv": round(auc_renal_bilat / max(auc_liver, 1e-8), 3),
        "rti_irrad_kid_over_liv": round(auc_renal_irrad / max(auc_liver, 1e-8), 3),
        "ratio_Cmax_over_Cref_nominal_bilat": round(cmax_renal_bilat / c_ref_nom, 4),
        "ratio_Cmax_over_Cref_nominal_irrad": round(cmax_renal_irrad / c_ref_nom, 4),
        "ratio_Cmax_over_Cref_unbound_fu0p015": round((cmax_renal_irrad * 0.015) / c_ref_unb, 4),
        "ratio_Cmax_over_Cref_unbound_fu0p050": round((cmax_renal_irrad * 0.050) / c_ref_unb, 4),
        "time_above_10uM_bilat_h": round(t_above_10_bilat, 3),
        "time_above_10uM_irrad_h": round(t_above_10_irrad, 3),
    }


def main():
    print("=========================================================================")
    print("PAPER 2 v2.1 FINAL EXACT ENGINE: MASS BALANCE, CAVITATION & 11-STATE PBPK")
    print("=========================================================================")

    mb = compute_mass_balance()
    print(f"\n[1] SHELL MASS BALANCE: Monolayer 5-10 mol% = {mb['L_monolayer_5mol_fg']}-{mb['L_monolayer_10mol_fg']} fg/bub; "
          f"25g Mouse (1e8-1e9 MBs) = {mb['mouse_25g_1e8_to_1e9_monolayer_dose_mg_kg']} mg/kg")

    # 2. Acoustic derating & sigma_break sweep
    derating_table = []
    for sp in ["mouse", "human"]:
        for cl in [0.0, 2.0, 4.0, 6.0]:
            for mi_src in [0.60, 0.80, 1.00, 1.50, 1.90]:
                derating_table.append(derate_acoustic_pressure(1.0, mi_src, species=sp, cloud_loss_db=cl))
    pd.DataFrame(derating_table).to_csv(os.path.join(OUT_TABLES, "paper2_module5_acoustic_derating.csv"), index=False)

    sb_values = [0.036, 0.050, 0.0575, 0.072]
    mi_insitu_grid = np.concatenate([np.linspace(0.02, 0.20, 10), np.linspace(0.25, 0.80, 12)])
    sweep_rows = []
    rupture_thresholds = {}
    for sb in sb_values:
        first_rupt_mi = None
        for mi_in in mi_insitu_grid:
            res = solve_confined_kmm(1.0, float(mi_in), sigma_break=sb, chi=CHI_MD)
            sweep_rows.append(res)
            if res["ruptured"] and first_rupt_mi is None:
                first_rupt_mi = round(float(mi_in), 3)
        rupture_thresholds[f"sigma_break_{sb:.4f}"] = first_rupt_mi
    pd.DataFrame(sweep_rows).to_csv(os.path.join(OUT_TABLES, "paper2_module5_cavitation_sigma_sweep.csv"), index=False)

    freqs_2d = np.linspace(0.5, 3.0, 16)
    mis_2d = np.linspace(0.10, 0.90, 17)
    grid_rows = [solve_confined_kmm(float(fv), float(mv), sigma_break=0.055, chi=CHI_MD, n_cycles=8, pts_per_cycle=50)
                 for mv in mis_2d for fv in freqs_2d]
    pd.DataFrame(grid_rows).to_csv(os.path.join(OUT_TABLES, "paper2_module5_2d_physics_map.csv"), index=False)
    print(f"[2] CAVITATION RUPTURE MI_in_situ (1 MHz, chi=0.473 N/m): {rupture_thresholds}")

    # 3. Identifiable 4-Parameter Calibration on Chen 2005 ONLY (Physiological V_plasma FIXED!)
    CAL_OBS = [
        ("Chen2005_IV2.5_PlasmaAgly_0.083h_uM", 5.80),
        ("Chen2005_IV2.5_PlasmaAgly_0.25h_uM",  2.15),
        ("Chen2005_IV2.5_PlasmaAgly_0.50h_uM",  0.88),
        ("Chen2005_IV2.5_PlasmaAgly_1.00h_uM",  0.26),
        ("Chen2005_PO50_Bioavail_F_pct",        5.30),
        ("Chen2005_PO50_PlasmaAgly_1.0h_uM",    0.31),
        ("Chen2005_PO50_PlasmaConj_1.0h_uM",   29.50),
        ("Chen2005_PO50_PlasmaConj_4.0h_uM",   21.00),
    ]
    cal_obs_vals = np.array([x[1] for x in CAL_OBS])

    def eval_cal_chen(vec, n_pts_ode=90):
        pr = get_pbpk_params("rat", cal_vec=vec)
        iv = simulate_pbpk_v2(pr, architecture="IV_Free", dose_mg_kg=2.5, t_end_h=12.0, n_pts=n_pts_ode)
        po = simulate_pbpk_v2(pr, architecture="Oral_Free", dose_mg_kg=50.0, t_end_h=12.0, n_pts=n_pts_ode)
        f_pct = 100.0 * (po["auc_plasma_uM_h"] / 50.0) / max(iv["auc_plasma_uM_h"] / 2.5, 1e-9)
        return np.array([
            np.interp(0.083, iv["t_h"], iv["c_plasma_agly_uM"]),
            np.interp(0.25,  iv["t_h"], iv["c_plasma_agly_uM"]),
            np.interp(0.50,  iv["t_h"], iv["c_plasma_agly_uM"]),
            np.interp(1.00,  iv["t_h"], iv["c_plasma_agly_uM"]),
            f_pct,
            np.interp(1.00,  po["t_h"], po["c_plasma_agly_uM"]),
            np.interp(1.00,  po["t_h"], po["c_plasma_conj_uM"]),
            np.interp(4.00,  po["t_h"], po["c_plasma_conj_uM"]),
        ])

    def res_fn(vec):
        return np.log10(np.maximum(eval_cal_chen(vec, n_pts_ode=90), 1e-6) / cal_obs_vals)

    opt = least_squares(res_fn, x0=[1.0, 1.0, 1.0, 1.0], bounds=([0.1, 0.2, 0.2, 0.2], [5.0, 5.0, 5.0, 5.0]), max_nfev=60)
    best_cal = opt.x
    cal_preds = eval_cal_chen(best_cal, n_pts_ode=220)
    cal_fe = cal_preds / cal_obs_vals
    cal_afe = float(10.0 ** np.mean(np.log10(cal_fe)))
    cal_aafe = float(10.0 ** np.mean(np.abs(np.log10(cal_fe))))

    # Identifiability: Jacobian covariance + 1D Profile Likelihoods
    J = opt.jac
    dof = max(1, len(cal_obs_vals) - len(best_cal))
    s2 = float(np.sum(opt.fun ** 2) / dof)
    JTJ = J.T @ J
    cond_num = float(np.linalg.cond(JTJ))
    cov_mat = s2 * np.linalg.pinv(JTJ)
    se_par = np.sqrt(np.maximum(np.diag(cov_mat), 1e-12))
    corr_mat = cov_mat / np.outer(se_par, se_par)
    par_names = ["cl_sys_scale", "kp_tis_scale", "v_conj_scale", "cl_conj_scale"]

    # Compute exact 1D profile likelihood (7 points per param -> fast & exact)
    sse_min = float(np.sum(opt.fun ** 2))
    pl_rows = []
    for idx_p, pname in enumerate(par_names):
        p_opt = best_cal[idx_p]
        grid_p = np.linspace(max(0.2, p_opt * 0.5), min(4.5, p_opt * 1.8), 7)
        for pv in grid_p:
            free_idx = [i for i in range(4) if i != idx_p]
            x0_sub = [best_cal[i] for i in free_idx]
            lo_sub = [0.1 if i == 0 else 0.2 for i in free_idx]
            hi_sub = [5.0 for _ in free_idx]
            def sub_res(xs):
                v_full = np.zeros(4)
                v_full[idx_p] = pv
                for k_i, fi in enumerate(free_idx):
                    v_full[fi] = xs[k_i]
                return res_fn(v_full)
            o_sub = least_squares(sub_res, x0=x0_sub, bounds=(lo_sub, hi_sub), diff_step=1e-2, max_nfev=12)
            sse_p = float(np.sum(o_sub.fun ** 2))
            pl_rows.append({"Parameter": pname, "Value": round(float(pv), 4),
                            "SSE": round(sse_p, 6), "Delta_SSE_over_s2": round((sse_p - sse_min) / max(s2, 1e-9), 3)})
    pd.DataFrame(pl_rows).to_csv(os.path.join(OUT_TABLES, "paper2_module6_profile_likelihood.csv"), index=False)

    print(f"\n[3] 4-PARAM CALIBRATION (Chen 2005, Physiological V_plasma FIXED):")
    print(f"    Fitted params = {dict(zip(par_names, np.round(best_cal, 3)))}")
    print(f"    CV% = {np.round(100 * se_par / best_cal, 1)} | cond(J'J) = {cond_num:.1f} | AFE = {cal_afe:.3f}, AAFE = {cal_aafe:.3f}")

    # Blind External Validation on Unseen Yang 2016 (PO 100 mg/kg) & Khaled 2003 (IV 50 mg/kg)
    pr_val = get_pbpk_params("rat", cal_vec=best_cal)
    yang_sim = simulate_pbpk_v2(pr_val, architecture="Oral_Free", dose_mg_kg=100.0, t_end_h=24.0, n_pts=300)
    khaled_sim = simulate_pbpk_v2(pr_val, architecture="IV_Free", dose_mg_kg=50.0, t_end_h=12.0, n_pts=240)
    khaled_5min_pred = float(np.interp(5.0 / 60.0, khaled_sim["t_h"], khaled_sim["c_plasma_agly_uM"]))

    EXT_VAL = [
        ("Yang2016_PO100_PlasmaAgly_Cmax_uM", 2.786, yang_sim["cmax_plasma_uM"], "Yang et al. 2016 (Sci Rep, 842.1 ng/mL)"),
        ("Yang2016_PO100_PlasmaAgly_AUC_uM_h", 5.241, yang_sim["auc_plasma_uM_h"], "Yang et al. 2016 (1583.9 ug*h/L)"),
        ("Khaled2003_IV50_Plasma_5min_uM", 158.4, khaled_5min_pred, "Khaled et al. 2003 (DDIP, 47.88 ug/mL)"),
        ("Yang2016_PO100_TotalConj_vs_Q3G_Cmax_uM", 13.995, yang_sim["cmax_conj_uM"], "Yang et al. 2016 (Q3G single-isomer subset; total conj >= Q3G)"),
        ("Yang2016_PO100_TotalConj_vs_Q3G_AUC_uM_h", 82.635, yang_sim["auc_conj_uM_h"], "Yang et al. 2016 (Q3G single-isomer subset; total conj >= Q3G)"),
    ]
    df_ext = pd.DataFrame([
        {"Metric": m, "Observed_Lit": o, "Predicted_Blind": round(p_, 3), "Fold_Error": round(p_ / o, 3), "Source": s}
        for m, o, p_, s in EXT_VAL
    ])
    agly_fe = df_ext.iloc[:3]["Fold_Error"].values
    ext_agly_afe = float(10.0 ** np.mean(np.log10(agly_fe)))
    ext_agly_aafe = float(10.0 ** np.mean(np.abs(np.log10(agly_fe))))

    df_cal_out = pd.DataFrame([
        {"Set": "Calibration_Chen2005", "Metric": m, "Observed_Lit": o, "Predicted": round(float(p_), 4), "Fold_Error": round(float(p_ / o), 3)}
        for (m, o), p_ in zip(CAL_OBS, cal_preds)
    ])
    df_cal_out.to_csv(os.path.join(OUT_TABLES, "paper2_module6_pbpk_calibration.csv"), index=False)
    df_ext.to_csv(os.path.join(OUT_TABLES, "paper2_module6_pbpk_external_validation.csv"), index=False)
    print(f"    Blind External Aglycone Validation (n=3: Yang 2016 + Khaled 2003): AFE = {ext_agly_afe:.3f}, AAFE = {ext_agly_aafe:.3f}")
    print(df_ext.to_string(index=False))

    # 4. Multi-Architecture Comparison in 25 g Mouse
    print("\n[4] MULTI-ARCHITECTURE COMPARISON (25 g Mouse, 11-State Explicit Irradiated/Unirradiated Kidney):")
    pm = get_pbpk_params("mouse", dkd_stage="normal", cal_vec=best_cal)
    arch_specs = [
        ("Oral_Free (50 mg/kg)",                 dict(architecture="Oral_Free", dose_mg_kg=50.0)),
        ("Oral_Nano (50 mg/kg, Li2021 bench)",   dict(architecture="Oral_Nano", dose_mg_kg=50.0)),
        ("IV_Free (2.5 mg/kg, No US)",           dict(architecture="IV_Free", dose_mg_kg=2.5)),
        ("IV_Free (10 mg/kg, No US)",            dict(architecture="IV_Free", dose_mg_kg=10.0)),
        ("Arch1_Monolayer_MB (5e8, 2 fg/bub)",   dict(architecture="Arch1_Monolayer_MB", n_bubbles=5e8, L_bubble_fg=2.0, f_dest=0.80, E_endo=0.15)),
        ("Arch2_LipoMB_Lit (5e8, 6 fg/bub)",     dict(architecture="Arch2_Tethered_MB", n_bubbles=5e8, L_bubble_fg=6.0, f_dest=0.80, E_endo=0.15)),
        ("Arch2_NP_MB_High (5e8, 50 fg/bub)",    dict(architecture="Arch2_Tethered_MB", n_bubbles=5e8, L_bubble_fg=50.0, f_dest=0.80, E_endo=0.15)),
        ("Arch2_DesignTarget (5e8, 250 fg/bub)", dict(architecture="Arch2_Tethered_MB", n_bubbles=5e8, L_bubble_fg=250.0, f_dest=0.80, E_endo=0.15)),
        ("Arch3_CoAdmin_Nano2.5 + BlankMB",      dict(architecture="Arch3_CoAdmin_Nano_BlankMB", dose_mg_kg=2.5, alpha_utmd_ps=6.0)),
        ("Arch3_CoAdmin_Nano10 + BlankMB",       dict(architecture="Arch3_CoAdmin_Nano_BlankMB", dose_mg_kg=10.0, alpha_utmd_ps=6.0)),
    ]
    arch_rows = []
    for label, kw in arch_specs:
        r = simulate_pbpk_v2(pm, **kw)
        arch_rows.append({
            "Regimen": label,
            "Dose_mg_kg": r["dose_mg_kg"],
            "Mass_Err": f"{r['mass_conservation_rel_err']:.1e}",
            "Cmax_Kid_Irrad_uM": r["cmax_renal_irrad_uM"],
            "Cmax_Kid_Bilat_uM": r["cmax_renal_bilat_uM"],
            "AUC_Kid_Irrad_uM_h": r["auc_renal_irrad_uM_h"],
            "AUC_Liver_uM_h": r["auc_liver_uM_h"],
            "RTI_Irrad": r["rti_irrad_kid_over_liv"],
            "Ratio_Nom_Irrad": r["ratio_Cmax_over_Cref_nominal_irrad"],
            "Ratio_Unb_fu0.015": r["ratio_Cmax_over_Cref_unbound_fu0p015"],
            "Ratio_Unb_fu0.050": r["ratio_Cmax_over_Cref_unbound_fu0p050"],
            "T_gt_10uM_Irrad_h": r["time_above_10uM_irrad_h"],
        })
    df_arch = pd.DataFrame(arch_rows)
    df_arch.to_csv(os.path.join(OUT_TABLES, "paper2_module6_architecture_comparison.csv"), index=False)
    print(df_arch.to_string(index=False))

    # 5. L_crit Design Space Phase Map
    print("\n[5] L_crit DESIGN SPACE (Required fg/bubble for Irradiated Mouse Kidney Cmax >= 10 uM):")
    e_grid = np.array([0.05, 0.10, 0.15, 0.25, 0.35, 0.50])
    l_grid = np.array([1, 2, 6, 15, 30, 50, 100, 150, 250, 350, 500], dtype=float)
    design_rows = []
    l_crit_summary = {}
    for n_mb in [2e8, 5e8, 1e9]:
        l_crit_summary[f"N_MB_{n_mb:.0e}"] = {}
        for e_val in e_grid:
            r_unit = simulate_pbpk_v2(pm, architecture="Arch2_Tethered_MB", n_bubbles=n_mb,
                                      L_bubble_fg=100.0, f_dest=0.80, E_endo=float(e_val))
            cmax_per_100fg = r_unit["cmax_renal_irrad_uM"]
            l_crit_nom = 100.0 * (10.0 / max(cmax_per_100fg, 1e-9))
            l_crit_unb_005 = 100.0 * (24.0 / max(cmax_per_100fg, 1e-9))
            l_crit_summary[f"N_MB_{n_mb:.0e}"][f"E_endo_{e_val:.2f}"] = {
                "L_crit_nominal_10uM_fg": round(l_crit_nom, 1),
                "L_crit_unbound_fu0p05_fg": round(l_crit_unb_005, 1),
                "cmax_at_50fg_uM": round(cmax_per_100fg * 0.5, 2),
            }
            for l_val in l_grid:
                c_pred = cmax_per_100fg * (l_val / 100.0)
                design_rows.append({
                    "N_MB": n_mb, "E_endo": float(e_val), "L_bubble_fg": float(l_val),
                    "Dose_mg_kg": round((n_mb * l_val * 1e-12) / 0.025, 4),
                    "Cmax_Kid_Irrad_uM": round(c_pred, 3),
                    "Meets_10uM_Nominal": bool(c_pred >= 10.0),
                })
        print(f"    N_MB = {n_mb:.0e}: L_crit (nominal 10 uM) = "
              f"{[l_crit_summary[f'N_MB_{n_mb:.0e}'][f'E_endo_{e:.2f}']['L_crit_nominal_10uM_fg'] for e in e_grid]} fg/bub")
    pd.DataFrame(design_rows).to_csv(os.path.join(OUT_TABLES, "paper2_module6_Lcrit_design_space.csv"), index=False)

    # 6. DKD Stage Scenario Sensitivity (Exact Irradiated Compartment — Mouse & Human Allometric)
    print("\n[6] DKD STAGE SCENARIOS (Explicit Irradiated Compartment: Mouse f_irrad=0.50, Human f_irrad=0.25):")
    stage_rows = []
    for sp in ["mouse", "human"]:
        for st in ["early_G1_G2", "moderate_G3a", "advanced_G3b_G4"]:
            ps = get_pbpk_params(sp, dkd_stage=st, cal_vec=best_cal)
            n_mb_sp = 5e8 if sp == "mouse" else 1.4e11  # ~1.1 mL gas in 70 kg human (~0.02% blood vol)
            r_a2 = simulate_pbpk_v2(ps, architecture="Arch2_Tethered_MB", n_bubbles=n_mb_sp,
                                    L_bubble_fg=50.0, f_dest=0.80, E_endo=0.15)
            r_a3 = simulate_pbpk_v2(ps, architecture="Arch3_CoAdmin_Nano_BlankMB", dose_mg_kg=5.0, alpha_utmd_ps=6.0)
            stage_rows.append({
                "Species": sp, "DKD_Stage": st,
                "Arch2_50fg_Cmax_Irrad_uM": r_a2["cmax_renal_irrad_uM"],
                "Arch2_50fg_RTI": r_a2["rti_irrad_kid_over_liv"],
                "Arch3_5mgkg_Cmax_Irrad_uM": r_a3["cmax_renal_irrad_uM"],
                "Arch3_5mgkg_RTI": r_a3["rti_irrad_kid_over_liv"],
            })
    df_stage = pd.DataFrame(stage_rows)
    df_stage.to_csv(os.path.join(OUT_TABLES, "paper2_module6_dkd_stage_scenarios.csv"), index=False)
    print(df_stage.to_string(index=False))

    out_json = {
        "generated_at": datetime.datetime.now().isoformat(),
        "plan_version": "v2.1",
        "module5_mass_balance": mb,
        "module5_rupture_mi_insitu_thresholds_1MHz": rupture_thresholds,
        "module6_calibration_chen2005": {
            "fitted_params": dict(zip(par_names, [round(float(x), 4) for x in best_cal])),
            "param_se": dict(zip(par_names, [round(float(x), 4) for x in se_par])),
            "param_cv_pct": dict(zip(par_names, [round(float(100 * s / b), 1) for s, b in zip(se_par, best_cal)])),
            "jacobian_cond_num": round(cond_num, 2),
            "param_corr_matrix": np.round(corr_mat, 3).tolist(),
            "AFE": round(cal_afe, 3),
            "AAFE": round(cal_aafe, 3),
            "F_oral_predicted_pct": round(float(cal_preds[4]), 2),
        },
        "module6_external_validation_blind": {
            "studies": ["Yang et al. 2016 (Sci Rep, doi:10.1038/srep35460, PO 100 mg/kg)",
                        "Khaled et al. 2003 (DDIP, doi:10.1081/DDC-120018375, IV 50 mg/kg)"],
            "aglycone_AFE": round(ext_agly_afe, 3),
            "aglycone_AAFE": round(ext_agly_aafe, 3),
            "records": df_ext.to_dict(orient="records"),
        },
        "module6_architecture_comparison_mouse": arch_rows,
        "module6_Lcrit_design_space_mouse": l_crit_summary,
        "module6_dkd_stage_scenarios": stage_rows,
    }
    json_path = os.path.join(OUT_TABLES, "results_paper2.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out_json, f, indent=2, ensure_ascii=False)
    print(f"\nSaved Single Source of Truth -> {json_path}")


if __name__ == "__main__":
    main()
