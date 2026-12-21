#!/usr/bin/env python3
"""
Paper 2 v8.1 Incremental Data Table Update:
  - Adds Arch 2b 15 min RES 100%, dose-normalized AUC/Dose, symmetric total-payload
    kidney/liver ratio (Sym_Tot), and explicit 3-case K_x equilibrium blood retention
    audit into Paper2_v8_Final/table_v81_dual_liver_and_dose_norm.csv and JSON patch.
"""
import os, sys, json
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(BASE_DIR, "02_scripts")
V8_DIR = os.path.join(BASE_DIR, "03_results_tables", "Paper2_v8_Final")
sys.path.insert(0, SCRIPTS_DIR)
import step9_paper2_v8_decircularize as s9

jv5 = json.load(open(os.path.join(BASE_DIR, "03_results_tables", "results_paper2.json"), encoding="utf-8"))
cal = jv5["module6_calibration_chen2005"]["fitted_params"]
cal_vec = [cal["cl_sys_scale"], cal["kp_tis_scale"], cal["v_conj_scale"], cal["cl_conj_scale"]]
p_m = s9.p2base.get_pbpk_params("mouse", "normal", cal_vec=cal_vec)

specs = [
    ("Oral_Free (50 mg/kg, PBPK-pred. ref)", "Oral_Free", dict(dose_mg_kg=50.0)),
    ("IV_Free (0.769 mg/kg, Arch 2b-matched)", "IV_Free", dict(dose_mg_kg=0.769)),
    ("IV_Free (10 mg/kg, Arch 3b-matched)", "IV_Free", dict(dose_mg_kg=10.0)),
    ("Arch 1: Monolayer (nominal k_leak=0.12/h)", "Arch1_Monolayer_MB", dict(M_gas_ug_per_uL=0.185, t_half_np_rel_h=0.0, k_mb_leak=0.12)),
    ("Arch 1: Monolayer (t1/2,leak=1 min)", "Arch1_Monolayer_MB", dict(M_gas_ug_per_uL=0.185, t_half_np_rel_h=0.0, k_mb_leak=np.log(2)/(1/60))),
    ("Arch 1: Monolayer (t1/2,leak=10 s)", "Arch1_Monolayer_MB", dict(M_gas_ug_per_uL=0.185, t_half_np_rel_h=0.0, k_mb_leak=np.log(2)/(10/3600))),
    ("Arch 1: Monolayer (t1/2,leak=2 s)", "Arch1_Monolayer_MB", dict(M_gas_ug_per_uL=0.185, t_half_np_rel_h=0.0, k_mb_leak=np.log(2)/(2/3600))),
    ("Arch 2b: Rapid NP 15 min (RES 50%)", "Arch2_Tethered_MB", dict(M_gas_ug_per_uL=4.70, t_half_np_rel_h=0.25, res_to_liver_frac=0.50)),
    ("Arch 2b: Rapid NP 15 min (RES 100%)", "Arch2_Tethered_MB", dict(M_gas_ug_per_uL=4.70, t_half_np_rel_h=0.25, res_to_liver_frac=1.00)),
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
for lbl, arch, kw in specs:
    r = s9.simulate_pbpk_v8(p_m, arch, **kw)
    r["auc24_kid_per_mgkg"] = round(r["auc24_kid_agly_uM_h"] / r["dose_mg_kg"], 2)
    rows.append({"Scenario": lbl, **r})

df = pd.DataFrame(rows)
df.to_csv(os.path.join(V8_DIR, "table_v81_dual_liver_and_dose_norm.csv"), index=False)

kx_audit = {}
for name, kx in [("MD_Kx_1792", 1792.0), ("Exp_logKp3p8_molefrac_6310", 10 ** 3.8), ("Exp_logKp3p8_volx40_252383", (10 ** 3.8) * 40.0)]:
    term = kx * (13.92e-6 / 55.5)
    kx_audit[name] = {"Kx": round(kx, 1), "f_ret_blood_eq": float(f"{term / (1.0 + 65.67 + term):.3e}")}

json_path = os.path.join(V8_DIR, "results_paper2_v8_final.json")
jv8 = json.load(open(json_path, encoding="utf-8"))
jv8["v81_dual_liver_and_dose_norm"] = rows
jv8["v81_kx_retention_audit"] = kx_audit
jv8["v81_polydisperse_distribution_exact"] = {
    "distribution": "Clipped log-normal: R_med=1.25 um, sigma_ln=0.35, clipped [0.60, 2.50] um",
    "E_R_um": 1.321, "E_R2_um2": 1.947, "E_R3_um3": 3.166, "R32_um": 1.627,
    "mean_bubble_vol_fL": 13.262, "N_MB_poly_at_4p0906uL": "3.084e+08",
    "equiv_monodisperse_1p25um_N_MB": "5.000e+08",
    "np_100nm_total_mass_fg": 0.6283, "np_100nm_10wt_active_que_fg": 0.06283,
}
with open(json_path, "w", encoding="utf-8") as fh:
    json.dump(jv8, fh, indent=2)
print("Saved v8.1 table & JSON patch successfully. Max mass err:", max(r["mass_err"] for r in rows))
