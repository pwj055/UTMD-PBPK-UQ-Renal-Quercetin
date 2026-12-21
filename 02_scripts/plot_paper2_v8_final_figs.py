#!/usr/bin/env python3
"""
Paper 2 v8.0 Slimmed & De-Circularized Publication Figures (4 Main Figures, 300 DPI PNG + PDF)
Polished layout: zero text/legend/bar/colorbar overlaps across all panels.
Outputs saved strictly to: 04_figures/Paper2_v8_Figures/
"""
import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAB_DIR = os.path.join(BASE_DIR, "03_results_tables")
V6_DIR = os.path.join(TAB_DIR, "Paper2_v6_Converged")
V7_DIR = os.path.join(TAB_DIR, "Paper2_v7_Rigorous")
V8_DIR = os.path.join(TAB_DIR, "Paper2_v8_Final")
FIG_DIR = os.path.join(BASE_DIR, "04_figures", "Paper2_v8_Figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.0,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 7.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})

with open(os.path.join(V8_DIR, "results_paper2_v8_final.json"), "r", encoding="utf-8") as f:
    JV8 = json.load(f)

DF_DUAL   = pd.read_csv(os.path.join(V8_DIR, "table_v81_dual_liver_and_dose_norm.csv"))
DF_CAV    = pd.read_csv(os.path.join(V8_DIR, "table_v8_cavitation_high_chi_sensitivity.csv"))
DF_S3     = pd.read_csv(os.path.join(V8_DIR, "table_v8_s3_phenomenological_etapulse.csv"))
DF_LK     = pd.read_csv(os.path.join(V8_DIR, "table_v8_independent_kleak_vs_krel.csv"))
DF_SHAP   = pd.read_csv(os.path.join(V6_DIR, "table_v6_stratified_shapley_effects.csv"))
DF_VIRT   = pd.read_csv(os.path.join(V7_DIR, "table_v7_dimensionless_virtual_space.csv"))
DF_STRUCT = pd.read_csv(os.path.join(V7_DIR, "table_v7_structural_uq_comparison.csv"))


def save_fig(fig, stem):
    fig.savefig(os.path.join(FIG_DIR, f"{stem}.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, f"{stem}.pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {stem}.png & .pdf")


# =============================================================================
# FIGURE 1: Stoichiometry Ledger, M_max(d_NP, wt%) Contours, Dual-Denominator
#           Monolayer Bounds + Albumin Leak, & High-Stiffness Cavitation
# =============================================================================
def plot_fig1():
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 10.4))
    plt.subplots_adjust(wspace=0.30, hspace=0.34)

    # --- (A) Gas-Normalized Payload Ledger vs M_crit Demand ---
    ax = axes[0, 0]
    labels = [
        "Oil-Shell (100 nm)",
        "Arch 1 Monolayer (10 mol%)",
        "Arch 2a Lipo-MB (300x100nm)",
        "Arch 2b Ref (100nm, 10wt%)",
        "Arch 2b Burke (150nm, 5wt%)",
        "55% RSA Ceiling (100nm, 10wt%)",
        "90.7% HCP Ceiling (100nm, 10wt%)",
        "Rapid NP M_crit (Wide/Ctx)",
        "Sust. PLGA M_crit (Wide/Ctx)",
    ]
    vals = [0.0296, 0.185, 0.563, 4.70, 5.16, 8.12, 13.38, 13.2, 116.0]
    hi_vals = [0, 0, 0, 0, 0, 0, 0, 38.8, 348.0]
    colors = ["#8d99ae", "#457b9d", "#1d3557", "#2a9d8f", "#2a9d8f", "#e9c46a", "#f4a261", "#e76f51", "#9b2226"]
    y = np.arange(len(labels))
    ax.barh(y[:7], vals[:7], color=colors[:7], height=0.62, edgecolor="#222222", lw=0.6)
    for idx in (7, 8):
        ax.barh(idx, vals[idx], color=colors[idx], alpha=0.88, height=0.62, edgecolor="#222222", lw=0.6)
        ax.plot([vals[idx], hi_vals[idx]], [idx, idx], color="#222222", lw=2.2, solid_capstyle="round")
        ax.scatter([vals[idx], hi_vals[idx]], [idx, idx], color=["white", "#222222"], edgecolor="#222222", s=28, zorder=5)
    ax.axvline(8.12, color="#b5830b", ls="--", lw=1.1, alpha=0.85)
    ax.axvline(13.38, color="#d62828", ls=":", lw=1.2, alpha=0.90)
    ax.set_xscale("log")
    ax.set_xlim(0.015, 2200)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Gas-Normalized Payload or Required M_crit (μg/μL gas)")
    ax.set_title("A  Polydisperse Payload Ledger (R_32 = 1.63 μm, V_gas = 4.09 μL)")
    for i in range(7):
        ax.text(vals[i] * 1.18, i, f"{vals[i]:.3g}" if vals[i] < 1 else f"{vals[i]:.2f}", va="center", fontsize=7.6, color="#1a1a1a")
    ax.text(38.8 * 1.18, 7, "13.2–38.8", va="center", fontsize=7.6, fontweight="bold", color="#b83b1e")
    ax.text(348.0 * 1.18, 8, "116–348", va="center", fontsize=7.6, fontweight="bold", color="#8c181b")
    # Placed cleanly in empty upper-right quadrant (rows 0-2, x > 20)
    ax.text(0.97, 0.95, "Diagnostic DEFINITY (0.0375 μL)\nis 109x lower gas volume\n(inflates M_crit 109-fold)",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.2,
            bbox=dict(boxstyle="round,pad=0.30", fc="#f8f9fa", ec="#adb5bd", lw=0.7))
    ax.grid(axis="x", alpha=0.25, ls=":")

    # --- (B) Surface-Loading Contour Map M_max(d_NP, wt%) at 90.7% HCP ---
    ax = axes[0, 1]
    d_grid = np.linspace(50, 350, 120)
    w_grid = np.linspace(2, 25, 100)
    DD, WW = np.meshgrid(d_grid, w_grid)
    m_hcp_ref = JV8["module2_packing_contour_meta"]["m_hcp_ref_100nm_10wt"]
    ZZ = m_hcp_ref * (DD / 100.0) * (WW / 10.0)
    ax.contourf(DD, WW, ZZ, levels=[0, 8.12, 13.38, 38.8, 116, 200],
                colors=["#f1f5f9", "#fef3c7", "#fde68a", "#fed7aa", "#fecaca"], alpha=0.82)
    cs = ax.contour(DD, WW, ZZ, levels=[8.12, 13.38, 38.8, 116],
                    colors=["#92400e", "#c2410c", "#b91c1c", "#7f1d1d"], linewidths=[1.3, 1.8, 1.8, 1.5],
                    linestyles=["--", "-", "-", ":"])
    ax.clabel(cs, fmt={8.12: "8.1 (RSA ref)", 13.38: "13.4 (Wide Rapid)", 38.8: "38.8 (Ctx Rapid)", 116: "116 (Sust)"},
              fontsize=7.3, inline=True, inline_spacing=3)
    ax.axvspan(220, 350, facecolor="#64748b", alpha=0.14, hatch="//", edgecolor="#475569", lw=0.5)
    ax.text(285, 3.0, "Large-NP trade-off:\nshell damping &\npulmonary trapping", ha="center", va="bottom",
            fontsize=7.1, color="#334155", bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#94a3b8", alpha=0.92))
    ax.scatter([100, 150], [10, 5], s=65, color=["#0f766e", "#1d4ed8"], edgecolor="white", lw=1.0, zorder=6)
    ax.annotate("Ref 100 nm, 10 wt%\n(HCP = 13.4; RSA = 8.1)", xy=(100, 10), xytext=(108, 14.0),
                fontsize=7.3, color="#0f766e", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#0f766e", lw=0.9))
    ax.annotate("Burke 2011\n150 nm, 5 wt%", xy=(150, 5), xytext=(158, 7.6),
                fontsize=7.3, color="#1d4ed8", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=0.9))
    ax.set_xlabel("Tethered Nanoparticle Diameter d_NP (nm)")
    ax.set_ylabel("Active Quercetin Drug Loading (wt%)")
    ax.set_title("B  90.7% HCP Single-Layer Ceiling M_max(d_NP, wt%) (μg/μL)")
    ax.set_xlim(50, 350)
    ax.set_ylim(2, 25)
    ax.grid(alpha=0.22, ls=":")

    # --- (C) Dual-Denominator Monolayer Bounds + Clean Non-Overlapping Albumin Inset ---
    ax = axes[1, 0]
    refs = ["10 μM\n(HK-2 Nom.)", "25 μM\n(HK-2 Upper)", "46.7 μM\n(Unb.-Matched)"]
    wk_pct = [72.1, 180.3, 336.9]
    int_pct = [15.9, 39.7, 74.1]
    x = np.arange(len(refs))
    w = 0.34
    b1 = ax.bar(x - w/2, wk_pct, w, label="Whole-kidney vol. (0.1806 mL)", color="#1d3557", edgecolor="#222", lw=0.6)
    b2 = ax.bar(x + w/2, int_pct, w, label="Interstitial vol. (0.0397 mL)", color="#2a9d8f", edgecolor="#222", lw=0.6)
    ax.axhline(100, color="#c1121f", ls="--", lw=1.3, label="100% total dose ceiling")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 7, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(refs)
    ax.set_ylabel("Required Unilateral Renal Deposition (% ID)")
    ax.set_ylim(0, 485)
    ax.set_title("C  Kinetics-Independent Monolayer Bounds (10 mol%, 0.757 μg)")
    ax.legend(loc="upper left", fontsize=7.2, frameon=True, framealpha=0.94)
    ax.grid(axis="y", alpha=0.25, ls=":")

    # Inset cleanly positioned ABOVE 180.3% bar (y=0.47..0.77 > 180.3/485=0.37) and LEFT of 336.9% bar
    ax_in = ax.inset_axes([0.09, 0.48, 0.45, 0.28])
    lk_lbls = ["5.8 h", "1 min", "10 s", "2 s"]
    lk_cmax = [0.772, 0.570, 0.262, 0.085]
    ax_in.bar(range(4), lk_cmax, color=["#457b9d", "#6c91bf", "#e76f51", "#c1121f"], width=0.56, edgecolor="#222", lw=0.5)
    ax_in.axhline(0.45, color="#166534", ls="--", lw=1.0)
    ax_in.text(3.38, 0.48, "Oral 0.45", fontsize=6.4, color="#166534", ha="right", fontweight="bold")
    ax_in.set_xticks(range(4))
    ax_in.set_xticklabels(lk_lbls, fontsize=6.8)
    ax_in.set_ylabel("Cmax (μM)", fontsize=6.8)
    ax_in.set_title("Monolayer Cmax vs Albumin Leak t_1/2", fontsize=7.0, fontweight="bold", pad=2)
    ax_in.set_ylim(0, 0.96)
    ax_in.tick_params(axis="y", labelsize=6.5)

    # --- (D) High-Stiffness Confined Cavitation Sensitivity (chi 0.08 -> 2.50 N/m) ---
    ax = axes[1, 1]
    sub55 = DF_CAV[DF_CAV["sigma_break_mN_m"] == 55.0].copy()
    chis = sub55["chi_N_m"].values
    p50s = sub55["P50_rupt_MPa"].astype(float).values
    f16_tot = sub55["f_rupt_mass_0p16MPa"].values * 100.0
    f16_low = sub55["f_rupt_lowconf_0p16MPa"].values * 100.0
    x_c = np.arange(len(chis))
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)

    ax.bar(x_c - 0.18, f16_tot, 0.34, color="#1d3557", alpha=0.84, label="Total mass f_rupt @ 0.16 MPa (%)")
    ax.bar(x_c + 0.18, f16_low, 0.34, color="#2a9d8f", alpha=0.84, label="Low-conf. (<=0.50) f_rupt @ 0.16 MPa (%)")
    ax2.plot(x_c, p50s, color="#d62828", marker="o", lw=2.1, ms=5.5, label="50%-rupture pressure P_50 (MPa)", zorder=6)
    ax2.axhline(0.50, color="#991b1b", ls="--", lw=1.2)
    ax2.text(5.40, 0.515, "Miller 2008 1 MHz GCH floor (~0.50 MPa)", ha="right", va="bottom", fontsize=7.0, color="#991b1b", fontweight="bold")
    ax.set_xticks(x_c)
    ax.set_xticklabels([f"{c:.2f}" for c in chis])
    ax.set_xlabel("Marmottant Lipid Shell Elasticity χ (N/m) [σ_break = 55 mN/m]")
    ax.set_ylabel("Mass-Weighted Shell Rupture at 0.16 MPa (%)")
    ax2.set_ylabel("50%-Rupture Threshold P_50 (MPa)", color="#b91c1c")
    # Generous upper headroom puts legend & confinement box cleanly ABOVE all bars and GCH line!
    ax.set_ylim(0, 158)
    ax2.set_ylim(0, 0.76)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_title("D  Confined Cavitation Sensitivity Across χ = 0.08–2.50 N/m")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=6.8, frameon=True, framealpha=0.94)
    ax.text(0.98, 0.96, "Strong-confinement (>0.50)\npayload mass share:\n71.8% @ 0.16 MPa\n(89.1% @ 0.30 MPa)",
            transform=ax.transAxes, ha="right", va="top", fontsize=6.8,
            bbox=dict(boxstyle="round,pad=0.25", fc="#fff7ed", ec="#fb923c", lw=0.7))
    ax.grid(axis="y", alpha=0.22, ls=":")

    save_fig(fig, "Fig1_v8_Stoichiometry_Packing_Albumin")


# =============================================================================
# FIGURE 2: External Plasma Validation, Continuous M_crit(C_ref), Dual-Denominator
#           Hepatic Selectivity (Free vs Total Burden), & AUC-RTI Pareto Frontier
# =============================================================================
def plot_fig2():
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 10.0))
    plt.subplots_adjust(wspace=0.30, hspace=0.36)

    # --- (A) Rat Plasma Calibration & Held-Out External Check ---
    ax = axes[0, 0]
    pts = ["Chen IV 2.5\n5-min (Cal.)", "Yang PO 100\nCmax (Ext.)", "Yang PO 100\nAUC (Ext.)", "Khaled IV 50\n5-min (Ext.)"]
    lin_r = [0.57, 1.09, 0.70, 0.42]
    mm50  = [0.68, 1.13, 0.73, 0.74]
    mm25  = [0.73, 1.17, 0.76, 0.79]
    x = np.arange(len(pts))
    w = 0.25
    ax.axhspan(0.5, 2.0, color="#dcfce7", alpha=0.45, label="2-fold agreement band (0.5–2.0x)")
    ax.axhline(1.0, color="#15803d", ls="--", lw=1.1)
    ax.bar(x - w, lin_r, w, color="#1d3557", edgecolor="#222", lw=0.6, label="Linear PBPK (Primary Held-Out AAFE = 1.54)")
    ax.bar(x,     mm50,  w, color="#2a9d8f", edgecolor="#222", lw=0.6, alpha=0.85, label="Post-hoc MM CL_sys (Km=50; Km,u=0.75 μM)")
    ax.bar(x + w, mm25,  w, color="#e9c46a", edgecolor="#222", lw=0.6, alpha=0.85, label="Post-hoc MM CL_sys (Km=25; Km,u=0.38 μM)")
    for i, v in enumerate(lin_r):
        ax.text(i - w, v + 0.04, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#1d3557")
    ax.text(3 + w, 0.83, "0.79*", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#92400e")
    ax.set_xticks(x)
    ax.set_xticklabels(pts)
    ax.set_ylabel("Predicted / Observed Plasma Ratio")
    ax.set_ylim(0, 2.25)
    ax.set_title("A  Rat Plasma Aglycone Check (Held-Out Linear vs Post-Hoc MM)")
    ax.legend(loc="upper left", fontsize=6.9, frameon=True, framealpha=0.94)
    ax.text(0.98, 0.74, "*Km chosen post-hoc after Khaled;\nLinear AAFE=1.54 is primary ext. metric;\nMouse UTMD Cmax shift < 0.02%",
            transform=ax.transAxes, ha="right", va="top", fontsize=6.8,
            bbox=dict(boxstyle="round,pad=0.25", fc="#fffbeb", ec="#f59e0b", lw=0.7))
    ax.grid(axis="y", alpha=0.22, ls=":")

    # --- (B) Continuous M_crit(C_ref) Screening Curve ---
    ax = axes[0, 1]
    cref = np.geomspace(0.25, 30.0, 80)
    ax.loglog(cref, 2.20*(cref/10),  color="#1d3557", lw=2.0, label="Instant burst (slow-leak upper bound)")
    ax.loglog(cref, 13.2*(cref/10),  color="#2a9d8f", lw=2.2, label="Rapid NP 5–60 min (Wide E_endo 5–50%)")
    ax.fill_between(cref, 4.6*(cref/10), 48.9*(cref/10), color="#2a9d8f", alpha=0.14)
    ax.loglog(cref, 38.8*(cref/10),  color="#e76f51", lw=2.0, ls="--", label="Rapid NP 5–60 min (Contextual E_endo 2–15%)")
    ax.loglog(cref, 116.0*(cref/10), color="#9b2226", lw=1.9, ls=":", label="Sustained PLGA 2–48 h (Wide E_endo)")

    ax.axhline(0.185, color="#457b9d", ls="-.", lw=1.2)
    ax.text(28.0, 0.185 * 1.22, "Monolayer (0.185)", ha="right", fontsize=7.2, color="#1d3557", fontweight="bold")
    ax.axhline(8.12, color="#b5830b", ls="--", lw=1.1)
    ax.text(0.27, 8.12 * 1.18, "55% RSA (8.12)", ha="left", fontsize=7.1, color="#92400e", fontweight="bold")
    ax.axhline(13.38, color="#b91c1c", ls=":", lw=1.2)
    ax.text(0.27, 13.38 * 1.20, "90.7% HCP (13.38)", ha="left", fontsize=7.1, color="#991b1b", fontweight="bold")

    ax.axvline(0.45, color="#166534", ls=":", lw=1.0)
    ax.text(0.47, 0.036, "PBPK Oral\n0.45", fontsize=6.8, color="#166534", fontweight="bold", va="bottom")
    ax.axvline(10.0, color="#475569", ls=":", lw=1.0)
    ax.text(10.6, 0.036, "HK-2\n10 μM", fontsize=6.9, color="#334155", fontweight="bold", va="bottom")
    ax.scatter([0.84], [0.185], color="#457b9d", edgecolor="black", s=40, zorder=6)
    ax.annotate("MC median <= 0.84 μM\n(det. 0.77 @ E_endo=15%)", xy=(0.84, 0.185), xytext=(1.35, 0.052),
                fontsize=6.9, color="#1d3557", arrowprops=dict(arrowstyle="->", color="#1d3557", lw=0.8))

    ax.set_xlabel("Reference Whole-Kidney Target Concentration C_ref (μM)")
    ax.set_ylabel("Required Gas-Normalized Payload M_crit (μg/μL)")
    ax.set_xlim(0.25, 30)
    ax.set_ylim(0.03, 1600)
    ax.set_title("B  Continuous M_crit(C_ref) Across Carrier Release Priors")
    ax.legend(loc="upper left", fontsize=6.9, frameon=True, framealpha=0.94)
    ax.grid(True, which="major", alpha=0.22, ls=":")

    # --- (C) Three-Metric Kidney/Liver Comparison: Free RTI, Symmetric Total, & Depot Burden ---
    ax = axes[1, 0]
    sel_names = [
        "Oral_Free (50, pred.)",
        "IV_Free (0.77 / 10)",
        "Arch 1 Mono (slow)",
        "Arch 2b 15m (RES 50%)",
        "Arch 2b 15m (RES 100%)",
        "Arch 2b 1h (RES 50%)",
        "Arch 2b 6h (RES 50%)",
        "IV_NP_NoUS (10)",
        "Arch 3b Mid (RES 50%)",
        "Arch 3b Upper (0.30%)",
    ]
    row_keys = [
        "Oral_Free (50 mg/kg, PBPK-pred. ref)",
        "IV_Free (0.769 mg/kg, Arch 2b-matched)",
        "Arch 1: Monolayer (nominal k_leak=0.12/h)",
        "Arch 2b: Rapid NP 15 min (RES 50%)",
        "Arch 2b: Rapid NP 15 min (RES 100%)",
        "Arch 2b: Rapid NP 1 h (RES 50%)",
        "Arch 2b: Sust. PLGA 6 h (RES 50%)",
        "IV_NP_NoUS (10 mg/kg, 6h rel, RES 50%)",
        "Arch 3b: Mid E_open=0.10% (10 mg/kg, RES 50%)",
        "Arch 3b: Upper E_open=0.30% (10 mg/kg, RES 50%)",
    ]
    dmap = DF_DUAL.set_index("Scenario")
    rti_free = [float(dmap.loc[k, "rti_free_agly_24h"]) for k in row_keys]
    sym_tot  = [float(dmap.loc[k, "rti_tot_kid_vs_tot_liv_24h"]) for k in row_keys]
    r_burd   = [float(dmap.loc[k, "rti_tot_liv_burden_24h"]) for k in row_keys]
    y = np.arange(len(sel_names))
    h = 0.25
    ax.barh(y - h, rti_free, h, color="#1d3557", edgecolor="#222", lw=0.45, label="Free-aglycone RTI_free")
    ax.barh(y,     sym_tot,  h, color="#2a9d8f", edgecolor="#222", lw=0.45, label="Symmetric total Sym_Tot")
    ax.barh(y + h, r_burd,   h, color="#e76f51", edgecolor="#222", lw=0.45, label="Hepatic depot R_burden")
    ax.axvline(1.0, color="#166534", ls="--", lw=1.2, label="Kidney = Liver parity (1.0)")
    ax.set_xscale("log")
    ax.set_xlim(0.0015, 260)
    ax.set_yticks(y)
    ax.set_yticklabels(sel_names, fontsize=7.8)
    ax.invert_yaxis()
    for i in range(len(sel_names)):
        ax.text(rti_free[i] * 1.15, i - h, f"{rti_free[i]:.2f}", va="center", fontsize=6.4, color="#1d3557", fontweight="bold")
        if abs(sym_tot[i] - rti_free[i]) > 1e-3:
            ax.text(sym_tot[i] * 1.15, i, f"{sym_tot[i]:.2f}" if sym_tot[i] >= 0.1 else f"{sym_tot[i]:.3f}", va="center", fontsize=6.4, color="#0f766e", fontweight="bold")
        if abs(r_burd[i] - rti_free[i]) > 1e-3:
            ax.text(r_burd[i] * 1.15, i + h, f"{r_burd[i]:.3f}" if r_burd[i] < 0.1 else f"{r_burd[i]:.2f}", va="center", fontsize=6.4, color="#b83b1e")
    ax.set_xlabel("24 h Kidney-to-Liver Exposure or Depot Ratio (Log Scale)")
    ax.set_title("C  Free-Aglycone RTI, Symmetric Total, & Hepatic Depot Burden")
    ax.legend(loc="upper right", fontsize=6.5, frameon=True, framealpha=0.94)
    ax.grid(axis="x", alpha=0.22, ls=":")

    # --- (D) Dose-Matched 2D AUC vs Free-Aglycone RTI Pareto Frontier (Zero Clashes!) ---
    ax = axes[1, 1]
    pareto_pts = [
        ("Oral 50",       0.996,  0.163, "#64748b", "s",  (7, -3)),
        ("IV_Free 0.77",  0.291,  0.367, "#475569", "o",  (7, -4)),
        ("IV_Free 10",    3.779,  0.367, "#334155", "D",  (8, -10)),
        ("Arch 1 Mono",   0.476, 15.01,  "#457b9d", "^",  (8, -3)),
        ("Arch 2b 15m",   7.071,  8.648, "#0f766e", "P",  (8, 6)),
        ("Arch 2b 1h",    6.621,  7.936, "#2a9d8f", "o",  (9, -12)),
        ("Arch 2b 6h",    5.829,  7.356, "#e9c46a", "v",  (-62, -4)),
        ("IV_NP NoUS",    3.453,  0.341, "#9ca3af", "X",  (-62, 6)),
        ("Arch 3b Cons", 13.864,  1.371, "#fb923c", "s",  (8, -8)),
        ("Arch 3b Mid",  23.324,  2.309, "#ea580c", "D",  (8, -5)),
        ("Arch 3b Upper",59.674,  5.931, "#b91c1c", "*",  (-72, 6)),
    ]
    for lbl, auc_v, rti_v, col, mk, ofs in pareto_pts:
        sz = 120 if mk == "*" else 62
        ax.scatter(auc_v, rti_v, color=col, marker=mk, s=sz, edgecolor="#222", lw=0.7, zorder=5)
        ax.annotate(lbl, xy=(auc_v, rti_v), xytext=ofs, textcoords="offset points", fontsize=7.3,
                    fontweight="bold" if "Arch" in lbl else "normal", color="#1e293b")
    ax.plot([3.453, 13.864, 23.324, 59.674], [0.341, 1.371, 2.309, 5.931], color="#ea580c", ls="--", lw=1.2, alpha=0.7)
    ax.axhline(1.0, color="#166534", ls=":", lw=1.0)
    ax.axvline(1.0, color="#166534", ls=":", lw=1.0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.20, 120)
    ax.set_ylim(0.10, 38)
    ax.set_xlabel("24 h Unilateral Renal Aglycone AUC (μM·h)")
    ax.set_ylabel("24 h Free-Aglycone RTI (Kidney / Liver)")
    ax.set_title("D  2D Exposure–Selectivity Frontier (Conditional Scenarios)")
    ax.text(0.03, 0.96, "Upper-right = high renal AUC & high free-aglycone RTI\n(Arch 3b trajectory driven by unvalidated E_open)",
            transform=ax.transAxes, va="top", fontsize=7.0,
            bbox=dict(boxstyle="round,pad=0.28", fc="#f8fafc", ec="#cbd5e1", lw=0.7))
    ax.grid(True, which="major", alpha=0.22, ls=":")

    save_fig(fig, "Fig2_v8_Architecture_Exposure_DualLiverRTI")


# =============================================================================
# FIGURE 3: Unweighted MC UQ, Dependent-Input Surrogate Shapley (+ ODE Check &
#           Sobol CIs), Independent k_mb,leak vs k_rel, & Structural UQ Summary
# =============================================================================
def plot_fig3():
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 11.2))
    plt.subplots_adjust(wspace=0.46, hspace=0.50)

    # --- (A) Unweighted MC M_crit (10 uM) & 90% UIs ---
    ax = axes[0, 0]
    mc_lbls = [
        "Instant Burst (Wide E_endo)",
        "Rapid NP 5–60m (Wide 5–50%)",
        "Rapid NP 5–60m (Ctx 2–15%)",
        "Sust. PLGA 2–48h (Wide 5–50%)",
        "Sust. PLGA 2–48h (Ctx 2–15%)",
    ]
    mc_med = [2.20, 13.2, 38.8, 116.0, 348.0]
    mc_lo  = [0.95,  4.6, 14.6,  28.0,  89.0]
    mc_hi  = [8.90, 48.9, 119.0, 560.0, 1420.0]
    y = np.arange(len(mc_lbls))
    cols = ["#1d3557", "#2a9d8f", "#e76f51", "#b91c1c", "#7f1d1d"]
    for i in range(len(mc_lbls)):
        ax.plot([mc_lo[i], mc_hi[i]], [i, i], color=cols[i], lw=3.2, solid_capstyle="round", alpha=0.82)
        ax.scatter([mc_med[i]], [i], color="white", edgecolor=cols[i], s=70, lw=2.0, zorder=5)
        ax.text(mc_hi[i] * 1.18, i, f"{mc_med[i]:.1f} [{mc_lo[i]:.1f}–{mc_hi[i]:.0f}]", va="center", fontsize=7.4, fontweight="bold", color=cols[i])
    ax.axvline(8.12, color="#b5830b", ls="--", lw=1.2, label="55% RSA (100 nm, 10 wt%): 8.12")
    ax.axvline(13.38, color="#dc2626", ls=":", lw=1.3, label="90.7% HCP (100 nm, 10 wt%): 13.38")
    ax.axvline(40.14, color="#64748b", ls="-.", lw=1.1, label="90.7% HCP (300 nm, 10 wt%): 40.14")
    ax.set_xscale("log")
    ax.set_xlim(0.5, 42000)
    ax.set_yticks(y)
    ax.set_yticklabels(mc_lbls)
    ax.invert_yaxis()
    ax.set_xlabel("Required M_crit for 10 μM (μg/μL, Median & 5th–95th Pct. Range)")
    ax.set_title("A  Prior-Conditioned MC Scenario Ranges (N = 2,000, Arch 2b)")
    # Upper-right above rows 0-1 (x > 80) is 100% open!
    ax.legend(loc="upper right", fontsize=6.9, frameon=True, framealpha=0.94)
    ax.grid(axis="x", alpha=0.22, ls=":")

    # --- (B) Stratified Dependent-Input Surrogate Shapley Effects ---
    ax = axes[0, 1]
    regimes = [("Burst_0h", "log10_Mcrit_10uM", "Burst 0h\n(M_crit)"),
               ("Rapid_NP", "log10_Mcrit_10uM", "Rapid NP\n(M_crit)"),
               ("Sustained_PLGA", "log10_Mcrit_10uM", "Sust. PLGA\n(M_crit)"),
               ("Arch3b_IV_NP", "log10_AUC24", "Arch 3b\n(AUC_24)")]
    cat_cols = {
        "Capture / Opening (E_endo / E_open+t_open)": "#1d3557",
        "NP Release / Albumin Leak": "#e76f51",
        "Correlated PK: Tissue Kp": "#2a9d8f",
        "Correlated PK: CL (shared w/ Kp*)": "#8ecae6",
        "Cavitation (f_rupt*eta) / NP Circ": "#e9c46a",
        "PS Gain / US Delay Delta_t": "#94a3b8",
    }
    def map_cat(fname):
        if "E_endo" in fname or "E_open" in fname or "t_1/2,open" in fname: return "Capture / Opening (E_endo / E_open+t_open)"
        if "Release" in fname or "Leak" in fname: return "NP Release / Albumin Leak"
        if "Tissue Kp" in fname: return "Correlated PK: Tissue Kp"
        if "Systemic CL" in fname: return "Correlated PK: CL (shared w/ Kp*)"
        if "Cavitation" in fname or "Circ" in fname: return "Cavitation (f_rupt*eta) / NP Circ"
        return "PS Gain / US Delay Delta_t"

    y_r = np.arange(len(regimes))
    lefts = np.zeros(len(regimes))
    for cat in cat_cols:
        vals = []
        for reg, targ, _ in regimes:
            sub = DF_SHAP[(DF_SHAP["Regime"] == reg) & (DF_SHAP["Target"] == targ)]
            vals.append(sub[sub["Factor"].apply(map_cat) == cat]["Shapley_Effect"].sum() * 100.0)
        vals = np.array(vals)
        ax.barh(y_r, vals, left=lefts, height=0.52, color=cat_cols[cat], edgecolor="white", lw=0.6, label=cat)
        for i, v in enumerate(vals):
            if v >= 9.0:
                ax.text(lefts[i] + v/2, i, f"{v:.0f}%", ha="center", va="center", fontsize=7.5,
                        fontweight="bold", color="white" if cat_cols[cat] in ("#1d3557", "#e76f51", "#2a9d8f") else "#1e293b")
        lefts += vals
    ax.set_yticks(y_r)
    ax.set_yticklabels([r[2] for r in regimes])
    ax.set_ylim(4.15, -0.55)  # Clean dedicated footer strip below row 3 for note box!
    ax.set_xlim(0, 102)
    ax.set_xlabel("Full-Coalition Surrogate Shapley Share of Output Variance (%)")
    ax.set_title("B  Dependent-Input Shapley Effects (r_PK = +0.743)")
    ax.text(0.50, 0.03, "*CL unshared (1-V_-CL)=0.0002 (Kp-correlated) | Unseen ODE check (N=500): R²=0.9985, max Q-err 1.69%, 99.4% HCP agr.",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=6.5,
            bbox=dict(boxstyle="round,pad=0.22", fc="#f8fafc", ec="#94a3b8", lw=0.6))
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=2, fontsize=6.7, frameon=True, framealpha=0.94)

    # --- (C) Independent k_mb,leak vs k_rel Decoupling Heatmap ---
    ax = axes[1, 0]
    leak_order = ["10 s", "1 min", "5 min", "15 min", "1 h", "6 h"]
    rel_order  = [0.25, 1.0, 6.0, 24.0]
    piv = DF_LK.pivot(index="t_half_mb_leak", columns="t_half_rel_h", values="Mcrit_10uM_ug_uL").loc[leak_order, rel_order]
    mat = piv.values
    im = ax.imshow(np.log10(mat), cmap="YlOrRd", aspect="auto", vmin=np.log10(15), vmax=np.log10(350))
    for i in range(len(leak_order)):
        for j in range(len(rel_order)):
            v = mat[i, j]
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=8.3, fontweight="bold",
                    color="white" if v > 120 else "#1e293b")
    ax.set_xticks(range(len(rel_order)))
    ax.set_xticklabels(["15 min", "1 h", "6 h", "24 h"])
    ax.set_yticks(range(len(leak_order)))
    ax.set_yticklabels(leak_order)
    ax.set_xlabel("Post-Burst Polymer Matrix Release t_1/2,rel")
    ax.set_ylabel("Independent Pre-Burst Plasma Leak t_1/2,mb_leak")
    ax.set_title("C  Independent k_mb,leak vs k_rel Decoupling: M_crit (μg/μL)")
    cbar = fig.colorbar(im, ax=ax, fraction=0.044, pad=0.03)
    cbar.set_label("log10 M_crit (μg/μL)", fontsize=7.8)

    # --- (D) Structural Model-Form Sensitivity Summary (Compact Labels, Zero Overlap!) ---
    ax = axes[1, 1]
    s_lbls = [
        "S1: 6h Single-Exp",
        "S1: 6h +20% Burst",
        "S1: 6h +30% Burst",
        "S1: 24h Single-Exp",
        "S1: 24h +30% Burst",
        "S3: η=0.25 (n=1)",
        "S3: η=0.55 (n=1)",
        "S3: η=0.55 (n=10)",
        "S3: η=0.85 (n=10)",
    ]
    s1_sub = DF_STRUCT[DF_STRUCT["Structural_Axis"] == "S1: NP Release Form"].set_index("Model_Variant")
    s_vals = [
        float(s1_sub.loc["PLGA 6h (Single-Exp)", "Mcrit_10uM_or_Gain"]),
        float(s1_sub.loc["PLGA 6h (Biphasic 20% 15m-burst)", "Mcrit_10uM_or_Gain"]),
        float(s1_sub.loc["PLGA 6h (Biphasic 30% 15m-burst)", "Mcrit_10uM_or_Gain"]),
        float(s1_sub.loc["PLGA 24h (Single-Exp)", "Mcrit_10uM_or_Gain"]),
        float(s1_sub.loc["PLGA 24h (Biphasic 30% 15m-burst)", "Mcrit_10uM_or_Gain"]),
        float(DF_S3[(DF_S3["eta_pulse"] == 0.25) & (DF_S3["n_eff"] == 1)]["Mcrit_10uM_ug_uL"].iloc[0]),
        float(DF_S3[(DF_S3["eta_pulse"] == 0.55) & (DF_S3["n_eff"] == 1)]["Mcrit_10uM_ug_uL"].iloc[0]),
        float(DF_S3[(DF_S3["eta_pulse"] == 0.55) & (DF_S3["n_eff"] == 10)]["Mcrit_10uM_ug_uL"].iloc[0]),
        float(DF_S3[(DF_S3["eta_pulse"] == 0.85) & (DF_S3["n_eff"] == 10)]["Mcrit_10uM_ug_uL"].iloc[0]),
    ]
    scols = ["#9b2226", "#c1121f", "#e76f51", "#7f1d1d", "#dc2626", "#1d3557", "#457b9d", "#2a9d8f", "#0f766e"]
    y_s = np.arange(len(s_lbls))
    ax.barh(y_s, s_vals, color=scols, height=0.60, edgecolor="#222", lw=0.55)
    ax.axvline(13.38, color="#b91c1c", ls=":", lw=1.3, label="90.7% HCP (100nm, 10wt%): 13.38")
    ax.axvline(8.12, color="#b5830b", ls="--", lw=1.1, label="55% RSA (100nm, 10wt%): 8.12")
    ax.set_xscale("log")
    ax.set_xlim(5, 1100)
    ax.set_yticks(y_s)
    ax.set_yticklabels(s_lbls, fontsize=7.8)
    ax.invert_yaxis()
    for i, v in enumerate(s_vals):
        ax.text(v * 1.12, i, f"{v:.1f}", va="center", fontsize=7.5, fontweight="bold", color="#1e293b")
    ax.set_xlabel("Nominal Arch 2b Required Payload M_crit for 10 μM (μg/μL)")
    ax.set_title("D  Structural Form Sensitivity: Biphasic PLGA (S1) & Multi-Pulse (S3)")
    ax.legend(loc="lower right", fontsize=6.9, frameon=True, framealpha=0.94)
    ax.text(0.98, 0.23, "All variants >2.1x above\n100 nm / 10 wt% HCP;\nS2 MM shift <0.02%; S4\npreserves Δt ≈ 0 (Table S4)",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6.8,
            bbox=dict(boxstyle="round,pad=0.25", fc="#f8fafc", ec="#cbd5e1", lw=0.7))
    ax.grid(axis="x", alpha=0.22, ls=":")

    save_fig(fig, "Fig3_v8_UQ_Shapley_Structural_Sensitivity")


# =============================================================================
# FIGURE 4: Quercetin Dimensionless Screening Map (Zero Overlap!)
#           & Clearance-Selectivity Conditional Trend
# =============================================================================
def plot_fig4():
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.8))
    plt.subplots_adjust(wspace=0.28, bottom=0.24)

    # --- (A) Quercetin Dimensionless Screening Phase Map ---
    ax = axes[0]
    sub_cl1 = DF_VIRT[DF_VIRT["CL_mult_vs_Que"] == 1.0].sort_values("t_rel_h")
    t_arr = sub_cl1["t_rel_h"].values
    pi_req_arr = sub_cl1["Pi_payload_req_Arch2b"].values
    c_mono_max = (0.185 * 4.0906) / (0.1806 * 302.24 * 1e-3 * pi_req_arr)
    c_rsa_max  = (8.12  * 4.0906) / (0.1806 * 302.24 * 1e-3 * pi_req_arr)
    c_hcp_max  = (13.38 * 4.0906) / (0.1806 * 302.24 * 1e-3 * pi_req_arr)
    c_hcp300   = (40.14 * 4.0906) / (0.1806 * 302.24 * 1e-3 * pi_req_arr)

    ax.fill_between(t_arr, 0.02, c_mono_max, color="#dbeafe", alpha=0.85, label="Zone I: Monolayer feasible (if albumin-stable)")
    ax.fill_between(t_arr, c_mono_max, c_rsa_max, color="#d1fae5", alpha=0.80, label="Zone II: Tethered NP-MB <= 55% RSA (100nm/10wt%)")
    ax.fill_between(t_arr, c_rsa_max, c_hcp_max, color="#fef3c7", alpha=0.88, label="Zone III: Borderline RSA–HCP (100nm/10wt%)")
    ax.fill_between(t_arr, c_hcp_max, 140, color="#fee2e2", alpha=0.72, label="Zone IV: Exceeds 100nm/10wt% HCP -> Larger NP / Arch 3b")
    ax.loglog(t_arr, c_mono_max, color="#1d4ed8", lw=1.7)
    ax.loglog(t_arr, c_rsa_max,  color="#047857", lw=1.8)
    ax.loglog(t_arr, c_hcp_max,  color="#b91c1c", lw=2.0)
    ax.loglog(t_arr, c_hcp300,   color="#475569", lw=1.4, ls="--", label="300 nm / 10 wt% HCP ceiling (40.1 μg/μL)")

    q_pts = [
        ("PBPK Oral Ref\n(0.45 μM, Π_mono=30.8)", 0.08, 0.45, "#166534", (16, 12)),
        ("HK-2 Nom. Benchmark\n(10 μM, Π_mono=1.39)", 1.0,  10.0, "#b91c1c", (12, 10)),
        ("Unb.-Matched Ref\n(46.7 μM, Π_mono=0.30*)", 6.0,  46.7, "#7f1d1d", (-118, 8)),
    ]
    for lbl, tx, cy, col, ofs in q_pts:
        ax.scatter([tx], [cy], s=78, color=col, edgecolor="white", lw=1.1, zorder=6)
        ax.annotate(lbl, xy=(tx, cy), xytext=ofs, textcoords="offset points", fontsize=7.2, fontweight="bold", color=col,
                    arrowprops=dict(arrowstyle="->", color=col, lw=0.9))

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.025, 24)
    ax.set_ylim(0.03, 140)
    ax.set_xlabel("Post-Burst Carrier Release Half-Life t_1/2,rel (h)")
    ax.set_ylabel("Whole-Kidney Reference Target C_ref (μM)")
    ax.set_title("A  Quercetin Illustrative Screening Phase Map (E_endo = 15%)")
    # Put legend cleanly BELOW Panel A so the entire phase map is 100% unobstructed!
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, -0.17), ncol=1, fontsize=6.9, frameon=True, framealpha=0.94)
    ax.text(0.98, 0.04, "*Π_mono < 1 excluded under whole-kidney\nvolume-averaged definition (interstitial = 74% ID)",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6.6,
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#94a3b8", alpha=0.94))
    ax.grid(True, which="major", alpha=0.22, ls=":")

    # --- (B) Conditional Clearance–Selectivity & Efficiency Trade-Off ---
    ax = axes[1]
    sub_t1 = DF_VIRT[DF_VIRT["t_rel_h"] == 1.0].sort_values("CL_mult_vs_Que")
    sub_t6 = DF_VIRT[DF_VIRT["t_rel_h"] == 6.0].sort_values("CL_mult_vs_Que")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)

    l1 = ax.semilogx(sub_t1["CL_mult_vs_Que"], sub_t1["RTI_24h"], color="#1d3557", marker="o", lw=2.1, ms=5.5, label="Free-aglycone RTI (t_1/2,rel = 1 h)")
    l2 = ax.semilogx(sub_t6["CL_mult_vs_Que"], sub_t6["RTI_24h"], color="#457b9d", marker="s", lw=1.7, ls="--", ms=4.8, label="Free-aglycone RTI (t_1/2,rel = 6 h)")
    l3 = ax2.semilogx(sub_t1["CL_mult_vs_Que"], sub_t1["eta_PBPK"] * 100.0, color="#e76f51", marker="^", lw=2.0, ms=5.5, label="Peak efficiency η_PBPK (1 h, %)")
    l4 = ax2.semilogx(sub_t6["CL_mult_vs_Que"], sub_t6["eta_PBPK"] * 100.0, color="#b91c1c", marker="v", lw=1.7, ls=":", ms=5.0, label="Peak efficiency η_PBPK (6 h, %)")

    ax.axvline(1.0, color="#0f766e", ls=":", lw=1.2)
    ax.text(1.07, 15.6, "Calibrated\nQuercetin CL\n(8.83 L/h/kg)", fontsize=7.2, color="#0f766e", fontweight="bold", va="top")
    ax.set_xlabel("Systemic + Hepatic Clearance Multiplier Relative to Quercetin (Fixed K_p)")
    ax.set_ylabel("24 h Free-Aglycone RTI (Kidney / Liver)", color="#1d3557")
    ax2.set_ylabel("Dynamic Peak Efficiency η_PBPK = Cmax / C_ideal (%)", color="#b91c1c")
    ax.set_ylim(0, 17.8)
    ax2.set_ylim(0, 1.55)
    ax.set_title("B  Conditional Clearance–Selectivity & Efficiency Trade-Off")
    lines = l1 + l2 + l3 + l4
    ax.legend(lines, [l.get_label() for l in lines], loc="upper left", fontsize=7.0, frameon=True, framealpha=0.94)
    # Cleanly placed in completely empty middle-left whitespace (between orange curve & top legend!)
    ax.text(0.03, 0.56, "Conditional trend holding K_p & f_u fixed;\nHepatic depot R_burden = 0.04–0.29 (1–6 h)\nvs 0.89–1.66 (15 min; Sym_Tot = 1.0–4.9)",
            transform=ax.transAxes, ha="left", va="center", fontsize=6.7,
            bbox=dict(boxstyle="round,pad=0.26", fc="#fffbeb", ec="#f59e0b", lw=0.7))
    ax.grid(True, which="major", alpha=0.22, ls=":")

    save_fig(fig, "Fig4_v8_Quercetin_Dimensionless_Screening_Map")


if __name__ == "__main__":
    print("Rendering Polished Paper 2 v8.0 Slimmed Publication Figures...")
    plot_fig1()
    plot_fig2()
    plot_fig3()
    plot_fig4()
    print("All 4 polished v8.0 figures rendered successfully ->", FIG_DIR)
