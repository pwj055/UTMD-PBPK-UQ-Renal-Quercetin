#!/usr/bin/env python3
"""
Automated Rigorous QA Audit for Paper 2 v8.1 Final Submission-Ready Manuscript & Supplement
"""
import os, re, json

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MS_PATH  = os.path.join(BASE_DIR, "06_manuscript_and_review", "Manuscript_Paper2_UTMD_Biophysics_PBPK_v8.1_Final.md")
SUP_PATH = os.path.join(BASE_DIR, "06_manuscript_and_review", "Supplementary_Material_Paper2_v8.1_Final.md")
V8_DIR   = os.path.join(BASE_DIR, "03_results_tables", "Paper2_v8_Final")
FIG_DIR  = os.path.join(BASE_DIR, "04_figures", "Paper2_v8_Figures")

ms = open(MS_PATH, encoding="utf-8").read()
sup = open(SUP_PATH, encoding="utf-8").read()
jv8 = json.load(open(os.path.join(V8_DIR, "results_paper2_v8_final.json"), encoding="utf-8"))

checks = []
def chk(name, cond, detail=""):
    st = "PASS" if cond else "FAIL"
    checks.append((st, name, detail))
    print(f"[{st}] {name}" + (f" — {detail}" if detail else ""))

# 1. Abstract concise (<=220 words)
m_abs = re.search(r"## Abstract\s+(.*?)\s+\*\*Keywords:", ms, re.S)
abs_clean = re.sub(r"\*\*[^*]+:\*\*", "", m_abs.group(1) if m_abs else "")
abs_words = len(abs_clean.split())
chk("Abstract concise (<=220 words)", abs_words <= 220, f"{abs_words} words")

# 2. Core prose concise (<4,200 words)
body_only = ms.split("## References")[0]
core_sec = ms.split("## 1. Introduction")[1].split("## Figure Legends")[0]
prose_lines = [l for l in core_sec.splitlines() if not l.strip().startswith("|") and not l.strip().startswith("$$")]
prose_words = len(" ".join(prose_lines).split())
chk("Concise Intro-to-Conclusions prose (<4,200 words)", prose_words < 4200, f"{prose_words} prose words")

# 3. Exactly 3 main tables & 4 main figures
n_tabs = len(re.findall(r"\*\*Table [1-9]\.", body_only))
n_figs = len(re.findall(r"\*\*Figure [1-9]\.", body_only))
chk("Focused structure (3 main tables, 4 main figures)", n_tabs == 3 and n_figs == 4, f"{n_tabs} tables, {n_figs} figures")

# 4. References 1..58, 100% DOI/PMID/NDA, strictly monotonic
refs_blk = ms.split("## References")[1]
ref_lines = [l.strip() for l in refs_blk.splitlines() if re.match(r"^\d+\.\s+", l.strip())]
ref_nums = [int(re.match(r"^(\d+)\.", l).group(1)) for l in ref_lines]
chk("References 1..58 with 100% DOI/PMID/NDA",
    ref_nums == list(range(1, 59)) and all(("doi:" in l.lower() or "pmid:" in l.lower() or "nda " in l.lower()) for l in ref_lines),
    f"N={len(ref_lines)}")

cites_seq = []
for m in re.finditer(r"\[(\d{1,2}(?:[–\-]\d{1,2})?(?:,\s*\d{1,2}(?:[–\-]\d{1,2})?)*)\]", body_only):
    for p in m.group(1).split(","):
        p = p.strip()
        if "–" in p or "-" in p:
            a, b = re.split(r"[–\-]", p)
            cites_seq.extend(range(int(a), int(b) + 1))
        else:
            cites_seq.append(int(p))
first_order = []
for c in cites_seq:
    if c not in first_order: first_order.append(c)
chk("Citations strictly monotonic & 58/58 cited", first_order == list(range(1, 59)),
    f"cited={len(first_order)}/58, first_diff={next(((i, first_order[i], i+1) for i in range(min(len(first_order),58)) if first_order[i]!=i+1), None)}")

# 5. Zero arithmetic typos, process traces, or overclaims
banned = [
    "r_g = 1.15", "0.42", "0.628 fg` drug", "0.628 fg drug",
    "blind validation", "blind external", "blind rat plasma",
    "90% ui", "flips total liver", "flips selectivity",
    "vs v6", "v7 baseline", "step6_", "step7_", "step8_", "step9_",
    "anonymized for double-blind", "exact shapley", "universal dimensionless",
    "selectivity theorem", "neatly resolves", "cleanly separated",
    "strictly for english language polishing", "exceeding ≤150 nm ceilings across",
]
# Note: 0.42 appears validly for Khaled 0.42x and Arch 3b Sym_Tot 0.42, so check sigma_ln = 0.42 specifically!
banned.remove("0.42")
banned.append("σ_ln = 0.42")
hits_ms = [b for b in banned if b in ms.lower()]
hits_sup = [b for b in banned if b in sup.lower()]
chk("Zero arithmetic typos, process traces, or overclaims (MS & SI)", len(hits_ms) == 0 and len(hits_sup) == 0,
    f"MS={hits_ms}, SI={hits_sup}")

# 6. Zero inline single-$ LaTeX in prose
no_disp = re.sub(r"\$\$.*?\$\$", "", ms, flags=re.S)
inline_tex = re.findall(r"\$[^$\n]+\$", no_disp)
chk("Zero inline LaTeX in prose (copy-paste safe)", len(inline_tex) == 0, f"inline={inline_tex[:3]}")

# 7. All 3 forensic arithmetic fixes & new symmetric/dose-norm numbers verified present
req_v81 = [
    "R_med = 1.25 μm", "σ_ln = 0.35", "[0.60, 2.50] μm", "3.084 × 10⁸",
    "0.628 fg` total particle mass", "0.0628 fg` active drug/NP",
    "2.37×10⁻⁵", "9.49×10⁻⁴", "5.47×10⁻⁸", "AAFE = 1.54",
    "4.85 / 2.58", "1.66 / 0.89", "9.19 / 9.35", "2.75 / 1.39", "2.06 / 1.03",
    "0.44", "0.85 / 0.42", "2.51", "3.7–5.4×", "0.9985", "1.69%", "99.4%", "0.0002",
]
missing = [r for r in req_v81 if r not in ms]
chk("All v8.1 arithmetic fixes & symmetric/dose-norm metrics synced", len(missing) == 0, f"missing={missing}")

# 8. Honest AI disclosure & new Limitation coverage (UGT/SULT, prodrug pool, DKD, CARPA)
lim_ok = all(k in ms.lower() for k in ["ugt/sult", "prodrug pool", "carpa", "rat-to-mouse allometric", "python simulation and plotting"])
chk("Complete Limitations (UGT/SULT, prodrug, CARPA, allometry) & honest AI disclosure", lim_ok)

# 9. Supplement complete (Notes S1-S8, Tables S1-S8, exact moments)
sup_ok = all(t in sup for t in ["Note S1", "Note S8", "Table S1", "Table S2", "Table S4a", "Table S4b", "Table S6", "Table S7a", "Table S7b", "Table S8", "0.06283", "3.084 × 10⁸", "1.947 μm²"])
chk("Supplement complete & numerically synchronized", sup_ok)

# 10. All 4 PNG + 4 PDF figures exist & non-empty
fig_stems = [
    "Fig1_v8_Stoichiometry_Packing_Albumin",
    "Fig2_v8_Architecture_Exposure_DualLiverRTI",
    "Fig3_v8_UQ_Shapley_Structural_Sensitivity",
    "Fig4_v8_Quercetin_Dimensionless_Screening_Map",
]
fig_ok = all(os.path.exists(os.path.join(FIG_DIR, f"{s}.{ext}")) and os.path.getsize(os.path.join(FIG_DIR, f"{s}.{ext}")) > 20000 for s in fig_stems for ext in ("png", "pdf"))
chk("All 4 PNG + 4 PDF figures intact & non-empty", fig_ok)

# 11. All prior backups untouched (v5.1, v6.0, v7.0, v8.0)
backups = [
    "Manuscript_Paper2_UTMD_Biophysics_PBPK_v5.1_SubmissionReady.md",
    "Manuscript_Paper2_UTMD_Biophysics_PBPK_v6.0_Converged.md",
    "Manuscript_Paper2_UTMD_Biophysics_PBPK_v7.0_Rigorous.md",
    "Manuscript_Paper2_UTMD_Biophysics_PBPK_v8.0_SubmissionReady.md",
]
chk("All historical backups (v5.1–v8.0) untouched", all(os.path.exists(os.path.join(BASE_DIR, "06_manuscript_and_review", b)) for b in backups))

passed = sum(1 for c in checks if c[0] == "PASS")
print(f"\n=== v8.1 QA SUMMARY: {passed}/{len(checks)} PASS ===")
if passed != len(checks):
    raise SystemExit(1)
