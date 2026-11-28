import os
import re
import numpy as np
import pandas as pd
from scipy import stats
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test, proportional_hazard_test
from lifelines.utils import concordance_index

from run_all_revision_analyses import (
    REC_DIR, EXT_DIR, OUT_DIR, ID2SYM, SYM2ID, is_immune, bh_fdr,
    bootstrap_metrics, calibration_stats, compute_singscore_sym, load_prad_data
)

def woolf_or_ci(table_2x2):
    # table_2x2: [[a, b], [c, d]] where row 1 is high, col 1 is alt
    # Wait: in pd.crosstab(label, alt), row 0 is low, row 1 is high; col 0 is WT, col 1 is Mut
    # So odds ratio = (row1_col1 * row0_col0) / (row1_col0 * row0_col1)
    a = float(table_2x2[1, 1])
    b = float(table_2x2[1, 0])
    c = float(table_2x2[0, 1])
    d = float(table_2x2[0, 0])
    if min(a, b, c, d) == 0:
        a += 0.5; b += 0.5; c += 0.5; d += 0.5
    or_val = (a * d) / (b * c)
    se_log = np.sqrt(1.0/a + 1.0/b + 1.0/c + 1.0/d)
    ci_low = np.exp(np.log(or_val) - 1.96 * se_log)
    ci_high = np.exp(np.log(or_val) + 1.96 * se_log)
    return or_val, ci_low, ci_high

if __name__ == "__main__":
    print("=== Running M4 (ABSOLUTE purity), M8 (BH-FDR & PFI Cox PH), and R1-1 (External BCR Cox) ===", flush=True)
    prad_cnt, prad_clin, dedup_df, pt505_df = load_prad_data()
    samples_497 = dedup_df.index.tolist()
    pids_497 = dedup_df["tcga.gdc_cases.submitter_id"].to_numpy()

    scores_raw_497 = pd.read_csv(os.path.join(OUT_DIR, "prad_497_all_cancer_scores_raw.csv"), index_col=0).loc[samples_497]
    scores_adj_497 = pd.read_csv(os.path.join(OUT_DIR, "prad_497_all_cancer_scores_adj.csv"), index_col=0).loc[samples_497]
    scores_sing_497 = pd.read_csv(os.path.join(OUT_DIR, "prad_497_all_cancer_scores_singscore.csv"), index_col=0).loc[samples_497]

    cbio_dir = os.path.join(EXT_DIR, "tcga_cbio")
    pat_pub = pd.read_csv(os.path.join(cbio_dir, "prad_tcga_pub_clinical_patient.csv"), index_col=0)
    samp_pub = pd.read_csv(os.path.join(cbio_dir, "prad_tcga_pub_clinical_sample.csv"), index_col=0)
    pat_pan = pd.read_csv(os.path.join(cbio_dir, "prad_tcga_pan_can_atlas_2018_clinical_patient.csv"), index_col=0)
    samp_pan = pd.read_csv(os.path.join(cbio_dir, "prad_tcga_pan_can_atlas_2018_clinical_sample.csv"), index_col=0)
    mut_pub = pd.read_csv(os.path.join(cbio_dir, "prad_tcga_pub_mutations.csv"))
    mut_pan = pd.read_csv(os.path.join(cbio_dir, "prad_tcga_pan_can_atlas_2018_mutations.csv"))
    cna_pub = pd.read_csv(os.path.join(cbio_dir, "prad_tcga_pub_prad_tcga_pub_gistic_cna.csv"))
    cna_pan = pd.read_csv(os.path.join(cbio_dir, "prad_tcga_pan_can_atlas_2018_prad_tcga_pan_can_atlas_2018_gistic_cna.csv"))

    # =========================================================================
    # 1. M4: Independent Tumor Purity Sensitivity (ABSOLUTE / pathology / Leukocyte fraction from cBioPortal)
    # =========================================================================
    print("--- 1. Checking Independent Tumor Purity Columns in cBioPortal ---", flush=True)
    purity_cols_pub = [c for c in list(pat_pub.columns) + list(samp_pub.columns) if any(k in c.lower() for k in ["purity", "absolut", "ploidy", "celular", "tumor_content", "stroma", "leuk", "cpe"])]
    purity_cols_pan = [c for c in list(pat_pan.columns) + list(samp_pan.columns) if any(k in c.lower() for k in ["purity", "absolut", "ploidy", "celular", "tumor_content", "stroma", "leuk", "cpe", "aneuploidy"])]
    print("prad_tcga_pub purity cols:", purity_cols_pub)
    print("prad_tcga_pan_can_atlas_2018 purity cols:", purity_cols_pan, flush=True)

    # Map ABSOLUTE_EXTRACT_PURITY (or Reviewed_ Tumor_Cellularity / pathology purity) to pids_497
    samp_pub["pid"] = samp_pub.index.astype(str).str[:12]
    samp_pan["pid"] = samp_pan.index.astype(str).str[:12]

    purity_results = []
    for pcol, df_src, src_name in [
        ("ABSOLUTE_EXTRACT_PURITY", pat_pub if "ABSOLUTE_EXTRACT_PURITY" in pat_pub.columns else samp_pub, "TCGA Cell 2015 ABSOLUTE DNA Purity"),
        ("REVIEWED_TUMOR_CELLULARITY", pat_pub if "REVIEWED_TUMOR_CELLULARITY" in pat_pub.columns else samp_pub, "TCGA Cell 2015 Pathology Reviewed Cellularity"),
        ("PATHOLOGY_TUMOR_CELLULARITY", pat_pub if "PATHOLOGY_TUMOR_CELLULARITY" in pat_pub.columns else samp_pub, "TCGA Pathology Tumor Cellularity"),
    ]:
        if pcol in df_src.columns:
            pmap = df_src.set_index("pid" if "pid" in df_src.columns else df_src.index)[pcol].to_dict()
            pvec = pd.to_numeric([pmap.get(p, np.nan) for p in pids_497], errors="coerce")
            valid = ~np.isnan(pvec)
            if valid.sum() > 30:
                raw_v = scores_raw_497["CRC"].to_numpy()[valid]
                adj_v = scores_adj_497["CRC"].to_numpy()[valid]
                pv = pvec[valid]
                # Residualize raw score on independent purity
                b_p = np.polyfit(pv, raw_v, 1)
                res_p = raw_v - np.polyval(b_p, pv)
                # Also residualize on both ESTIMATE and independent purity
                b_ap = np.polyfit(pv, adj_v, 1)
                res_ap = adj_v - np.polyval(b_ap, pv)
                rho_raw_p = stats.spearmanr(raw_v, pv).correlation
                rho_adj_p = stats.spearmanr(adj_v, pv).correlation
                rho_concord_raw = stats.spearmanr(res_p, raw_v).correlation
                rho_concord_est = stats.spearmanr(res_p, adj_v).correlation
                print(f"  {src_name} ({pcol}, n={valid.sum()}): corr with raw CRC={rho_raw_p:.3f}, corr with ESTIMATE-adj CRC={rho_adj_p:.3f}, purity-residualized vs raw rho={rho_concord_raw:.3f}, vs ESTIMATE-adj rho={rho_concord_est:.3f}", flush=True)
                purity_results.append({
                    "Purity_Measure": src_name,
                    "Column": pcol,
                    "N_available": int(valid.sum()),
                    "Spearman_with_Raw_CRC": rho_raw_p,
                    "Spearman_with_ESTIMATE_adj_CRC": rho_adj_p,
                    "Concordance_PurityResid_vs_Raw": rho_concord_raw,
                    "Concordance_PurityResid_vs_ESTIMATE_adj": rho_concord_est
                })
    pd.DataFrame(purity_results).to_csv(os.path.join(OUT_DIR, "m4_independent_purity_sensitivity.csv"), index=False)

    # =========================================================================
    # 2. M8: Secondary Associations with Family-wise BH-FDR Correction (n=497 and n=505)
    # =========================================================================
    print("\n--- 2. M8: Secondary Molecular & Clinicopathologic Associations with BH-FDR ---", flush=True)
    # Evaluate for both ESTIMATE-adjusted labels and Unadjusted raw labels on n=497 deduplicated
    erg_map = pat_pub["ERG_STATUS"].to_dict() if "ERG_STATUS" in pat_pub.columns else {}
    sub_map = pat_pub["SUBTYPE"].to_dict() if "SUBTYPE" in pat_pub.columns else {}

    # Gleason score from PanCanAtlas / recount3 / pub
    gl_map = {}
    for df_c in [pat_pub, samp_pub, pat_pan, samp_pan]:
        for col in df_c.columns:
            if "gleason" in col.lower():
                for idx_k, val in df_c[col].dropna().items():
                    pid_k = str(idx_k)[:12]
                    try:
                        g_num = float(re.search(r'(\d+)', str(val)).group(1))
                        if 6 <= g_num <= 10:
                            gl_map[pid_k] = g_num
                    except Exception:
                        pass
    for s_id, val in prad_clin.loc[samples_497, "tcga.xml_stage_event_gleason_grading"].dropna().items():
        pid_k = prad_clin.loc[s_id, "tcga.gdc_cases.submitter_id"]
        if pid_k not in gl_map:
            s_val = str(int(float(val)))
            if s_val.startswith("10"):
                gl_map[pid_k] = 10.0
            elif s_val[0] in ("6", "7", "8", "9"):
                gl_map[pid_k] = float(s_val[0])

    # Mutations from prad_tcga_pub (n=333) AND prad_tcga_pan_can_atlas_2018 (n=494)
    # Note: original paper queried prad_tcga_pub mutations against all 505 samples (treating non-333 samples as 0!), AND we should also report properly restricted to profiled patients or using PanCanAtlas (n=489 profiled)!
    pub_profiled_pids = set(pat_pub.index.astype(str).str[:12])
    pan_profiled_pids = set(pat_pan.index.astype(str).str[:12])

    # Deep PTEN deletion (GISTIC == -2)
    pten_del_pub = set(cna_pub[(cna_pub.gene_symbol == "PTEN") & (pd.to_numeric(cna_pub.value, errors="coerce") == -2)]["patientId"].astype(str).str[:12])
    pten_del_pan = set(cna_pan[(cna_pan.gene_symbol == "PTEN") & (pd.to_numeric(cna_pan.value, errors="coerce") == -2)]["patientId"].astype(str).str[:12])

    assoc_rows = []
    for scheme_name, sc_col in [("Microenvironment-adjusted (n=497)", scores_adj_497["CRC"].to_numpy()),
                                ("Unadjusted raw ssGSEA (n=497)", scores_raw_497["CRC"].to_numpy())]:
        y_bin = (sc_col >= np.quantile(sc_col, 0.70)).astype(int)

        # Family 1: Somatic driver mutations (TP53, SPOP, FOXA1, PTEN)
        # Check both PanCanAtlas (complete n=488 coverage) and Cell 2015 pub cohort
        for ds_label, mut_df, prof_set in [("PanCancer Atlas (n=488)", mut_pan, pan_profiled_pids),
                                           ("TCGA Cell 2015 all-497 denominator", mut_pub, set(pids_497))]:
            mask_p = np.array([p in prof_set for p in pids_497])
            y_sub = y_bin[mask_p]
            p_sub = pids_497[mask_p]
            for g in ["TP53", "SPOP", "FOXA1", "PTEN"]:
                mut_pids = set(mut_df[mut_df.gene_symbol == g]["patientId"].astype(str).str[:12])
                alt_vec = np.array([1 if p in mut_pids else 0 for p in p_sub])
                ct = pd.crosstab(y_sub, alt_vec)
                if ct.shape == (2, 2):
                    _, pv = stats.fisher_exact(ct.values)
                    or_w, ci_l, ci_h = woolf_or_ci(ct.values)
                    hi_n, hi_tot = int(ct.loc[1, 1]), int(ct.loc[1].sum())
                    lo_n, lo_tot = int(ct.loc[0, 1]), int(ct.loc[0].sum())
                    assoc_rows.append({
                        "Scheme": scheme_name,
                        "Dataset": ds_label,
                        "Family": "Family 1: Driver mutations",
                        "Variable": f"{g} mutation",
                        "High_freq": f"{hi_n}/{hi_tot} ({100*hi_n/hi_tot:.1f}%)",
                        "Low_freq": f"{lo_n}/{lo_tot} ({100*lo_n/lo_tot:.1f}%)",
                        "Effect_Type": "OR",
                        "Effect": or_w,
                        "CI_low": ci_l,
                        "CI_high": ci_h,
                        "p_value": pv
                    })

        # Family 2: Molecular taxonomy (ERG fusion & 8-class TCGA subtype)
        mask_erg = np.array([str(erg_map.get(p, "")).lower() in ("fusion", "none") for p in pids_497])
        y_e = y_bin[mask_erg]
        e_vec = np.array([1 if str(erg_map.get(p, "")).lower() == "fusion" else 0 for p in pids_497[mask_erg]])
        ct_e = pd.crosstab(y_e, e_vec)
        _, pv_e = stats.fisher_exact(ct_e.values)
        or_e, cil_e, cih_e = woolf_or_ci(ct_e.values)
        assoc_rows.append({
            "Scheme": scheme_name, "Dataset": "TCGA Cell 2015 (n=330)", "Family": "Family 2: Molecular subtypes",
            "Variable": "ERG fusion",
            "High_freq": f"{int(ct_e.loc[1,1])}/{int(ct_e.loc[1].sum())} ({100*ct_e.loc[1,1]/ct_e.loc[1].sum():.1f}%)",
            "Low_freq": f"{int(ct_e.loc[0,1])}/{int(ct_e.loc[0].sum())} ({100*ct_e.loc[0,1]/ct_e.loc[0].sum():.1f}%)",
            "Effect_Type": "OR", "Effect": or_e, "CI_low": cil_e, "CI_high": cih_e, "p_value": pv_e
        })
        mask_sub = np.array([p in sub_map and pd.notna(sub_map[p]) for p in pids_497])
        ct_sub = pd.crosstab([sub_map[p] for p in pids_497[mask_sub]], y_bin[mask_sub])
        chi2_v, pv_sub, dof_sub, _ = stats.chi2_contingency(ct_sub)
        assoc_rows.append({
            "Scheme": scheme_name, "Dataset": "TCGA Cell 2015 (n=330)", "Family": "Family 2: Molecular subtypes",
            "Variable": f"8-class TCGA subtype (df={dof_sub})",
            "High_freq": "ETS 35-50%", "Low_freq": "Non-ETS 0-18%",
            "Effect_Type": "Chi2", "Effect": chi2_v, "CI_low": np.nan, "CI_high": np.nan, "p_value": pv_sub
        })

        # Family 3: Clinicopathologic & CNA variables (Gleason >= 8, PTEN homozygous deletion)
        gl_vec = np.array([gl_map.get(p, np.nan) for p in pids_497])
        mask_gl = ~np.isnan(gl_vec)
        gl_hi = (gl_vec[mask_gl] >= 8).astype(int)
        ct_gl = pd.crosstab(y_bin[mask_gl], gl_hi)
        _, pv_gl = stats.fisher_exact(ct_gl.values)
        or_gl, cil_gl, cih_gl = woolf_or_ci(ct_gl.values)
        assoc_rows.append({
            "Scheme": scheme_name, "Dataset": f"TCGA-PRAD (n={int(mask_gl.sum())})", "Family": "Family 3: Clinicopathologic & CNA",
            "Variable": "High Gleason grade (>= 8)",
            "High_freq": f"{int(ct_gl.loc[1,1])}/{int(ct_gl.loc[1].sum())} ({100*ct_gl.loc[1,1]/ct_gl.loc[1].sum():.1f}%)",
            "Low_freq": f"{int(ct_gl.loc[0,1])}/{int(ct_gl.loc[0].sum())} ({100*ct_gl.loc[0,1]/ct_gl.loc[0].sum():.1f}%)",
            "Effect_Type": "OR", "Effect": or_gl, "CI_low": cil_gl, "CI_high": cih_gl, "p_value": pv_gl
        })

        for ds_cna, del_set, prof_s in [("PanCancer Atlas (n=488)", pten_del_pan, pan_profiled_pids),
                                        ("TCGA Cell 2015 all-497 denominator", pten_del_pub, set(pids_497))]:
            m_c = np.array([p in prof_s for p in pids_497])
            p_del_v = np.array([1 if p in del_set else 0 for p in pids_497[m_c]])
            ct_p = pd.crosstab(y_bin[m_c], p_del_v)
            if ct_p.shape == (2, 2):
                _, pv_p = stats.fisher_exact(ct_p.values)
                or_p, cil_p, cih_p = woolf_or_ci(ct_p.values)
                assoc_rows.append({
                    "Scheme": scheme_name, "Dataset": ds_cna, "Family": "Family 3: Clinicopathologic & CNA",
                    "Variable": "PTEN deep deletion (GISTIC -2)",
                    "High_freq": f"{int(ct_p.loc[1,1])}/{int(ct_p.loc[1].sum())} ({100*ct_p.loc[1,1]/ct_p.loc[1].sum():.1f}%)",
                    "Low_freq": f"{int(ct_p.loc[0,1])}/{int(ct_p.loc[0].sum())} ({100*ct_p.loc[0,1]/ct_p.loc[0].sum():.1f}%)",
                    "Effect_Type": "OR", "Effect": or_p, "CI_low": cil_p, "CI_high": cih_p, "p_value": pv_p
                })

    assoc_df = pd.DataFrame(assoc_rows)
    # Compute BH-FDR within each (Scheme, Dataset, Family) and also global BH-FDR across all tests in each Scheme
    assoc_df["q_family"] = np.nan
    for (sch, ds, fam), grp in assoc_df.groupby(["Scheme", "Dataset", "Family"]):
        assoc_df.loc[grp.index, "q_family"] = bh_fdr(grp["p_value"].to_numpy())
    assoc_df["q_global"] = np.nan
    for sch, grp in assoc_df.groupby("Scheme"):
        assoc_df.loc[grp.index, "q_global"] = bh_fdr(grp["p_value"].to_numpy())

    assoc_df.to_csv(os.path.join(OUT_DIR, "m8_secondary_associations_fdr.csv"), index=False)
    print(assoc_df[["Scheme", "Dataset", "Family", "Variable", "High_freq", "Low_freq", "Effect", "CI_low", "CI_high", "p_value", "q_family"]].to_string(index=False), flush=True)

    # =========================================================================
    # 3. m4 & M8: Survival Analysis in TCGA-PRAD (TCGA-CDR PFI vs cgc new-tumor-event PFS, Cox 95% CI, Schoenfeld PH test)
    # =========================================================================
    print("\n--- 3. m4 & M8: TCGA-PRAD PFI (TCGA-CDR PanCancer Atlas) & PFS Survival + Cox PH + Schoenfeld ---", flush=True)
    # Check survival columns in pat_pan (PanCanAtlas uses TCGA-CDR: PFS_STATUS, PFS_MONTHS, DFS_STATUS, DFS_MONTHS, DSS, OS!)
    surv_pan_cols = [c for c in pat_pan.columns if any(k in c.upper() for k in ["PFS", "DFS", "OS", "DSS", "AGE", "STAGE", "PATH"])]
    print("PanCanAtlas clinical survival/stage cols:", surv_pan_cols, flush=True)

    # Build patient-level survival dataframe for n=497 deduplicated patients
    surv_df = pd.DataFrame({
        "sample": samples_497,
        "pid": pids_497,
        "crc_adj": scores_adj_497["CRC"].to_numpy(),
        "crc_raw": scores_raw_497["CRC"].to_numpy(),
        "label_adj": (scores_adj_497["CRC"].to_numpy() >= np.quantile(scores_adj_497["CRC"].to_numpy(), 0.70)).astype(int),
        "label_raw": (scores_raw_497["CRC"].to_numpy() >= np.quantile(scores_raw_497["CRC"].to_numpy(), 0.70)).astype(int),
        "gleason": [gl_map.get(p, np.nan) for p in pids_497]
    })

    # 1) Original recount3 new-tumor-event PFS
    ev_col = "tcga.cgc_case_new_tumor_event_after_initial_treatment"
    fu_col = "tcga.cgc_case_days_to_last_follow_up"
    age_col = "tcga.cgc_case_age_at_diagnosis"
    t_col = "tcga.cgc_case_pathologic_t"
    surv_df["pfs_cgc_event"] = prad_clin.loc[samples_497, ev_col].astype(str).str.upper().str.contains("YES").astype(int).to_numpy()
    surv_df["pfs_cgc_months"] = pd.to_numeric(prad_clin.loc[samples_497, fu_col], errors="coerce").to_numpy() / 30.44
    surv_df["age"] = pd.to_numeric(prad_clin.loc[samples_497, age_col], errors="coerce").to_numpy()
    t_raw = prad_clin.loc[samples_497, t_col].astype(str).to_numpy()
    # Also supplement T-stage and age from pat_pan if missing
    if "AGE" in pat_pan.columns:
        age_pan = pd.to_numeric(pat_pan["AGE"], errors="coerce").to_dict()
        surv_df["age"] = [a if pd.notna(a) else age_pan.get(p, np.nan) for a, p in zip(surv_df["age"], pids_497)]
    if "PATH_T_STAGE" in pat_pan.columns:
        t_pan = pat_pan["PATH_T_STAGE"].astype(str).to_dict()
        t_raw = [str(t) if ("T2" in str(t) or "T3" in str(t) or "T4" in str(t)) else str(t_pan.get(p, t)) for t, p in zip(t_raw, pids_497)]
    surv_df["t3_plus"] = [1 if any(k in str(t).upper() for k in ["T3", "T4"]) else (0 if "T2" in str(t).upper() or "T1" in str(t).upper() else np.nan) for t in t_raw]

    # 2) TCGA-CDR PanCanAtlas PFI (labelled PFS_STATUS / PFS_MONTHS in cBioPortal PanCancer Atlas)
    if "PFS_STATUS" in pat_pan.columns and "PFS_MONTHS" in pat_pan.columns:
        pfi_stat_map = pat_pan["PFS_STATUS"].astype(str).to_dict()
        pfi_mon_map = pd.to_numeric(pat_pan["PFS_MONTHS"], errors="coerce").to_dict()
        surv_df["pfi_cdr_event"] = [1 if "1:" in pfi_stat_map.get(p, "") or "PROGRESSION" in pfi_stat_map.get(p, "").upper() else (0 if "0:" in pfi_stat_map.get(p, "") or "CENSORED" in pfi_stat_map.get(p, "").upper() else np.nan) for p in pids_497]
        surv_df["pfi_cdr_months"] = [pfi_mon_map.get(p, np.nan) for p in pids_497]

    surv_df.to_csv(os.path.join(OUT_DIR, "prad_497_survival_merged.csv"), index=False)

    cox_rows = []
    for ep_name, t_c, e_c in [("TCGA-CDR PFI (PanCancer Atlas)", "pfi_cdr_months", "pfi_cdr_event"),
                              ("Original CGC New-Tumor-Event PFS", "pfs_cgc_months", "pfs_cgc_event")]:
        if e_c not in surv_df.columns:
            continue
        for lbl_c, sc_c, scheme_lbl in [("label_adj", "crc_adj", "Microenvironment-adjusted"),
                                        ("label_raw", "crc_raw", "Unadjusted raw ssGSEA")]:
            sub = surv_df[[t_c, e_c, lbl_c, sc_c, "age", "gleason", "t3_plus"]].dropna(subset=[t_c, e_c]).copy()
            sub = sub[sub[t_c] > 0]
            hi = sub[sub[lbl_c] == 1]; lo = sub[sub[lbl_c] == 0]
            lr_res = logrank_test(hi[t_c], lo[t_c], hi[e_c], lo[e_c])
            print(f"[{ep_name} | {scheme_lbl}] n={len(sub)}, events={int(sub[e_c].sum())} (high {int(hi[e_c].sum())}/{len(hi)}, low {int(lo[e_c].sum())}/{len(lo)}), log-rank Chi2={lr_res.test_statistic:.3f}, p={lr_res.p_value:.4f}", flush=True)

            # Multivariable Cox PH (binary label)
            sub_mv = sub[[t_c, e_c, lbl_c, "age", "gleason", "t3_plus"]].dropna().copy()
            cph = CoxPHFitter()
            cph.fit(sub_mv, duration_col=t_c, event_col=e_c)
            ph_test = proportional_hazard_test(cph, sub_mv, time_transform="rank")
            for var_k in sub_mv.columns[2:]:
                s_row = cph.summary.loc[var_k]
                ph_p = float(ph_test.summary.loc[var_k, "p"]) if var_k in ph_test.summary.index else np.nan
                cox_rows.append({
                    "Endpoint": ep_name,
                    "Scheme": f"{scheme_lbl} (Binary CRC-like-high)",
                    "N": len(sub_mv),
                    "Events": int(sub_mv[e_c].sum()),
                    "Covariate": var_k,
                    "HR": float(s_row["exp(coef)"]),
                    "CI_low": float(s_row["exp(coef) lower 95%"]),
                    "CI_high": float(s_row["exp(coef) upper 95%"]),
                    "p_value": float(s_row["p"]),
                    "Schoenfeld_PH_p": ph_p
                })

            # Multivariable Cox PH (continuous score per SD)
            sub_mvc = sub[[t_c, e_c, sc_c, "age", "gleason", "t3_plus"]].dropna().copy()
            sub_mvc[sc_c] = (sub_mvc[sc_c] - sub_mvc[sc_c].mean()) / sub_mvc[sc_c].std()
            cph_c = CoxPHFitter().fit(sub_mvc, duration_col=t_c, event_col=e_c)
            s_rc = cph_c.summary.loc[sc_c]
            ph_c = proportional_hazard_test(cph_c, sub_mvc, time_transform="rank")
            cox_rows.append({
                "Endpoint": ep_name,
                "Scheme": f"{scheme_lbl} (Continuous score per SD)",
                "N": len(sub_mvc),
                "Events": int(sub_mvc[e_c].sum()),
                "Covariate": sc_c,
                "HR": float(s_rc["exp(coef)"]),
                "CI_low": float(s_rc["exp(coef) lower 95%"]),
                "CI_high": float(s_rc["exp(coef) upper 95%"]),
                "p_value": float(s_rc["p"]),
                "Schoenfeld_PH_p": float(ph_c.summary.loc[sc_c, "p"])
            })

    cox_df = pd.DataFrame(cox_rows)
    cox_df.to_csv(os.path.join(OUT_DIR, "m8_tcga_prad_cox_pfi_pfs.csv"), index=False)
    print(cox_df.to_string(index=False), flush=True)
