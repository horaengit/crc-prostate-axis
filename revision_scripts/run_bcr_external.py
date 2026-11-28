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
    compute_singscore_sym
)

if __name__ == "__main__":
    print("=== R1-1 & R1-3: External Biochemical Recurrence (BCR) Prognostic Analysis Across 4 Cohorts ===", flush=True)
    crc_sig = pd.read_csv(os.path.join(OUT_DIR, "crc_meta_signature_400_with_I2.csv"))
    crc_up_syms = crc_sig[crc_sig.direction == "up"]["gene_symbol"].dropna().unique().tolist()
    crc_dn_syms = crc_sig[crc_sig.direction == "down"]["gene_symbol"].dropna().unique().tolist()
    from run_m1_negative_controls import load_estimate_genesets
    est_gmt = load_estimate_genesets()
    est_stromal = est_gmt["StromalSignature"]
    est_immune = est_gmt["ImmuneSignature"]

    # Load frozen beta from PRAD
    prad_cnt, prad_clin, dedup_df, _ = __import__("run_all_revision_analyses").load_prad_data()
    samples_497 = dedup_df.index.tolist()
    expr_497 = prad_cnt[samples_497].astype(float)
    expr_sym_497 = expr_497.copy()
    expr_sym_497["gene_symbol"] = [ID2SYM.get(g, g) for g in expr_sym_497.index]
    expr_sym_497 = expr_sym_497.dropna(subset=["gene_symbol"]).groupby("gene_symbol").sum()
    logcpm_sym_497 = np.log2(expr_sym_497 / expr_sym_497.sum(axis=0) * 1e6 + 1.0)
    prad_sing_raw = compute_singscore_sym(logcpm_sym_497, crc_up_syms, crc_dn_syms)
    prad_est_str = compute_singscore_sym(logcpm_sym_497, est_stromal, [])
    prad_est_imm = compute_singscore_sym(logcpm_sym_497, est_immune, [])
    X_est_sing = np.column_stack([np.ones(len(samples_497)), prad_est_str, prad_est_imm])
    beta_sing_frozen, *_ = np.linalg.lstsq(X_est_sing, prad_sing_raw, rcond=None)

    def get_scores(expr_df):
        sc_raw = compute_singscore_sym(expr_df, crc_up_syms, crc_dn_syms)
        s_str = compute_singscore_sym(expr_df, est_stromal, [])
        s_imm = compute_singscore_sym(expr_df, est_immune, [])
        Xe = np.column_stack([np.ones(expr_df.shape[1]), s_str, s_imm])
        sc_adj = sc_raw - Xe[:, 1:] @ beta_sing_frozen[1:]
        return sc_raw, sc_adj

    bcr_rows = []

    # 1. Cambridge GSE70768 & 2. Stockholm GSE70769
    from run_external_and_clinical import parse_geo_series_matrix_with_gpl
    gpl10558 = os.path.join(EXT_DIR, "gse70768_70769", "GPL10558.annot.gz")
    for gse_id, cname in [("GSE70768", "Cambridge GSE70768 (Localized Microarray)"),
                          ("GSE70769", "Stockholm GSE70769 (Localized Microarray)")]:
        mat_f = os.path.join(EXT_DIR, "gse70768_70769", f"{gse_id}_series_matrix.txt.gz")
        expr_gse, meta_gse = parse_geo_series_matrix_with_gpl(mat_f, gpl10558)
        if "sample type" in meta_gse.columns:
            is_tum = meta_gse["sample type"].astype(str).str.lower().str.contains("tumour|tumor|cancer")
        else:
            is_tum = pd.Series(True, index=meta_gse.index)
        tum_gsms = meta_gse.index[is_tum].tolist()
        expr_t = expr_gse[tum_gsms]
        meta_t = meta_gse.loc[tum_gsms].copy()
        sc_raw, sc_adj = get_scores(expr_t)
        meta_t["crc_raw"] = sc_raw
        meta_t["crc_adj"] = sc_adj
        meta_t["label_adj"] = (sc_adj >= np.quantile(sc_adj, 0.70)).astype(int)

        # Parse BCR event, time, gleason, stage
        bcr_col = [c for c in meta_t.columns if "bcr" in c and "time" not in c][0]
        time_col = [c for c in meta_t.columns if "time to bcr" in c][0]
        fu_col = [c for c in meta_t.columns if "follow up" in c][0] if any("follow up" in c for c in meta_t.columns) else None
        gl_col = [c for c in meta_t.columns if "gleason" in c][0]
        st_col = [c for c in meta_t.columns if "pathology stage" in c or "path_stage" in c][0] if any("stage" in c for c in meta_t.columns) else None

        meta_t["event"] = meta_t[bcr_col].astype(str).str.upper().str.startswith("Y").astype(int)
        t_bcr = pd.to_numeric(meta_t[time_col], errors="coerce")
        if fu_col:
            t_fu = pd.to_numeric(meta_t[fu_col], errors="coerce")
            meta_t["time"] = np.where(t_bcr.notna(), t_bcr, t_fu)
        else:
            meta_t["time"] = t_bcr
        meta_t["gleason"] = [float(re.search(r'(\d+)', str(x)).group(1)) if re.search(r'(\d+)', str(x)) else np.nan for x in meta_t[gl_col]]
        if st_col:
            meta_t["t3_plus"] = [1 if any(k in str(x).upper() for k in ["T3", "T4"]) else (0 if any(k in str(x).upper() for k in ["T1", "T2"]) else np.nan) for x in meta_t[st_col]]
        else:
            meta_t["t3_plus"] = 0

        sub = meta_t[["time", "event", "crc_adj", "crc_raw", "label_adj", "gleason", "t3_plus"]].dropna(subset=["time", "event"]).copy()
        sub = sub[sub["time"] > 0]
        hi = sub[sub.label_adj == 1]; lo = sub[sub.label_adj == 0]
        lr_p = logrank_test(hi["time"], lo["time"], hi["event"], lo["event"]).p_value

        # Univariable Cox (continuous per SD)
        sub_u = sub[["time", "event", "crc_adj"]].copy()
        sub_u["crc_adj"] = (sub_u["crc_adj"] - sub_u["crc_adj"].mean()) / sub_u["crc_adj"].std()
        cph_u = CoxPHFitter().fit(sub_u, duration_col="time", event_col="event")
        su_row = cph_u.summary.loc["crc_adj"]

        # Multivariable Cox (adjusting for Gleason + T3+)
        sub_m = sub[["time", "event", "crc_adj", "gleason", "t3_plus"]].dropna().copy()
        sub_m["crc_adj"] = (sub_m["crc_adj"] - sub_m["crc_adj"].mean()) / sub_m["crc_adj"].std()
        cph_base = CoxPHFitter().fit(sub_m[["time", "event", "gleason", "t3_plus"]], duration_col="time", event_col="event")
        c_base = float(cph_base.concordance_index_)
        cph_m = CoxPHFitter().fit(sub_m, duration_col="time", event_col="event")
        c_full = float(cph_m.concordance_index_)
        sm_row = cph_m.summary.loc["crc_adj"]

        bcr_rows.append({
            "Cohort": cname,
            "Endpoint": "Biochemical Recurrence (BCR)",
            "N": len(sub_m),
            "Events": int(sub_m["event"].sum()),
            "Logrank_p_Binary70": lr_p,
            "Univar_HR_per_SD": float(su_row["exp(coef)"]),
            "Univar_CI_low": float(su_row["exp(coef) lower 95%"]),
            "Univar_CI_high": float(su_row["exp(coef) upper 95%"]),
            "Univar_p": float(su_row["p"]),
            "Multivar_HR_per_SD": float(sm_row["exp(coef)"]),
            "Multivar_CI_low": float(sm_row["exp(coef) lower 95%"]),
            "Multivar_CI_high": float(sm_row["exp(coef) upper 95%"]),
            "Multivar_p": float(sm_row["p"]),
            "C_index_Base_Gleason_Stage": c_base,
            "C_index_Full_with_CRC": c_full,
            "Delta_C_index": c_full - c_base
        })

    # 3. DKFZ 2018 RNA-seq (prostate_dkfz_2018)
    dkfz_mat = pd.read_csv(os.path.join(EXT_DIR, "cbio_extra", "prostate_dkfz_2018_rna_seq_mrna.csv"), index_col=0)
    gmap = pd.read_csv(os.path.join(EXT_DIR, "su2c", "all_hugo_to_entrez.csv")).dropna(subset=["entrezGeneId", "hugoGeneSymbol"])
    ent2sym = dict(zip(gmap["entrezGeneId"].astype(int), gmap["hugoGeneSymbol"]))
    dkfz_mat.index = [ent2sym.get(int(e), str(e)) for e in dkfz_mat.index]
    dkfz_mat = dkfz_mat[~dkfz_mat.index.duplicated(keep="first")]
    dkfz_log = np.log2(np.maximum(dkfz_mat.astype(float), 0.0) + 1.0)
    dkfz_clin_s = pd.read_csv(os.path.join(EXT_DIR, "cbio_extra", "prostate_dkfz_2018_clinical_sample.csv"), index_col=0)
    dkfz_clin_p = pd.read_csv(os.path.join(EXT_DIR, "cbio_extra", "prostate_dkfz_2018_clinical_patient.csv"), index_col=0)

    dkfz_samples_df = pd.DataFrame({"sample": dkfz_log.columns, "pid": [s.rsplit("_", 1)[0] for s in dkfz_log.columns]})
    dkfz_dedup = dkfz_samples_df.drop_duplicates(subset=["pid"]).copy()
    dkfz_expr = dkfz_log[dkfz_dedup["sample"].tolist()]
    sc_raw, sc_adj = get_scores(dkfz_expr)
    dkfz_dedup["crc_adj"] = sc_adj
    dkfz_dedup["label_adj"] = (sc_adj >= np.quantile(sc_adj, 0.70)).astype(int)

    # Merge with dkfz_clin_p & dkfz_clin_s
    print("DKFZ patient cols:", dkfz_clin_p.columns.tolist(), flush=True)
    dkfz_m = dkfz_dedup.merge(dkfz_clin_p, left_on="pid", right_index=True, how="left").merge(dkfz_clin_s, left_on="sample", right_index=True, how="left")
    bcr_s_col = [c for c in dkfz_m.columns if "BCR_STATUS" in c.upper() or "DFS_STATUS" in c.upper()][0]
    bcr_t_col = [c for c in dkfz_m.columns if "TIME_FROM_SURGERY_TO_BCR" in c.upper() or "DFS_MONTHS" in c.upper() or "BCR" in c.upper() and "TIME" in c.upper()][0]
    gl_d_col = [c for c in dkfz_m.columns if "GLEASON" in c.upper()][0]
    st_d_col = [c for c in dkfz_m.columns if "STAGE" in c.upper()][0]

    dkfz_m["event"] = dkfz_m[bcr_s_col].astype(str).str.upper().str.contains("1|YES|RECUR|BCR").astype(int)
    dkfz_m["time"] = pd.to_numeric(dkfz_m[bcr_t_col], errors="coerce")
    dkfz_m["gleason"] = [float(re.search(r'(\d+)', str(x)).group(1)) if re.search(r'(\d+)', str(x)) else np.nan for x in dkfz_m[gl_d_col]]
    dkfz_m["t3_plus"] = [1 if any(k in str(x).upper() for k in ["T3", "T4"]) else (0 if any(k in str(x).upper() for k in ["T1", "T2"]) else np.nan) for x in dkfz_m[st_d_col]]

    sub_d = dkfz_m[["time", "event", "crc_adj", "label_adj", "gleason", "t3_plus"]].dropna(subset=["time", "event"]).copy()
    sub_d = sub_d[sub_d["time"] > 0]
    hi_d = sub_d[sub_d.label_adj == 1]; lo_d = sub_d[sub_d.label_adj == 0]
    lr_p_d = logrank_test(hi_d["time"], lo_d["time"], hi_d["event"], lo_d["event"]).p_value

    sub_du = sub_d[["time", "event", "crc_adj"]].copy()
    sub_du["crc_adj"] = (sub_du["crc_adj"] - sub_du["crc_adj"].mean()) / sub_du["crc_adj"].std()
    cph_du = CoxPHFitter().fit(sub_du, duration_col="time", event_col="event")
    sdu_row = cph_du.summary.loc["crc_adj"]

    sub_dm = sub_d[["time", "event", "crc_adj", "gleason", "t3_plus"]].dropna().copy()
    sub_dm["crc_adj"] = (sub_dm["crc_adj"] - sub_dm["crc_adj"].mean()) / sub_dm["crc_adj"].std()
    cph_db = CoxPHFitter().fit(sub_dm[["time", "event", "gleason", "t3_plus"]], duration_col="time", event_col="event")
    c_db = float(cph_db.concordance_index_)
    cph_dm = CoxPHFitter().fit(sub_dm, duration_col="time", event_col="event")
    c_df = float(cph_dm.concordance_index_)
    sdm_row = cph_dm.summary.loc["crc_adj"]

    bcr_rows.append({
        "Cohort": "DKFZ 2018 (Early-Onset RNA-seq)",
        "Endpoint": "Biochemical Recurrence (BCR)",
        "N": len(sub_dm),
        "Events": int(sub_dm["event"].sum()),
        "Logrank_p_Binary70": lr_p_d,
        "Univar_HR_per_SD": float(sdu_row["exp(coef)"]),
        "Univar_CI_low": float(sdu_row["exp(coef) lower 95%"]),
        "Univar_CI_high": float(sdu_row["exp(coef) upper 95%"]),
        "Univar_p": float(sdu_row["p"]),
        "Multivar_HR_per_SD": float(sdm_row["exp(coef)"]),
        "Multivar_CI_low": float(sdm_row["exp(coef) lower 95%"]),
        "Multivar_CI_high": float(sdm_row["exp(coef) upper 95%"]),
        "Multivar_p": float(sdm_row["p"]),
        "C_index_Base_Gleason_Stage": c_db,
        "C_index_Full_with_CRC": c_df,
        "Delta_C_index": c_df - c_db
    })

    bcr_df = pd.DataFrame(bcr_rows)
    bcr_df.to_csv(os.path.join(OUT_DIR, "r1_1_external_bcr_prognostic_evaluation.csv"), index=False)
    print("\n=== R1-1: External Cohorts Biochemical Recurrence (BCR) Results ===", flush=True)
    print(bcr_df.to_string(index=False), flush=True)
