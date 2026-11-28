import os
import re
import gzip
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test, proportional_hazard_test

from run_all_revision_analyses import (
    REC_DIR, EXT_DIR, OUT_DIR, ID2SYM, SYM2ID, is_immune, bh_fdr,
    bootstrap_metrics, calibration_stats, compute_singscore_sym, load_prad_data
)

def parse_geo_series_matrix_with_gpl(matrix_gz, gpl_annot_gz):
    # Parse GPL10558.annot.gz for probe -> symbol
    probe2sym = {}
    in_tbl = False
    header = None
    id_i, sym_i = 0, None
    with gzip.open(gpl_annot_gz, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if line.startswith("!platform_table_begin"):
                in_tbl = True
                continue
            elif line.startswith("!platform_table_end"):
                break
            elif in_tbl:
                parts = line.split("\t")
                if header is None:
                    header = parts
                    for i, h in enumerate(header):
                        if h.lower() in ("gene symbol", "symbol", "gene_symbol"):
                            sym_i = i
                            break
                    continue
                if sym_i is not None and sym_i < len(parts):
                    s = parts[sym_i].split("///")[0].strip()
                    if s and s != "---":
                        probe2sym[parts[0]] = s

    sample_headers = {}
    in_table = False
    gsms = []
    sym_sums = {}
    sym_counts = {}

    with gzip.open(matrix_gz, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if line.startswith("!Sample_"):
                parts = line.split("\t")
                key = parts[0][1:]
                vals = [p.strip('"') for p in parts[1:]]
                sample_headers.setdefault(key, []).append(vals)
            elif line.startswith("!series_matrix_table_begin"):
                in_table = True
                continue
            elif line.startswith("!series_matrix_table_end"):
                break
            elif in_table:
                parts = line.split("\t")
                if not gsms:
                    gsms = [p.strip('"') for p in parts[1:]]
                    continue
                pid = parts[0].strip('"')
                sym = probe2sym.get(pid)
                if not sym:
                    continue
                try:
                    vals = np.array([float(x) if x not in ("", "null", "NA") else np.nan for x in parts[1:]], dtype=np.float64)
                except Exception:
                    continue
                if sym not in sym_sums:
                    sym_sums[sym] = np.nan_to_num(vals, nan=0.0)
                    sym_counts[sym] = (~np.isnan(vals)).astype(np.int32)
                else:
                    sym_sums[sym] += np.nan_to_num(vals, nan=0.0)
                    sym_counts[sym] += (~np.isnan(vals)).astype(np.int32)

    syms = sorted(sym_sums.keys())
    mat = np.vstack([sym_sums[s] / np.maximum(1, sym_counts[s]) for s in syms])
    expr_sym = pd.DataFrame(mat, index=syms, columns=gsms)

    # Parse clinical characteristics per GSM
    meta_rows = []
    for i, gsm in enumerate(gsms):
        row = {"gsm": gsm}
        blob_list = []
        for k, vlist in sample_headers.items():
            for vals in vlist:
                if i < len(vals) and vals[i]:
                    val = vals[i]
                    blob_list.append(f"{k}:{val}")
                    if ":" in val:
                        ck, cv = val.split(":", 1)
                        row[ck.strip().lower()] = cv.strip()
        row["blob"] = " | ".join(blob_list)
        meta_rows.append(row)
    meta_df = pd.DataFrame(meta_rows).set_index("gsm")
    return expr_sym, meta_df

if __name__ == "__main__":
    print("=== Loading TCGA-PRAD Discovery Data & Fitting Locked Models ===", flush=True)
    prad_cnt, prad_clin, dedup_df, pt505_df = load_prad_data()
    samples_497 = dedup_df.index.tolist()
    pids_497 = dedup_df["tcga.gdc_cases.submitter_id"].to_numpy()

    expr_497 = prad_cnt[samples_497].astype(float)
    logcpm_497 = np.log2(expr_497 / expr_497.sum(axis=0) * 1e6 + 1.0)
    expr_sym_497 = expr_497.copy()
    expr_sym_497["gene_symbol"] = [ID2SYM.get(g, g) for g in expr_sym_497.index]
    expr_sym_497 = expr_sym_497.dropna(subset=["gene_symbol"]).groupby("gene_symbol").sum()
    logcpm_sym_497 = np.log2(expr_sym_497 / expr_sym_497.sum(axis=0) * 1e6 + 1.0)

    crc_sig = pd.read_csv(os.path.join(OUT_DIR, "crc_meta_signature_400_with_I2.csv"))
    crc_up_syms = crc_sig[crc_sig.direction == "up"]["gene_symbol"].dropna().unique().tolist()
    crc_dn_syms = crc_sig[crc_sig.direction == "down"]["gene_symbol"].dropna().unique().tolist()
    crc_all_syms = set(crc_up_syms) | set(crc_dn_syms)
    crc_all_ids = set(crc_sig["gene_id"])

    # Load ESTIMATE genes
    from run_m1_negative_controls import load_estimate_genesets
    est_gmt = load_estimate_genesets()
    est_stromal = est_gmt["StromalSignature"]
    est_immune = est_gmt["ImmuneSignature"]

    # Discovery singscore + ESTIMATE singscore residualization (strictly portable across platforms!)
    prad_sing_raw = compute_singscore_sym(logcpm_sym_497, crc_up_syms, crc_dn_syms)
    prad_est_str = compute_singscore_sym(logcpm_sym_497, est_stromal, [])
    prad_est_imm = compute_singscore_sym(logcpm_sym_497, est_immune, [])
    X_est_sing = np.column_stack([np.ones(len(samples_497)), prad_est_str, prad_est_imm])
    beta_sing_frozen, *_ = np.linalg.lstsq(X_est_sing, prad_sing_raw, rcond=None)
    prad_sing_adj = prad_sing_raw - X_est_sing[:, 1:] @ beta_sing_frozen[1:]
    thr_sing_raw_frozen = float(np.quantile(prad_sing_raw, 0.70))
    thr_sing_adj_frozen = float(np.quantile(prad_sing_adj, 0.70))

    # Discovery ssGSEA scores & labels
    oof_df = pd.read_csv(os.path.join(OUT_DIR, "prad_497_labels_and_oof_predictions.csv"))
    y_prad_adj = oof_df["label_adj"].to_numpy()
    y_prad_raw = oof_df["label_raw"].to_numpy()

    # Candidate non-signature, non-immune genes in PRAD (symbol level for seamless cross-platform locked model!)
    keep_sym = (expr_sym_497 >= 10).sum(axis=1) >= max(2, int(0.1 * expr_sym_497.shape[1]))
    cand_syms = [s for s in logcpm_sym_497.index[keep_sym] if s not in crc_all_syms and not is_immune(s)]
    top2000_syms = logcpm_sym_497.loc[cand_syms].var(axis=1).sort_values(ascending=False).index[:2000].tolist()

    # Fit Strictly Locked Discovery Classifier on Top 2000 PRAD genes (NO retraining on external common genes!)
    X_tr_raw = logcpm_sym_497.loc[top2000_syms].T.to_numpy() # 497 x 2000
    f_vals, _ = f_classif(X_tr_raw, y_prad_adj)
    top1000_idx = np.argsort(np.nan_to_num(f_vals, nan=-1.0))[::-1][:1000]
    locked_1000_syms = [top2000_syms[i] for i in top1000_idx]

    # Model 1: Strictly Frozen Z-score Classifier (uses PRAD training mean & SD, or cohort z-score with fixed weights)
    X_tr_1000 = logcpm_sym_497.loc[locked_1000_syms].T.to_numpy()
    tr_mean = X_tr_1000.mean(axis=0)
    tr_std = np.where(X_tr_1000.std(axis=0) == 0, 1.0, X_tr_1000.std(axis=0))
    X_tr_z = (X_tr_1000 - tr_mean) / tr_std
    clf_locked_z = LogisticRegression(C=0.05, solver="liblinear", max_iter=1000).fit(X_tr_z, y_prad_adj)

    # Model 2: Strictly Single-Sample Within-Sample Rank Classifier (ranks across the 1000 locked genes within each individual patient!)
    # Missing genes in an external platform are imputed at median rank (0.5) before applying locked weights!
    def within_sample_rank_transform(df_1000_genes_x_samples):
        # For each sample (column), rank available genes from 0 to 1, centered at 0 (so missing = 0.0)
        ranks = df_1000_genes_x_samples.rank(axis=0, method="average", na_option="keep", pct=True) - 0.5
        return ranks.fillna(0.0).T.to_numpy() * 2.0 # scaled to [-1, 1]

    X_tr_rank = within_sample_rank_transform(logcpm_sym_497.loc[locked_1000_syms])
    clf_locked_rank = LogisticRegression(C=0.2, solver="liblinear", max_iter=1000).fit(X_tr_rank, y_prad_adj)

    # Also fit on y_prad_raw for exact comparison with original submission
    clf_locked_z_raw = LogisticRegression(C=0.05, solver="liblinear", max_iter=1000).fit(X_tr_z, y_prad_raw)
    clf_locked_rank_raw = LogisticRegression(C=0.2, solver="liblinear", max_iter=1000).fit(X_tr_rank, y_prad_raw)

    # =========================================================================
    # Load All 5 External Cohorts: SU2C, Taylor, DKFZ 2018, Cambridge (GSE70768), Stockholm (GSE70769)
    # =========================================================================
    ext_cohorts = {}

    # 1. SU2C (2015) RNA-seq
    su_mat = pd.read_csv(os.path.join(EXT_DIR, "su2c", "su2c_expression_entrez.csv"), index_col=0)
    gmap = pd.read_csv(os.path.join(EXT_DIR, "su2c", "all_hugo_to_entrez.csv")).dropna(subset=["entrezGeneId", "hugoGeneSymbol"])
    ent2sym = dict(zip(gmap["entrezGeneId"].astype(int), gmap["hugoGeneSymbol"]))
    su_mat.index = [ent2sym.get(int(e), str(e)) for e in su_mat.index]
    su_mat = su_mat[~su_mat.index.duplicated(keep="first")]
    su_log = np.log2(su_mat.astype(float) + 1.0)
    su_clin_s = pd.read_csv(os.path.join(EXT_DIR, "su2c", "prad_su2c_2015_clinical_sample.csv"), index_col=0)
    su_clin_p = pd.read_csv(os.path.join(EXT_DIR, "su2c", "prad_su2c_2015_clinical_patient.csv"), index_col=0)
    ext_cohorts["SU2C/PCF 2015 (Metastatic RNA-seq)"] = (su_log, su_clin_s, su_clin_p)

    # 2. Taylor (GSE21034) All 150 tumors and Primary-only 131 tumors
    tay_all = pd.read_csv(os.path.join(EXT_DIR, "taylor", "taylor_expr_symbol_all.csv.gz"), index_col=0)
    tay_meta = pd.read_csv(os.path.join(EXT_DIR, "taylor", "taylor_sample_meta.csv")).set_index("gsm")
    tay_150_gsms = tay_meta[tay_meta["tissue_Notebook11"].isin(["primary", "tumor", "tumour"])].index.tolist()
    tay_131_gsms = tay_meta[tay_meta["tissue_Notebook11"].isin(["primary", "tumor", "tumour"]) & (~tay_meta["is_metastasis"])].index.tolist()
    tay_19_gsms = tay_meta[tay_meta["tissue_Notebook11"].isin(["primary", "tumor", "tumour"]) & (tay_meta["is_metastasis"])].index.tolist()
    ext_cohorts["Taylor GSE21034 (All 150 tumors: 131 primary + 19 met)"] = (tay_all[tay_150_gsms], tay_meta.loc[tay_150_gsms], None)
    ext_cohorts["Taylor GSE21034 (Localized primary only, n=131)"] = (tay_all[tay_131_gsms], tay_meta.loc[tay_131_gsms], None)

    # 3. Unseen Cohort 1: DKFZ 2018 (RNA-seq, cBioPortal prostate_dkfz_2018)
    dkfz_mat = pd.read_csv(os.path.join(EXT_DIR, "cbio_extra", "prostate_dkfz_2018_rna_seq_mrna.csv"), index_col=0)
    dkfz_mat.index = [ent2sym.get(int(e), str(e)) for e in dkfz_mat.index]
    dkfz_mat = dkfz_mat[~dkfz_mat.index.duplicated(keep="first")]
    dkfz_log = np.log2(np.maximum(dkfz_mat.astype(float), 0.0) + 1.0)
    dkfz_clin_s = pd.read_csv(os.path.join(EXT_DIR, "cbio_extra", "prostate_dkfz_2018_clinical_sample.csv"), index_col=0)
    dkfz_clin_p = pd.read_csv(os.path.join(EXT_DIR, "cbio_extra", "prostate_dkfz_2018_clinical_patient.csv"), index_col=0)
    # Deduplicate DKFZ to 1 sample per patient (sample IDs are like ICGC_PCA001_T01 -> patient ICGC_PCA001)
    dkfz_samples_df = pd.DataFrame({"sample": dkfz_log.columns, "pid": [s.rsplit("_", 1)[0] for s in dkfz_log.columns]})
    dkfz_dedup_s = dkfz_samples_df.drop_duplicates(subset=["pid"])["sample"].tolist()
    print(f"DKFZ 2018 RNA-seq: {dkfz_log.shape[1]} samples across {len(dkfz_dedup_s)} unique patients", flush=True)
    ext_cohorts["DKFZ 2018 (Unseen Early-Onset RNA-seq)"] = (dkfz_log[dkfz_dedup_s], dkfz_clin_s, dkfz_clin_p)

    # 4 & 5. Unseen Cohorts 2 & 3: Cambridge (GSE70768) & Stockholm (GSE70769) Microarray
    gpl10558 = os.path.join(EXT_DIR, "gse70768_70769", "GPL10558.annot.gz")
    for gse_id, gse_label in [("GSE70768", "Cambridge GSE70768 (Unseen Localized Microarray)"),
                              ("GSE70769", "Stockholm GSE70769 (Unseen Localized Microarray)")]:
        mat_f = os.path.join(EXT_DIR, "gse70768_70769", f"{gse_id}_series_matrix.txt.gz")
        expr_gse, meta_gse = parse_geo_series_matrix_with_gpl(mat_f, gpl10558)
        # Filter to tumor samples only (exclude benign/normal if present in sample type or title)
        if "sample type" in meta_gse.columns:
            is_tum = meta_gse["sample type"].astype(str).str.lower().str.contains("tumour|tumor|cancer")
        else:
            is_tum = pd.Series(True, index=meta_gse.index)
        tum_gsms = meta_gse.index[is_tum].tolist()
        print(f"{gse_id}: total={len(meta_gse)}, tumor samples={len(tum_gsms)}, genes={len(expr_gse)}", flush=True)
        ext_cohorts[f"{gse_label}"] = (expr_gse[tum_gsms], meta_gse.loc[tum_gsms], None)

    # Evaluate all external cohorts under:
    # (1) Cohort-relative 70th percentile vs Discovery-frozen threshold (M2)
    # (2) Locked classifier (no retraining) vs Single-sample within-sample rank classifier (M3)
    # (3) Calibration metrics & gene coverage table (R1-2, m3)
    ext_eval_rows = []
    gene_cov_rows = []

    for cname, (expr_df, c_s, c_p) in ext_cohorts.items():
        # Gene coverage check (m3)
        n_up_pres = sum(s in expr_df.index for s in crc_up_syms)
        n_dn_pres = sum(s in expr_df.index for s in crc_dn_syms)
        n_2000_pres = sum(s in expr_df.index for s in top2000_syms)
        n_1000_pres = sum(s in expr_df.index for s in locked_1000_syms)
        gene_cov_rows.append({
            "Cohort": cname,
            "Samples_n": expr_df.shape[1],
            "Total_Genes_Measured": expr_df.shape[0],
            "Signature_Up_200": f"{n_up_pres}/200 ({100*n_up_pres/200:.1f}%)",
            "Signature_Down_200": f"{n_dn_pres}/200 ({100*n_dn_pres/200:.1f}%)",
            "Candidate_Features_2000": f"{n_2000_pres}/2000 ({100*n_2000_pres/2000:.1f}%)",
            "Locked_Classifier_1000": f"{n_1000_pres}/1000 ({100*n_1000_pres/1000:.1f}%)"
        })

        # Compute scores in external cohort:
        # A. Cohort z-score projection (original Notebook 10/12 method)
        m_e = expr_df.mean(axis=1).to_numpy(copy=True)[:, None]
        s_e = expr_df.std(axis=1).to_numpy(copy=True)[:, None]
        s_e[s_e == 0] = np.nan
        Z_e = pd.DataFrame((expr_df.to_numpy() - m_e) / s_e, index=expr_df.index, columns=expr_df.columns)
        u_pres = [s for s in crc_up_syms if s in Z_e.index]
        d_pres = [s for s in crc_dn_syms if s in Z_e.index]
        sc_z = (Z_e.loc[u_pres].mean(axis=0, skipna=True) - Z_e.loc[d_pres].mean(axis=0, skipna=True)).to_numpy()
        y_z_70 = (sc_z >= np.quantile(sc_z, 0.70)).astype(int)

        # B. Discovery-frozen singscore + discovery-frozen ESTIMATE residualization (R2-M2)
        sc_sing_raw = compute_singscore_sym(expr_df, crc_up_syms, crc_dn_syms)
        est_str_e = compute_singscore_sym(expr_df, est_stromal, [])
        est_imm_e = compute_singscore_sym(expr_df, est_immune, [])
        X_est_e = np.column_stack([np.ones(expr_df.shape[1]), est_str_e, est_imm_e])
        sc_sing_adj_frozen = sc_sing_raw - X_est_e[:, 1:] @ beta_sing_frozen[1:]

        y_sing_70 = (sc_sing_adj_frozen >= np.quantile(sc_sing_adj_frozen, 0.70)).astype(int)
        y_sing_frozen_cut = (sc_sing_adj_frozen >= thr_sing_adj_frozen).astype(int)
        y_sing_raw_frozen_cut = (sc_sing_raw >= thr_sing_raw_frozen).astype(int)

        # Features for locked 1000-gene models (missing genes filled with 0 in z-space or 0 in centered rank space)
        aligned_1000_z = Z_e.reindex(locked_1000_syms).fillna(0.0).T.to_numpy()
        aligned_1000_raw = expr_df.reindex(locked_1000_syms)
        aligned_1000_rank = within_sample_rank_transform(aligned_1000_raw)

        # Predictions from strictly locked models (NO retraining!)
        prob_locked_z = clf_locked_z.predict_proba(aligned_1000_z)[:, 1]
        prob_locked_rank = clf_locked_rank.predict_proba(aligned_1000_rank)[:, 1]
        prob_locked_z_raw = clf_locked_z_raw.predict_proba(aligned_1000_z)[:, 1]
        prob_locked_rank_raw = clf_locked_rank_raw.predict_proba(aligned_1000_rank)[:, 1]

        for eval_scheme, y_target, sc_target, p_pred in [
            ("Locked Z-score Classifier vs Cohort-70th Z-label (adj-trained)", y_z_70, sc_z, prob_locked_z),
            ("Locked Z-score Classifier vs Cohort-70th Z-label (raw-trained)", y_z_70, sc_z, prob_locked_z_raw),
            ("Single-Sample Rank Classifier vs Cohort-70th Singscore-label", y_sing_70, sc_sing_adj_frozen, prob_locked_rank),
            ("Single-Sample Rank Classifier vs Discovery-Frozen Cutoff Label", y_sing_frozen_cut, sc_sing_adj_frozen, prob_locked_rank),
            ("Locked Z-score Classifier vs Discovery-Frozen Cutoff Label", y_sing_frozen_cut, sc_sing_adj_frozen, prob_locked_z),
        ]:
            if len(np.unique(y_target)) < 2:
                continue
            bm = bootstrap_metrics(y_target, p_pred, n_boot=1000)
            cal = calibration_stats(y_target, p_pred)
            rho_s, p_s = stats.spearmanr(p_pred, sc_target)
            ext_eval_rows.append({
                "Cohort": cname,
                "Scheme": eval_scheme,
                "N": len(y_target),
                "High_n": int(y_target.sum()),
                "Prevalence_pct": 100.0 * y_target.mean(),
                "AUROC": bm["auroc"],
                "AUROC_2.5": bm["auroc_ci"][0],
                "AUROC_97.5": bm["auroc_ci"][1],
                "AUPRC": bm["auprc"],
                "AUPRC_2.5": bm["auprc_ci"][0],
                "AUPRC_97.5": bm["auprc_ci"][1],
                "Spearman_rho": rho_s,
                "Spearman_p": p_s,
                "Brier": cal["brier"],
                "Cal_Intercept": cal["cal_intercept"],
                "Cal_Slope": cal["cal_slope"]
            })

    pd.DataFrame(gene_cov_rows).to_csv(os.path.join(OUT_DIR, "m3_external_gene_coverage.csv"), index=False)
    ext_df = pd.DataFrame(ext_eval_rows)
    ext_df.to_csv(os.path.join(OUT_DIR, "external_validation_comprehensive.csv"), index=False)
    print("\n=== External Validation & Unseen Cohorts Results ===", flush=True)
    print(ext_df[["Cohort", "Scheme", "N", "High_n", "Prevalence_pct", "AUROC", "AUROC_2.5", "AUROC_97.5", "AUPRC", "Spearman_rho", "Brier"]].to_string(index=False), flush=True)

    # =========================================================================
    # 3. R2-M3: Reference Cohort Size Stability Simulation (n = 10, 25, 50, 100)
    # =========================================================================
    print("\n=== 3. R2-M3: Z-score Reference Cohort Size Stability Simulation ===", flush=True)
    rng = np.random.default_rng(42)
    sim_rows = []
    for cname in ["SU2C/PCF 2015 (Metastatic RNA-seq)", "Taylor GSE21034 (All 150 tumors: 131 primary + 19 met)"]:
        expr_df = ext_cohorts[cname][0]
        # Full cohort reference predictions
        m_full = expr_df.mean(axis=1).to_numpy(copy=True)[:, None]
        s_full = expr_df.std(axis=1).to_numpy(copy=True)[:, None]
        s_full[s_full == 0] = np.nan
        Z_full = pd.DataFrame((expr_df.to_numpy() - m_full) / s_full, index=expr_df.index, columns=expr_df.columns)
        X_full = Z_full.reindex(locked_1000_syms).fillna(0.0).T.to_numpy()
        p_full = clf_locked_z.predict_proba(X_full)[:, 1]

        N_c = expr_df.shape[1]
        expr_sub = expr_df.reindex(locked_1000_syms)
        mat_sub = expr_sub.to_numpy() # 1000 x N_c

        for ref_size in [10, 25, 50, 100]:
            if ref_size >= N_c:
                continue
            p_draws = np.zeros((N_c, 50))
            for rep in range(50):
                ref_idx = rng.choice(N_c, size=ref_size, replace=False)
                m_ref = np.nanmean(mat_sub[:, ref_idx], axis=1, keepdims=True)
                s_ref = np.nanstd(mat_sub[:, ref_idx], axis=1, keepdims=True)
                s_ref[s_ref == 0] = np.nan
                Z_rep = np.nan_to_num((mat_sub - m_ref) / s_ref, nan=0.0).T
                p_draws[:, rep] = clf_locked_z.predict_proba(Z_rep)[:, 1]
            mad_vs_full = float(np.mean(np.abs(p_draws - p_full[:, None])))
            within_pat_sd = float(np.mean(np.std(p_draws, axis=1)))
            label_flip_rate = float(np.mean((p_draws >= 0.5) != (p_full[:, None] >= 0.5)) * 100.0)
            sim_rows.append({
                "Cohort": cname,
                "Reference_Size": ref_size,
                "Mean_Within_Patient_Prob_SD": within_pat_sd,
                "Mean_Abs_Diff_vs_Full_Cohort": mad_vs_full,
                "Binary_Classification_Flip_pct": label_flip_rate
            })
    sim_df = pd.DataFrame(sim_rows)
    sim_df.to_csv(os.path.join(OUT_DIR, "m3_zscore_reference_size_stability.csv"), index=False)
    print(sim_df.to_string(index=False), flush=True)
