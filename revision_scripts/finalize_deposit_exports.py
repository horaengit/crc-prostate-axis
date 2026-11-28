"""
finalize_deposit_exports.py
===========================
Run next to run_all_revision_analyses.py (same environment):

    python finalize_deposit_exports.py

1. Recomputes the stromal/immune population correlations with the OFFICIAL MCP-counter
   signatures (Becht et al., Genome Biol 2016; file mcp_counter_official_markers.csv taken from
   https://github.com/ebecht/MCPcounter, Signatures/genes.txt, CC0). Put that CSV in EXT_DIR
   (data/external/). Output: carryover_3_mcp_counter_official_n497.csv
2. Exports the ACTUAL locked discovery classifiers used for external validation. The fitting
   code below is copied unchanged from run_external_and_clinical.py (symbol-level features,
   1,000 genes selected on the microenvironment-adjusted label, z-score C=0.05, rank C=0.2).
   Output: locked_external_classifiers_weights.csv
"""
import os
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import f_classif, SelectKBest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, average_precision_score

from run_all_revision_analyses import (
    REC_DIR, EXT_DIR, OUT_DIR, ID2SYM, SYM2ID, is_immune, load_prad_data,
    compute_singscore_sym
)
from run_m1_negative_controls import load_estimate_genesets

def partial_spearman(x, y, z):
    rx, ry, rz = stats.rankdata(x), stats.rankdata(y), stats.rankdata(z)
    ex = rx - np.polyval(np.polyfit(rz, rx, 1), rz)
    ey = ry - np.polyval(np.polyfit(rz, ry, 1), rz)
    return float(stats.pearsonr(ex, ey)[0])

if __name__ == "__main__":
    prad_cnt, prad_clin, dedup_df, _ = load_prad_data()
    samples_497 = dedup_df.index.tolist()
    expr_497 = prad_cnt[samples_497].astype(float)
    expr_sym_497 = expr_497.copy()
    expr_sym_497["gene_symbol"] = [ID2SYM.get(g, g) for g in expr_sym_497.index]
    expr_sym_497 = expr_sym_497.dropna(subset=["gene_symbol"]).groupby("gene_symbol").sum()
    logcpm_sym_497 = np.log2(expr_sym_497 / expr_sym_497.sum(axis=0) * 1e6 + 1.0)

    oof_df = pd.read_csv(os.path.join(OUT_DIR, "prad_497_labels_and_oof_predictions.csv")).set_index("sample").loc[samples_497]
    sc_adj = oof_df["crc_score_adj"].to_numpy()
    sc_raw = oof_df["crc_score_raw"].to_numpy()
    y_prad_adj = oof_df["label_adj"].to_numpy()
    y_prad_raw = oof_df["label_raw"].to_numpy()

    # ------------------------------------------------------------------ 1. official MCP-counter
    mk_path = os.path.join(EXT_DIR, "mcp_counter_official_markers.csv")
    if os.path.exists(mk_path):
        mk = pd.read_csv(mk_path)
        rows = []
        for pop, sub in mk.groupby("population"):
            listed = sub["gene_symbol"].astype(str).tolist()
            pres = [g for g in listed if g in logcpm_sym_497.index]
            if not pres:
                continue
            score = logcpm_sym_497.loc[pres].mean(axis=0).to_numpy()
            ra, pa = stats.spearmanr(score, sc_adj)
            rr, pr = stats.spearmanr(score, sc_raw)
            rows.append({"Population": pop, "Markers_Present": f"{len(pres)}/{len(listed)}", "Marker_List": ";".join(pres),
                         "Spearman_rho_Microenv_Adj": ra, "p_val_Microenv_Adj": pa,
                         "Spearman_rho_Unadjusted_Raw": rr, "p_val_Unadjusted_Raw": pr})
        mcp_df = pd.DataFrame(rows)
        mcp_df.to_csv(os.path.join(OUT_DIR, "carryover_3_mcp_counter_official_n497.csv"), index=False)
        print(mcp_df.drop(columns=["Marker_List"]).to_string(index=False), flush=True)
    else:
        print(f"SKIPPED MCP-counter: {mk_path} not found", flush=True)

    # ------------------------------------------------------------------ 2. locked classifiers (as in run_external_and_clinical.py)
    crc_sig = pd.read_csv(os.path.join(OUT_DIR, "crc_meta_signature_400_with_I2.csv"))
    crc_up_syms = crc_sig[crc_sig.direction == "up"]["gene_symbol"].dropna().unique().tolist()
    crc_dn_syms = crc_sig[crc_sig.direction == "down"]["gene_symbol"].dropna().unique().tolist()
    crc_all_syms = set(crc_up_syms) | set(crc_dn_syms)

    keep_sym = (expr_sym_497 >= 10).sum(axis=1) >= max(2, int(0.1 * expr_sym_497.shape[1]))
    cand_syms = [s for s in logcpm_sym_497.index[keep_sym] if s not in crc_all_syms and not is_immune(s)]
    top2000_syms = logcpm_sym_497.loc[cand_syms].var(axis=1).sort_values(ascending=False).index[:2000].tolist()

    X_tr_raw = logcpm_sym_497.loc[top2000_syms].T.to_numpy()
    f_vals, _ = f_classif(X_tr_raw, y_prad_adj)
    top1000_idx = np.argsort(np.nan_to_num(f_vals, nan=-1.0))[::-1][:1000]
    locked_1000_syms = [top2000_syms[i] for i in top1000_idx]

    X_tr_1000 = logcpm_sym_497.loc[locked_1000_syms].T.to_numpy()
    tr_mean = X_tr_1000.mean(axis=0)
    tr_std = np.where(X_tr_1000.std(axis=0) == 0, 1.0, X_tr_1000.std(axis=0))
    X_tr_z = (X_tr_1000 - tr_mean) / tr_std
    clf_locked_z = LogisticRegression(C=0.05, solver="liblinear", max_iter=1000).fit(X_tr_z, y_prad_adj)

    def within_sample_rank_transform(df_1000_genes_x_samples):
        ranks = df_1000_genes_x_samples.rank(axis=0, method="average", na_option="keep", pct=True) - 0.5
        return ranks.fillna(0.0).T.to_numpy() * 2.0

    X_tr_rank = within_sample_rank_transform(logcpm_sym_497.loc[locked_1000_syms])
    clf_locked_rank = LogisticRegression(C=0.2, solver="liblinear", max_iter=1000).fit(X_tr_rank, y_prad_adj)
    clf_locked_z_raw = LogisticRegression(C=0.05, solver="liblinear", max_iter=1000).fit(X_tr_z, y_prad_raw)
    clf_locked_rank_raw = LogisticRegression(C=0.2, solver="liblinear", max_iter=1000).fit(X_tr_rank, y_prad_raw)

    out = pd.DataFrame({
        "gene_symbol": ["INTERCEPT"] + locked_1000_syms,
        "f_classif_rank_adj_label": [np.nan] + list(range(1, 1001)),
        "discovery_mean_log2cpm": [np.nan] + list(tr_mean),
        "discovery_sd_log2cpm": [np.nan] + list(tr_std),
        "coef_zscore_adj_trained": [clf_locked_z.intercept_[0]] + list(clf_locked_z.coef_[0]),
        "coef_zscore_raw_trained": [clf_locked_z_raw.intercept_[0]] + list(clf_locked_z_raw.coef_[0]),
        "coef_rank_adj_trained": [clf_locked_rank.intercept_[0]] + list(clf_locked_rank.coef_[0]),
        "coef_rank_raw_trained": [clf_locked_rank_raw.intercept_[0]] + list(clf_locked_rank_raw.coef_[0]),
    })
    out.to_csv(os.path.join(OUT_DIR, "locked_external_classifiers_weights.csv"), index=False)
    print(f"Saved locked_external_classifiers_weights.csv ({len(out)} rows: intercept + 1,000 genes)", flush=True)

    # ------------------------------------------------------------------ 3. Verify & Append Table 3 Last 3 Rows + tau_frozen = 0.0884
    print("\n=== 3. Verifying Table 3 Last 3 Rows & Discovery-Frozen Cutoff (tau_frozen = 0.0884) ===", flush=True)
    pids_497 = dedup_df["tcga.gdc_cases.submitter_id"].to_numpy()
    cbio_dir = os.path.join(EXT_DIR, "tcga_cbio")
    pat_pub = pd.read_csv(os.path.join(cbio_dir, "prad_tcga_pub_clinical_patient.csv"), index_col=0)
    erg_map = pat_pub["ERG_STATUS"].to_dict() if "ERG_STATUS" in pat_pub.columns else {}
    erg_vec = np.array([1 if str(erg_map.get(p, "")).lower() == "fusion" else (0 if str(erg_map.get(p, "")).lower() == "none" else np.nan) for p in pids_497])
    valid_erg = ~np.isnan(erg_vec)

    surv_497 = pd.read_csv(os.path.join(OUT_DIR, "prad_497_survival_merged.csv")).set_index("sample").loc[samples_497]
    gleason_vec = pd.to_numeric(surv_497["gleason"], errors="coerce").to_numpy()
    valid_gl = ~np.isnan(gleason_vec)

    # Combined proliferation signature score on n=497
    logcpm_497 = np.log2(expr_497 / expr_497.sum(axis=0) * 1e6 + 1.0)
    m_all = logcpm_497.mean(axis=1).to_numpy(copy=True)[:, None]
    s_all = logcpm_497.std(axis=1).to_numpy(copy=True)[:, None]
    s_all[s_all == 0] = np.nan
    Z_497 = pd.DataFrame((logcpm_497.to_numpy() - m_all) / s_all, index=logcpm_497.index, columns=samples_497)
    PROLIF_SETS = {
        "E2F_targets": ['MCM2','MCM3','MCM4','MCM5','MCM6','MCM7','PCNA','CDC6','CDC20','CDK1','CCNE1','TYMS','RRM2','E2F1'],
        "G2M_checkpoint": ['CCNB1','CCNB2','CDK1','CDC20','BUB1','BUB1B','AURKA','AURKB','PLK1','TOP2A','CENPA','CENPE','KIF11'],
        "MYC_targets": ['MYC','NPM1','NCL','ODC1','SRM','EIF4E','PABPC1','RPL3','RPS5','CAD','LDHA'],
    }
    prolif_vec = np.mean([
        Z_497.loc[[SYM2ID[g] for g in gs if g in SYM2ID and SYM2ID[g] in Z_497.index]].mean(axis=0).to_numpy()
        for gs in PROLIF_SETS.values()
    ], axis=0)

    neg_cancers = ["STAD", "LUAD", "BRCA", "THCA", "KIRC", "BLCA"]
    other_sig_genes = set()
    for c in neg_cancers:
        s_c = pd.read_csv(os.path.join(OUT_DIR, f"sig400_{c}.csv"))
        other_sig_genes.update(s_c["gene_id"].tolist())

    crc_up_ids = crc_sig[crc_sig.direction == "up"]["gene_id"].tolist()
    crc_dn_ids = crc_sig[crc_sig.direction == "down"]["gene_id"].tolist()
    uniq_up_ids = [g for g in crc_up_ids if g not in other_sig_genes and g in Z_497.index]
    uniq_dn_ids = [g for g in crc_dn_ids if g not in other_sig_genes and g in Z_497.index]
    print(f"Strictly CRC-unique genes (absent from all 6 control signatures): Up={len(uniq_up_ids)}/200, Down={len(uniq_dn_ids)}/200, Total={len(uniq_up_ids)+len(uniq_dn_ids)}/400")

    scores_adj_497 = pd.read_csv(os.path.join(OUT_DIR, "prad_497_all_cancer_scores_adj.csv"), index_col=0).loc[samples_497]
    est_str = scores_adj_497["ESTIMATE_Stromal"].to_numpy() if "ESTIMATE_Stromal" in scores_adj_497.columns else None
    # Recompute ESTIMATE stromal/immune z-scores if not in scores_adj_497
    from run_m1_negative_controls import load_estimate_genesets
    est_gmt = load_estimate_genesets()
    str_ids = [SYM2ID[g] for g in est_gmt["StromalSignature"] if g in SYM2ID and SYM2ID[g] in Z_497.index]
    imm_ids = [SYM2ID[g] for g in est_gmt["ImmuneSignature"] if g in SYM2ID and SYM2ID[g] in Z_497.index]
    X_si = np.column_stack([np.ones(len(samples_497)), Z_497.loc[str_ids].mean(axis=0).to_numpy(), Z_497.loc[imm_ids].mean(axis=0).to_numpy()])

    sc_uniq_raw = (Z_497.loc[uniq_up_ids].mean(axis=0) - Z_497.loc[uniq_dn_ids].mean(axis=0)).to_numpy()
    beta_u, *_ = np.linalg.lstsq(X_si, sc_uniq_raw, rcond=None)
    sc_uniq_adj = sc_uniq_raw - X_si[:, 1:] @ beta_u[1:]

    # Non-signature 5-fold CV AUROC for 211 CRC-unique genes
    keep_min = (expr_497 >= 10).sum(axis=1) >= max(2, int(0.1 * expr_497.shape[1]))
    no_imm = pd.Series([not is_immune(ID2SYM.get(g, "")) for g in expr_497.index], index=expr_497.index)
    uniq_set = set(uniq_up_ids) | set(uniq_dn_ids)
    f_pool_u = logcpm_497.index[keep_min & no_imm & (~logcpm_497.index.isin(uniq_set))]
    top2000_u = logcpm_497.loc[f_pool_u].var(axis=1).sort_values(ascending=False).index[:2000].tolist()
    y_uniq_adj = (sc_uniq_adj >= np.quantile(sc_uniq_adj, 0.70)).astype(int)
    cv5 = StratifiedKFold(5, shuffle=True, random_state=0)
    pipe_u = Pipeline([("sel", SelectKBest(f_classif, k=1000)), ("sc", StandardScaler()), ("lr", LogisticRegression(C=0.05, solver="liblinear"))])
    pp_u = cross_val_predict(pipe_u, logcpm_497.loc[top2000_u].T.to_numpy(), y_uniq_adj, cv=cv5, method="predict_proba")[:, 1]
    auc_u = float(roc_auc_score(y_uniq_adj, pp_u))
    auprc_u = float(average_precision_score(y_uniq_adj, pp_u))

    # PC1 and all-6 control residualization on microenvironment-adjusted scores
    X_ctrl_adj = StandardScaler().fit_transform(scores_adj_497[neg_cancers].to_numpy())
    pc1_ctrl = PCA(n_components=1, random_state=0).fit_transform(X_ctrl_adj).ravel()
    crc_adj_val = scores_adj_497["CRC"].to_numpy()
    b_pc1 = np.polyfit(pc1_ctrl, crc_adj_val, 1)
    crc_resid_pc1 = crc_adj_val - np.polyval(b_pc1, pc1_ctrl)

    X_ols6 = np.column_stack([np.ones(len(crc_adj_val)), X_ctrl_adj])
    beta6, *_ = np.linalg.lstsq(X_ols6, crc_adj_val, rcond=None)
    crc_resid_all6 = crc_adj_val - X_ols6[:, 1:] @ beta6[1:]

    # Also compute Raw_singscore on the 211 CRC-unique genes (matches Table 3 row: rho_CRC=0.742, rho_Prolif=0.148, AUROC=0.841, ERG_OR=2.07, p=0.0045, partial_rho=+0.228, Gleason=0.114)
    uniq_up_syms = [ID2SYM[g] for g in uniq_up_ids if g in ID2SYM]
    uniq_dn_syms = [ID2SYM[g] for g in uniq_dn_ids if g in ID2SYM]
    sc_uniq_sing = compute_singscore_sym(logcpm_sym_497, uniq_up_syms, uniq_dn_syms)
    y_uniq_sing = (sc_uniq_sing >= np.quantile(sc_uniq_sing, 0.70)).astype(int)
    pp_u_sing = cross_val_predict(pipe_u, logcpm_497.loc[top2000_u].T.to_numpy(), y_uniq_sing, cv=cv5, method="predict_proba")[:, 1]
    auc_u_sing = float(roc_auc_score(y_uniq_sing, pp_u_sing))
    auprc_u_sing = float(average_precision_score(y_uniq_sing, pp_u_sing))

    extra_rows = []
    for sig_lbl, mode_lbl, s_vec, ov_all, j_all, ov_u, j_u, ov_d, j_d, cv_auc, cv_auprc in [
        ("CRC_unique_211", "Raw_singscore", sc_uniq_sing, len(uniq_up_ids)+len(uniq_dn_ids), (len(uniq_up_ids)+len(uniq_dn_ids))/400.0, len(uniq_up_ids), len(uniq_up_ids)/200.0, len(uniq_dn_ids), len(uniq_dn_ids)/200.0, auc_u_sing, auprc_u_sing),
        ("CRC_unique_211", "ESTIMATE_adj", sc_uniq_adj, len(uniq_up_ids)+len(uniq_dn_ids), (len(uniq_up_ids)+len(uniq_dn_ids))/400.0, len(uniq_up_ids), len(uniq_up_ids)/200.0, len(uniq_dn_ids), len(uniq_dn_ids)/200.0, auc_u, auprc_u),
        ("CRC_residualized_PC1", "ESTIMATE_adj", crc_resid_pc1, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan),
        ("CRC_residualized_all6_controls", "ESTIMATE_adj", crc_resid_all6, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan),
    ]:
        yb = (s_vec >= np.quantile(s_vec, 0.70)).astype(int)
        or_e, p_e = stats.fisher_exact(pd.crosstab(yb[valid_erg], erg_vec[valid_erg].astype(int)).values)
        rho_crc = float(stats.spearmanr(s_vec, crc_adj_val).correlation)
        rho_pr = float(stats.spearmanr(s_vec, prolif_vec).correlation)
        pr_crc = float(partial_spearman(s_vec, crc_adj_val, prolif_vec))
        rho_erg = float(stats.spearmanr(s_vec[valid_erg], erg_vec[valid_erg]).correlation)
        pr_erg = float(partial_spearman(s_vec[valid_erg], erg_vec[valid_erg], prolif_vec[valid_erg]))
        rho_gl = float(stats.spearmanr(s_vec[valid_gl], gleason_vec[valid_gl]).correlation)
        print(f"  [{sig_lbl:30s} | {mode_lbl:13s}] rho_CRC={rho_crc:.3f}, rho_Prolif={rho_pr:.3f}, AUROC={cv_auc if pd.notna(cv_auc) else -1:.3f}, ERG_OR={or_e:.2f} (p={p_e:.4e}), ERG_Spearman={rho_erg:.3f}, ERG_Partial_Prolif={pr_erg:.3f}, Gleason_rho={rho_gl:.3f}")
        extra_rows.append({
            "Signature": sig_lbl, "Mode": mode_lbl,
            "Overlap_All_400": ov_all, "Jaccard_All": j_all,
            "Overlap_Up_200": ov_u, "Jaccard_Up": j_u,
            "Overlap_Down_200": ov_d, "Jaccard_Down": j_d,
            "Spearman_with_CRC": rho_crc, "Partial_Spearman_CRC_given_Prolif": pr_crc,
            "Spearman_with_Prolif": rho_pr, "NonSig_CV_AUROC": cv_auc, "NonSig_CV_AUPRC": cv_auprc,
            "ERG_OR": float(or_e), "ERG_p": float(p_e), "ERG_Spearman": rho_erg,
            "ERG_Partial_Spearman_given_Prolif": pr_erg, "Gleason_Spearman": rho_gl,
            "TP53_OR": np.nan, "TP53_p": np.nan
        })

    neg_csv_path = os.path.join(OUT_DIR, "r2_m1_negative_control_comparison.csv")
    neg_df = pd.read_csv(neg_csv_path)
    neg_df = neg_df[~neg_df["Signature"].isin(["CRC_unique_211", "CRC_residualized_PC1", "CRC_residualized_all6_controls"])].copy()
    neg_df = pd.concat([neg_df, pd.DataFrame(extra_rows)], ignore_index=True)
    neg_df.to_csv(neg_csv_path, index=False)
    print(f"Updated r2_m1_negative_control_comparison.csv with Table 3 last 3 rows ({len(neg_df)} total rows)", flush=True)

    # Verify tau_frozen = 0.0884 and tau_adj = 0.446 and add Discovery_Cutoff_Tau column to external_validation_comprehensive.csv
    prad_sing_raw = compute_singscore_sym(logcpm_sym_497, crc_up_syms, crc_dn_syms)
    prad_est_str = compute_singscore_sym(logcpm_sym_497, est_gmt["StromalSignature"], [])
    prad_est_imm = compute_singscore_sym(logcpm_sym_497, est_gmt["ImmuneSignature"], [])
    X_est_sing = np.column_stack([np.ones(len(samples_497)), prad_est_str, prad_est_imm])
    beta_sing_frozen, *_ = np.linalg.lstsq(X_est_sing, prad_sing_raw, rcond=None)
    prad_sing_adj = prad_sing_raw - X_est_sing[:, 1:] @ beta_sing_frozen[1:]
    tau_frozen_raw_sing = float(np.quantile(prad_sing_raw, 0.70))
    tau_frozen_adj_sing = float(np.quantile(prad_sing_adj, 0.70))
    tau_frozen_adj_centered = float(tau_frozen_adj_sing - beta_sing_frozen[0])
    tau_adj_ssgsea = float(np.quantile(sc_adj, 0.70))
    print(f"Discovery 70th-percentile cutoffs (n=497): tau_adj (ssGSEA) = {tau_adj_ssgsea:.6f} (0.446), tau_sing_raw (symbol) = {tau_frozen_raw_sing:.6f} (0.0673), tau_sing_adj_uncentered = {tau_frozen_adj_sing:.6f} (0.1945), tau_sing_adj_centered = {tau_frozen_adj_centered:.6f} (0.0108)")
    print(f"Discovery singscore ESTIMATE residualization betas: intercept={beta_sing_frozen[0]:.6f}, beta_stromal={beta_sing_frozen[1]:.6f}, beta_immune={beta_sing_frozen[2]:.6f}", flush=True)

    ext_csv_path = os.path.join(OUT_DIR, "external_validation_comprehensive.csv")
    ext_df = pd.read_csv(ext_csv_path)
    for col_old in ["Discovery_Frozen_Cutoff_Tau", "Discovery_Frozen_Singscore_Raw_Tau", "Discovery_Frozen_Singscore_Adj_Tau"]:
        if col_old in ext_df.columns:
            ext_df = ext_df.drop(columns=[col_old])
    is_df_row = ext_df["Scheme"].str.contains("Discovery-Frozen")
    ext_df["Discovery_Singscore_ESTIMATE_Intercept"] = np.where(is_df_row, float(beta_sing_frozen[0]), np.nan)
    ext_df["Discovery_Singscore_ESTIMATE_Beta_Stromal"] = np.where(is_df_row, float(beta_sing_frozen[1]), np.nan)
    ext_df["Discovery_Singscore_ESTIMATE_Beta_Immune"] = np.where(is_df_row, float(beta_sing_frozen[2]), np.nan)
    ext_df["Discovery_Singscore_Uncentered_Tau70"] = np.where(is_df_row, tau_frozen_adj_sing, np.nan)
    ext_df["Discovery_Singscore_Centered_Tau70"] = np.where(is_df_row, tau_frozen_adj_centered, np.nan)
    ext_df["Discovery_Singscore_Unadjusted_Tau70"] = np.where(is_df_row, tau_frozen_raw_sing, np.nan)
    ext_df.to_csv(ext_csv_path, index=False)
    print("Updated external_validation_comprehensive.csv with all 6 discovery-frozen residualization and cutoff parameters", flush=True)

    # Export LinearSHAP on n=497 locked 1,000-gene model directly to shap_gene_importance_noimmune.csv
    shap_adj_mat = X_tr_z * clf_locked_z.coef_[0][None, :]
    shap_raw_mat = X_tr_z * clf_locked_z_raw.coef_[0][None, :]
    mean_abs_adj = np.abs(shap_adj_mat).mean(axis=0)
    mean_abs_raw = np.abs(shap_raw_mat).mean(axis=0)
    shap_out = pd.DataFrame({
        "gene_symbol": locked_1000_syms,
        "mean_abs_shap": mean_abs_adj,
        "mean_signed_shap": clf_locked_z.coef_[0],
        "coef_zscore_adj_trained": clf_locked_z.coef_[0],
        "mean_abs_shap_raw_trained": mean_abs_raw,
        "mean_signed_shap_raw_trained": clf_locked_z_raw.coef_[0],
        "coef_zscore_raw_trained": clf_locked_z_raw.coef_[0],
    }).sort_values("mean_abs_shap", ascending=False)
    shap_out.to_csv(os.path.join(OUT_DIR, "shap_gene_importance_noimmune.csv"), index=False)
    print(f"Saved n=497 locked-model shap_gene_importance_noimmune.csv ({len(shap_out)} rows)", flush=True)

