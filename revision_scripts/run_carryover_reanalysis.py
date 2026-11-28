import os
import re
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, average_precision_score
import gseapy as gp

from run_all_revision_analyses import (
    REC_DIR, EXT_DIR, OUT_DIR, ID2SYM, SYM2ID, is_immune, load_prad_data
)

if __name__ == "__main__":
    print("=== Running Carryover Reanalysis on Deduplicated TCGA-PRAD (n=497) ===", flush=True)
    prad_cnt, prad_clin, dedup_df, pt505_df = load_prad_data()
    samples_497 = dedup_df.index.tolist()
    pids_497 = dedup_df["tcga.gdc_cases.submitter_id"].to_numpy()

    expr_497 = prad_cnt[samples_497].astype(float)
    logcpm_497 = np.log2(expr_497 / expr_497.sum(axis=0) * 1e6 + 1.0)
    expr_sym_497 = expr_497.copy()
    expr_sym_497["gene_symbol"] = [ID2SYM.get(g, g) for g in expr_sym_497.index]
    expr_sym_497 = expr_sym_497.dropna(subset=["gene_symbol"]).groupby("gene_symbol").sum()
    logcpm_sym_497 = np.log2(expr_sym_497 / expr_sym_497.sum(axis=0) * 1e6 + 1.0)

    oof_df = pd.read_csv(os.path.join(OUT_DIR, "prad_497_labels_and_oof_predictions.csv")).set_index("sample").loc[samples_497]
    sc_adj = oof_df["crc_score_adj"].to_numpy()
    sc_raw = oof_df["crc_score_raw"].to_numpy()
    y_adj = oof_df["label_adj"].to_numpy()
    y_raw = oof_df["label_raw"].to_numpy()

    crc_sig = pd.read_csv(os.path.join(OUT_DIR, "crc_meta_signature_400_with_I2.csv"))
    sig_ids = set(crc_sig["gene_id"])
    sig_syms = set(crc_sig["gene_symbol"].dropna())

    # =========================================================================
    # 1. Cohort-level Directional Agreement among 400 CRC Signature Genes
    # =========================================================================
    print("--- 1. Checking Cohort-Level Directional Agreement of 400 CRC Signature Genes ---", flush=True)
    from run_m5_m6_audit import run_crc_de_and_meta_sensitivity
    de_welch, _, _ = run_crc_de_and_meta_sensitivity()
    dir_rows = []
    for _, r in crc_sig.iterrows():
        gid = r["gene_id"]
        gsym = r["gene_symbol"]
        m_lfc = r["meta_logFC"]
        m_sign = 1 if m_lfc > 0 else -1
        c_lfcs = {}
        c_ps = {}
        for c in ["COAD", "READ", "SRP029880"]:
            d_c = de_welch[c]
            sub_c = d_c[d_c["gene_id"] == gid]
            if len(sub_c) > 0:
                c_lfcs[c] = float(sub_c["logFC"].iloc[0])
                c_ps[c] = float(sub_c["P"].iloc[0])
            else:
                c_lfcs[c] = np.nan
                c_ps[c] = np.nan
        valid_lfcs = [v for v in c_lfcs.values() if pd.notna(v)]
        same_sign = all((1 if v > 0 else -1) == m_sign for v in valid_lfcs)
        sig_p05_count = sum(1 for v in c_ps.values() if pd.notna(v) and v < 0.05)
        dir_rows.append({
            "gene_id": gid, "gene_symbol": gsym, "direction": r["direction"], "meta_logFC": m_lfc, "k": int(r["k"]),
            "COAD_logFC": c_lfcs["COAD"], "READ_logFC": c_lfcs["READ"], "GSE50760_logFC": c_lfcs["SRP029880"],
            "COAD_P": c_ps["COAD"], "READ_P": c_ps["READ"], "GSE50760_P": c_ps["SRP029880"],
            "all_tested_cohorts_same_sign": same_sign,
            "cohorts_p_lt_005": sig_p05_count
        })
    dir_df = pd.DataFrame(dir_rows)
    dir_df.to_csv(os.path.join(OUT_DIR, "carryover_1_signature_directional_concordance.csv"), index=False)
    print(f"400 signature genes: k=3 count={(dir_df.k==3).sum()}, k=2 count={(dir_df.k==2).sum()}")
    print(f"100% same sign across all tested cohorts: {dir_df['all_tested_cohorts_same_sign'].sum()}/400 ({100*dir_df['all_tested_cohorts_same_sign'].mean():.1f}%)")
    print("Nominal p<0.05 cohort count distribution:", dir_df["cohorts_p_lt_005"].value_counts().to_dict(), flush=True)

    # =========================================================================
    # 2. Hallmark GSEA on Deduplicated TCGA-PRAD (n=497, Microenvironment-Adjusted & Unadjusted)
    # =========================================================================
    print("\n--- 2. Running Pre-ranked Hallmark GSEA on Deduplicated TCGA-PRAD (n=497) ---", flush=True)
    non_sig_gids = [g for g in logcpm_497.index if g not in sig_ids]
    gsea_list = []
    gmt_hallmark_path = os.path.join(EXT_DIR, "MSigDB_Hallmark_2020.gmt")
    for scheme_lbl, y_vec in [("Microenvironment_adjusted_n497", y_adj), ("Unadjusted_raw_n497", y_raw)]:
        hi = logcpm_497.loc[non_sig_gids, y_vec == 1]
        lo = logcpm_497.loc[non_sig_gids, y_vec == 0]
        t_stat, _ = stats.ttest_ind(hi.T, lo.T, equal_var=False)
        rnk = pd.DataFrame({"gene": [ID2SYM.get(g, g) for g in non_sig_gids], "t": t_stat}).dropna()
        rnk = rnk.groupby("gene", as_index=False)["t"].mean().sort_values("t", ascending=False)
        pre = gp.prerank(rnk=rnk, gene_sets=gmt_hallmark_path, min_size=10, max_size=500,
                         permutation_num=1000, seed=0, outdir=None, no_plot=True)
        res_g = pre.res2d.sort_values("NES", ascending=False).copy()
        res_g.insert(0, "Scheme", scheme_lbl)
        gsea_list.append(res_g)
        print(f"[{scheme_lbl}] Top 6 Positive NES:")
        print(res_g[["Term", "NES", "FDR q-val"]].head(6).to_string(index=False))
        print(f"[{scheme_lbl}] Bottom 5 Negative NES:")
        print(res_g[["Term", "NES", "FDR q-val"]].tail(5).to_string(index=False), flush=True)
    gsea_all_df = pd.concat(gsea_list, ignore_index=True)
    gsea_all_df.to_csv(os.path.join(OUT_DIR, "carryover_2_hallmark_gsea_n497.csv"), index=False)

    # =========================================================================
    # 3. MCP-Counter 9 Cell Types Correlation on Deduplicated TCGA-PRAD (n=497)
    # =========================================================================
    print("\n--- 3. Computing Official MCP-Counter (Becht et al. 2016) Correlations on n=497 ---", flush=True)
    # Official Becht et al. Genome Biology 2016 MCP-counter transcriptomic markers for 9 stromal/immune populations
    MCP_MARKERS = {
        "T cells": ["CD3D", "CD3E", "CD3G", "CD6", "SH2D1A", "TRAT1", "CD28", "ICOS"],
        "CD8 T cells": ["CD8A", "CD8B"],
        "Cytotoxic lymphocytes": ["GZMA", "GZMB", "GZMH", "PRF1", "GNLY", "KLRK1", "KLRB1", "KLRD1", "NKG7"],
        "B lineage": ["CD19", "CD79A", "CD79B", "MS4A1", "BANK1", "BLK", "FCRL5", "PAX5"],
        "NK cells": ["NCR1", "KIR2DL1", "KIR2DL3", "KIR2DL4", "KIR3DL1", "KIR3DL2", "KLRC1", "KLRF1"],
        "Monocytic lineage": ["CD14", "CD163", "CSF1R", "FCGR2A", "MS4A6A", "SIGLEC1", "VSIG4", "AIF1"],
        "Myeloid dendritic cells": ["CD1A", "CD1B", "CD1C", "CD1E", "CCL17", "CCL22", "CLEC10A"],
        "Neutrophils": ["CEACAM8", "CXCR1", "CXCR2", "FCGR3B", "FPR1", "CSF3R", "S100A12"],
        "Endothelial cells": ["CDH5", "CLDN5", "ECSCR", "ERG", "KDR", "MMRN1", "PCDH12", "PECAM1", "ROBO4", "TIE1", "VWF"],
        "Fibroblasts": ["ACTA2", "COL1A1", "COL1A2", "COL3A1", "COL6A1", "COL6A2", "COL6A3", "DCN", "FAP", "LUM", "PDGFRA", "PDGFRB", "TAGLN"]
    }
    # Note: the manuscript lists 9 populations (fibroblasts, endothelial cells, and 7 immune populations: T cells, CD8 T cells, cytotoxic lymphocytes, B-cell lineage, NK cells, monocytic lineage, neutrophils / myeloid DCs)
    mcp_rows = []
    for pop_name, m_genes in MCP_MARKERS.items():
        pres_g = [g for g in m_genes if g in logcpm_sym_497.index]
        pop_score = logcpm_sym_497.loc[pres_g].mean(axis=0).to_numpy()
        r_adj, p_adj = stats.spearmanr(pop_score, sc_adj)
        r_raw, p_raw = stats.spearmanr(pop_score, sc_raw)
        mcp_rows.append({
            "Population": pop_name,
            "Markers_Present": f"{len(pres_g)}/{len(m_genes)}",
            "Marker_List": ";".join(pres_g),
            "Spearman_rho_Microenv_Adj": r_adj,
            "p_val_Microenv_Adj": p_adj,
            "Spearman_rho_Unadjusted_Raw": r_raw,
            "p_val_Unadjusted_Raw": p_raw
        })
    mcp_df = pd.DataFrame(mcp_rows)
    mcp_df.to_csv(os.path.join(OUT_DIR, "carryover_3_mcp_counter_n497.csv"), index=False)
    print(mcp_df.to_string(index=False), flush=True)

    # =========================================================================
    # 4. Proliferation Marker Correlations & Proliferation-Only Classifier AUROC on n=497
    # =========================================================================
    print("\n--- 4. Proliferation Markers & Proliferation-Only Classifier on n=497 ---", flush=True)
    prolif_6 = ["MKI67", "PCNA", "TOP2A", "CCNB1", "BUB1", "CDK1"]
    PROLIF_SETS = {
        "E2F_targets": ['MCM2','MCM3','MCM4','MCM5','MCM6','MCM7','PCNA','CDC6','CDC20','CDK1','CCNE1','TYMS','RRM2','E2F1'],
        "G2M_checkpoint": ['CCNB1','CCNB2','CDK1','CDC20','BUB1','BUB1B','AURKA','AURKB','PLK1','TOP2A','CENPA','CENPE','KIF11'],
        "MYC_targets": ['MYC','NPM1','NCL','ODC1','SRM','EIF4E','PABPC1','RPL3','RPS5','CAD','LDHA'],
    }
    m_all = logcpm_497.mean(axis=1).to_numpy(copy=True)[:, None]
    s_all = logcpm_497.std(axis=1).to_numpy(copy=True)[:, None]
    s_all[s_all == 0] = np.nan
    Z_497 = pd.DataFrame((logcpm_497.to_numpy() - m_all) / s_all, index=logcpm_497.index, columns=samples_497)

    prolif_rows = []
    rhos_adj_6, rhos_raw_6 = [], []
    for g in prolif_6:
        gid = SYM2ID.get(g)
        if gid in logcpm_497.index:
            v_g = logcpm_497.loc[gid].to_numpy()
            ra, pa = stats.spearmanr(v_g, sc_adj)
            rr, pr = stats.spearmanr(v_g, sc_raw)
            rhos_adj_6.append(ra); rhos_raw_6.append(rr)
            prolif_rows.append({"Feature": f"Marker: {g}", "Spearman_Microenv_Adj": ra, "p_Microenv_Adj": pa, "Spearman_Unadjusted_Raw": rr, "p_Unadjusted_Raw": pr})

    prolif_rows.append({"Feature": "Mean across 6 canonical markers", "Spearman_Microenv_Adj": float(np.mean(rhos_adj_6)), "p_Microenv_Adj": np.nan, "Spearman_Unadjusted_Raw": float(np.mean(rhos_raw_6)), "p_Unadjusted_Raw": np.nan})

    set_scores = {}
    for sname, sgenes in PROLIF_SETS.items():
        gids = [SYM2ID[g] for g in sgenes if g in SYM2ID and SYM2ID[g] in Z_497.index]
        sv = Z_497.loc[gids].mean(axis=0).to_numpy()
        set_scores[sname] = sv
        ra, pa = stats.spearmanr(sv, sc_adj)
        rr, pr = stats.spearmanr(sv, sc_raw)
        prolif_rows.append({"Feature": f"Signature: {sname}", "Spearman_Microenv_Adj": ra, "p_Microenv_Adj": pa, "Spearman_Unadjusted_Raw": rr, "p_Unadjusted_Raw": pr})

    comb_sv = np.mean(list(set_scores.values()), axis=0)
    ra, pa = stats.spearmanr(comb_sv, sc_adj)
    rr, pr = stats.spearmanr(comb_sv, sc_raw)
    prolif_rows.append({"Feature": "Signature: Combined proliferation", "Spearman_Microenv_Adj": ra, "p_Microenv_Adj": pa, "Spearman_Unadjusted_Raw": rr, "p_Unadjusted_Raw": pr})

    # Proliferation-only 3-signature logistic regression classifier (5-fold CV)
    Xp = np.column_stack([set_scores["E2F_targets"], set_scores["G2M_checkpoint"], set_scores["MYC_targets"]])
    cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    pp_adj = cross_val_predict(LogisticRegression(max_iter=1000), Xp, y_adj, cv=cv5, method="predict_proba")[:, 1]
    pp_raw = cross_val_predict(LogisticRegression(max_iter=1000), Xp, y_raw, cv=cv5, method="predict_proba")[:, 1]
    auc_p_adj = float(roc_auc_score(y_adj, pp_adj))
    auc_p_raw = float(roc_auc_score(y_raw, pp_raw))
    prolif_rows.append({"Feature": "Proliferation-only classifier 5-fold AUROC", "Spearman_Microenv_Adj": auc_p_adj, "p_Microenv_Adj": np.nan, "Spearman_Unadjusted_Raw": auc_p_raw, "p_Unadjusted_Raw": np.nan})

    prolif_df = pd.DataFrame(prolif_rows)
    prolif_df.to_csv(os.path.join(OUT_DIR, "carryover_4_proliferation_benchmarks_n497.csv"), index=False)
    print(prolif_df.to_string(index=False), flush=True)

    # =========================================================================
    # 5. 8-Class TCGA Molecular Subtype Proportions & ERG-Negative Classifier on n=497
    # =========================================================================
    print("\n--- 5. 8-Class TCGA Subtype Breakdown & ERG-Negative Classifier on n=497 ---", flush=True)
    cbio_dir = os.path.join(EXT_DIR, "tcga_cbio")
    pat_pub = pd.read_csv(os.path.join(cbio_dir, "prad_tcga_pub_clinical_patient.csv"), index_col=0)
    sub_map = pat_pub["SUBTYPE"].to_dict() if "SUBTYPE" in pat_pub.columns else {}
    erg_map = pat_pub["ERG_STATUS"].to_dict() if "ERG_STATUS" in pat_pub.columns else {}

    sub_df = pd.DataFrame({
        "sample": samples_497,
        "pid": pids_497,
        "subtype": [sub_map.get(p, np.nan) for p in pids_497],
        "erg_status": [str(erg_map.get(p, "")).lower() for p in pids_497],
        "y_adj": y_adj,
        "y_raw": y_raw,
        "sc_adj": sc_adj,
        "sc_raw": sc_raw
    })

    sub_valid = sub_df.dropna(subset=["subtype"]).copy()
    sub_rows = []
    for st_val, grp in sub_valid.groupby("subtype"):
        n_tot = len(grp)
        n_hi_adj = int(grp["y_adj"].sum())
        n_hi_raw = int(grp["y_raw"].sum())
        sub_rows.append({
            "TCGA_Subtype": st_val,
            "Total_n": n_tot,
            "High_n_Microenv_Adj": n_hi_adj,
            "High_pct_Microenv_Adj": round(100.0 * n_hi_adj / n_tot, 1),
            "High_n_Unadjusted_Raw": n_hi_raw,
            "High_pct_Unadjusted_Raw": round(100.0 * n_hi_raw / n_tot, 1)
        })
    sub_tab = pd.DataFrame(sub_rows).sort_values("High_pct_Microenv_Adj", ascending=False)
    sub_tab.to_csv(os.path.join(OUT_DIR, "carryover_5_tcga_8class_subtype_breakdown_n497.csv"), index=False)
    print(sub_tab.to_string(index=False), flush=True)

    # ERG-negative tumors classifier (n=185 deduplicated patients vs n=189 in all 505 samples)
    keep_min = (expr_497 >= 10).sum(axis=1) >= max(2, int(0.1 * expr_497.shape[1]))
    no_imm = pd.Series([not is_immune(ID2SYM.get(g, "")) for g in expr_497.index], index=expr_497.index)
    feat_pool = logcpm_497.index[keep_min & no_imm & (~logcpm_497.index.isin(sig_ids))]
    top2000 = logcpm_497.loc[feat_pool].var(axis=1).sort_values(ascending=False).index[:2000].tolist()

    erg_neg_df = sub_df[sub_df["erg_status"] == "none"].copy()
    X_en = logcpm_497.loc[top2000, erg_neg_df["sample"]].T.to_numpy()
    pipe_en = Pipeline([("sel", SelectKBest(f_classif, k=1000)), ("sc", StandardScaler()), ("lr", LogisticRegression(C=0.05, solver="liblinear", max_iter=1000))])

    pp_en_adj = cross_val_predict(pipe_en, X_en, erg_neg_df["y_adj"].to_numpy(), cv=cv5, method="predict_proba")[:, 1]
    pp_en_raw = cross_val_predict(pipe_en, X_en, erg_neg_df["y_raw"].to_numpy(), cv=cv5, method="predict_proba")[:, 1]
    auc_en_adj = float(roc_auc_score(erg_neg_df["y_adj"], pp_en_adj))
    auc_en_raw = float(roc_auc_score(erg_neg_df["y_raw"], pp_en_raw))
    print(f"ERG-negative deduplicated patients: n={len(erg_neg_df)} ( fusion+ n={(sub_df['erg_status']=='fusion').sum()}, total ERG-known n={len(sub_df[sub_df['erg_status'].isin(['fusion','none'])])} )")
    print(f"  ERG-negative 5-fold AUROC (Microenv-adjusted label, high={erg_neg_df['y_adj'].sum()}/{len(erg_neg_df)}): {auc_en_adj:.3f}")
    print(f"  ERG-negative 5-fold AUROC (Unadjusted raw label, high={erg_neg_df['y_raw'].sum()}/{len(erg_neg_df)}): {auc_en_raw:.3f}", flush=True)

    # Also threshold sensitivity & signature-size / feature-count robustness on n=497
    rob_rows = [
        {"Analysis": "ERG-negative tumors 5-fold AUROC", "N": len(erg_neg_df), "Metric_Microenv_Adj": auc_en_adj, "Metric_Unadjusted_Raw": auc_en_raw},
    ]
    X_full2000 = logcpm_497.loc[top2000].T.to_numpy()
    for q_val, q_lbl in [(0.50, "Threshold: Median (50th pct)"), (2.0/3.0, "Threshold: Upper tertile (66.7th pct)"), (0.70, "Threshold: Primary (70th pct)"), (0.75, "Threshold: Upper quartile (75th pct)")]:
        ya_q = (sc_adj >= np.quantile(sc_adj, q_val)).astype(int)
        yr_q = (sc_raw >= np.quantile(sc_raw, q_val)).astype(int)
        pa_q = cross_val_predict(pipe_en, X_full2000, ya_q, cv=cv5, method="predict_proba")[:, 1]
        pr_q = cross_val_predict(pipe_en, X_full2000, yr_q, cv=cv5, method="predict_proba")[:, 1]
        rob_rows.append({"Analysis": q_lbl, "N": int(ya_q.sum()), "Metric_Microenv_Adj": float(roc_auc_score(ya_q, pa_q)), "Metric_Unadjusted_Raw": float(roc_auc_score(yr_q, pr_q))})

    for k_f in [2000, 5000]:
        top_k = logcpm_497.loc[feat_pool].var(axis=1).sort_values(ascending=False).index[:k_f].tolist()
        X_k = logcpm_497.loc[top_k].T.to_numpy()
        pa_k = cross_val_predict(pipe_en, X_k, y_adj, cv=cv5, method="predict_proba")[:, 1]
        pr_k = cross_val_predict(pipe_en, X_k, y_raw, cv=cv5, method="predict_proba")[:, 1]
        rob_rows.append({"Analysis": f"Feature count: Top {k_f} variance genes AUROC", "N": 497, "Metric_Microenv_Adj": float(roc_auc_score(y_adj, pa_k)), "Metric_Unadjusted_Raw": float(roc_auc_score(y_raw, pr_k))})

    full_de = pd.read_csv(os.path.join(OUT_DIR, "crc_meta_DE_full_with_I2.csv"))
    sig_de = full_de[full_de["FDR"] < 0.05].copy()
    for n_half in [50, 125, 200, 250]:
        u_n = [g for g in sig_de.sort_values("meta_logFC", ascending=False).head(n_half)["gene_id"] if g in Z_497.index]
        d_n = [g for g in sig_de.sort_values("meta_logFC", ascending=True).head(n_half)["gene_id"] if g in Z_497.index]
        sc_n = (Z_497.loc[u_n].mean(axis=0) - Z_497.loc[d_n].mean(axis=0)).to_numpy()
        rob_rows.append({"Analysis": f"Signature size: {2*n_half} genes ({n_half} up/{n_half} down) Spearman rho", "N": 497,
                         "Metric_Microenv_Adj": float(stats.spearmanr(sc_n, sc_adj).correlation),
                         "Metric_Unadjusted_Raw": float(stats.spearmanr(sc_n, sc_raw).correlation)})

    rob_df = pd.DataFrame(rob_rows)
    rob_df.to_csv(os.path.join(OUT_DIR, "carryover_6_robustness_and_erg_negative_n497.csv"), index=False)
    print(rob_df.to_string(index=False), flush=True)

    # =========================================================================
    # 6. Export Locked 1,000-Gene Classifier Coefficients & Discovery Z-Score Parameters
    # =========================================================================
    print("\n--- 6. Exporting Locked 1,000-Gene Model Coefficients on n=497 ---", flush=True)
    X_top2000_df = logcpm_497.loc[top2000].T
    w_rows = []
    for scheme_lbl, y_vec in [("Microenvironment_adjusted_n497", y_adj), ("Unadjusted_raw_n497", y_raw)]:
        sel = SelectKBest(f_classif, k=1000).fit(X_top2000_df.to_numpy(), y_vec)
        sel_gids = [top2000[i] for i in sel.get_support(indices=True)]
        X_sel = X_top2000_df[sel_gids].to_numpy()
        sc_fit = StandardScaler().fit(X_sel)
        lr_fit = LogisticRegression(C=0.05, solver="liblinear", max_iter=1000).fit(sc_fit.transform(X_sel), y_vec)
        w_rows.append({
            "Scheme": scheme_lbl,
            "gene_id": "INTERCEPT",
            "gene_symbol": "INTERCEPT",
            "coef_standardized": float(lr_fit.intercept_[0]),
            "discovery_mean_log2cpm": 0.0,
            "discovery_sd_log2cpm": 1.0,
            "anova_F": np.nan
        })
        f_scores = sel.scores_[sel.get_support(indices=True)]
        for gid, coef_val, m_val, sd_val, f_val in zip(sel_gids, lr_fit.coef_[0], sc_fit.mean_, sc_fit.scale_, f_scores):
            w_rows.append({
                "Scheme": scheme_lbl,
                "gene_id": gid,
                "gene_symbol": ID2SYM.get(gid, gid),
                "coef_standardized": float(coef_val),
                "discovery_mean_log2cpm": float(m_val),
                "discovery_sd_log2cpm": float(sd_val),
                "anova_F": float(f_val)
            })
    w_df = pd.DataFrame(w_rows)
    w_df.to_csv(os.path.join(OUT_DIR, "locked_classifier_1000_genes_weights.csv"), index=False)
    print(f"Saved locked_classifier_1000_genes_weights.csv ({len(w_df)} rows)", flush=True)

