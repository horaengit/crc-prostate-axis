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

_HERE = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.abspath(os.path.join(_HERE, "..", "..")) if os.path.basename(_HERE) == "revision_scripts" else _HERE
REC_DIR = os.path.join(BASE_DIR, "data", "recount3")
EXT_DIR = os.path.join(BASE_DIR, "data", "external")
OUT_DIR = os.path.join(BASE_DIR, "revision_results")
os.makedirs(OUT_DIR, exist_ok=True)

ANN = pd.read_csv(os.path.join(REC_DIR, "g026_gene_map.csv")).set_index("gene_id")
ID2SYM = ANN["gene_symbol"].to_dict()
SYM2ID = {}
for g, s in ID2SYM.items():
    if isinstance(s, str) and s not in SYM2ID:
        SYM2ID[s] = g

IMMUNE_RE = re.compile(r'^(IGH|IGK|IGL|HLA-)|^JCHAIN$|^IGLL', re.I)
def is_immune(sym):
    return isinstance(sym, str) and bool(IMMUNE_RE.match(sym))

def load_recount3_scaled(project, source="tcga"):
    proj_dir = os.path.join(REC_DIR, project)
    clin = pd.read_csv(os.path.join(proj_dir, f"{project}_clinical.csv"), index_col=0, low_memory=False)
    gene_gz = os.path.join(proj_dir, f"{source}.gene_sums.{project}.G026.gz")
    raw = pd.read_csv(gene_gz, sep="\t", compression="gzip", skiprows=2, low_memory=False)
    raw = raw.set_index(raw.columns[0])
    common = [s for s in clin.index if s in raw.columns]
    clin = clin.loc[common]
    raw = raw[common]
    auc = clin["recount_qc.bc_auc.all_reads_all_bases"].astype(float).values
    sf = 4e7 / auc
    scaled = np.rint(raw.values.astype(float) * sf[None, :])
    df_counts = pd.DataFrame(scaled, index=raw.index, columns=common)
    return df_counts, clin

def bh_fdr(pv):
    pv = np.asarray(pv, float)
    n = len(pv)
    order = np.argsort(pv)
    ranked = pv[order] * n / (np.arange(n) + 1)
    fdr_sorted = np.minimum.accumulate(ranked[::-1])[::-1]
    fdr = np.empty(n)
    fdr[order] = np.clip(fdr_sorted, 0, 1)
    return fdr

def derive_tcga_signature(code, n_top=200):
    cnt, clin = load_recount3_scaled(code, "tcga")
    st = clin["tcga.gdc_cases.samples.sample_type"].astype(str)
    lab = np.where(st == "Primary Tumor", "Tumor", np.where(st == "Solid Tissue Normal", "Normal", "Other"))
    pids = clin["tcga.gdc_cases.submitter_id"].astype(str).values
    mask = np.isin(lab, ["Tumor", "Normal"])
    samples = clin.index[mask]
    y = lab[mask]
    p_sub = pids[mask]
    expr = cnt[samples].values.astype(float)

    t_pids = set(p_sub[y == "Tumor"])
    n_pids = set(p_sub[y == "Normal"])
    paired_n = len(t_pids & n_pids)

    min_s = max(2, int(0.1 * len(samples)))
    keep = (expr >= 10).sum(axis=1) >= min_s
    expr = expr[keep]
    gid = cnt.index[keep]

    libsize = expr.sum(axis=0)
    logcpm = np.log2(expr / libsize * 1e6 + 1.0)
    t_idx = (y == "Tumor"); n_idx = (y == "Normal")
    Xt = logcpm[:, t_idx]; Xn = logcpm[:, n_idx]
    lfc = Xt.mean(axis=1) - Xn.mean(axis=1)
    tstat, pval = stats.ttest_ind(Xt, Xn, axis=1, equal_var=False)
    with np.errstate(divide="ignore", invalid="ignore"):
        se = np.abs(lfc / tstat)
    se = np.where(np.isfinite(se) & (se > 0), se, np.nan)

    df = pd.DataFrame({
        "gene_id": gid,
        "gene_symbol": [ID2SYM.get(g, g) for g in gid],
        "logFC": lfc,
        "SE": se,
        "P": pval
    }).dropna(subset=["SE"])
    df["FDR"] = bh_fdr(df["P"].values)

    sig_set = df[df["FDR"] < 0.05].copy()
    up = sig_set[sig_set.logFC > 0].sort_values("logFC", ascending=False).head(n_top).copy()
    up["direction"] = "up"
    dn = sig_set[sig_set.logFC < 0].sort_values("logFC", ascending=True).head(n_top).copy()
    dn["direction"] = "down"
    sig400 = pd.concat([up, dn], ignore_index=True)

    meta_info = {
        "Cohort": code,
        "Tumors": int(t_idx.sum()),
        "Normals": int(n_idx.sum()),
        "Unique_Patients": len(set(p_sub)),
        "Matched_Pairs": paired_n,
        "Genes_Tested": len(df),
        "FDR_005_Genes": len(sig_set)
    }
    return sig400, df, meta_info

def load_estimate_genesets():
    est_f = os.path.join(EXT_DIR, "SI_geneset.gmt")
    gmt = {}
    with open(est_f, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 3:
                gmt[parts[0]] = [g for g in parts[2:] if g]
    return gmt

def compute_ssgsea_up_down(logcpm_sym, gene_sets_dict):
    """
    Runs gseapy.ssgsea on a symbol x sample matrix for multiple signatures simultaneously!
    """
    ss = gp.ssgsea(data=logcpm_sym, gene_sets=gene_sets_dict, outdir=None,
                   sample_norm_method="rank", no_plot=True, threads=4)
    nes = ss.res2d.pivot(index="Term", columns="Name", values="NES").astype(float)
    nes = nes[logcpm_sym.columns]
    return nes

def compute_singscore_up_down(logcpm_sym, up_syms, dn_syms):
    """
    Within-sample rank-based directional score (Foroutan et al. 2018 singscore).
    Strictly single-sample independent (does not depend on any cohort distribution).
    """
    # Rank genes within each sample from 1 to G
    ranks = logcpm_sym.rank(axis=0, method="average", ascending=True)
    G = len(logcpm_sym)
    u = [s for s in up_syms if s in ranks.index]
    d = [s for s in dn_syms if s in ranks.index]
    # Up score: normalized mean ascending rank centered at 0.5 -> (mean_rank / G - 0.5)
    s_up = (ranks.loc[u].mean(axis=0) / G) - 0.5 if len(u) > 0 else 0.0
    # Down score: normalized mean descending rank centered at 0.5 -> (0.5 - mean_rank / G)
    s_dn = 0.5 - (ranks.loc[d].mean(axis=0) / G) if len(d) > 0 else 0.0
    return (s_up + s_dn).values

def compute_zscore_up_down(logcpm_gid, up_ids, dn_ids):
    m = logcpm_gid.mean(axis=1).to_numpy(copy=True)[:, None]
    s = logcpm_gid.std(axis=1).to_numpy(copy=True)[:, None]
    s[s == 0] = np.nan
    Z = pd.DataFrame((logcpm_gid.to_numpy() - m) / s, index=logcpm_gid.index, columns=logcpm_gid.columns)
    u = [g for g in up_ids if g in Z.index]
    d = [g for g in dn_ids if g in Z.index]
    sc = (Z.loc[u].mean(axis=0, skipna=True) - Z.loc[d].mean(axis=0, skipna=True)).to_numpy() if (len(u) > 0 or len(d) > 0) else np.zeros(logcpm_gid.shape[1])
    return sc, Z

def fast_cv_auroc(X, y, n_splits=5, seed=0):
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    pipe = Pipeline([
        ("sel", SelectKBest(f_classif, k=min(1000, X.shape[1]))),
        ("sc", StandardScaler()),
        ("lr", LogisticRegression(penalty="l2", solver="liblinear", C=0.05, max_iter=1000))
    ])
    pp = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]
    return roc_auc_score(y, pp), average_precision_score(y, pp), pp

if __name__ == "__main__":
    print("=== Loading TCGA-PRAD & Deduplicated Patients ===", flush=True)
    prad_cnt, prad_clin = load_recount3_scaled("PRAD", "tcga")
    dedup_df = pd.read_csv(os.path.join(OUT_DIR, "prad_497_dedup_patients.csv"), index_col=0)
    pt505_df = pd.read_csv(os.path.join(OUT_DIR, "prad_505_sample_audit.csv"), index_col=0)

    # Use deduplicated 497 patients as primary discovery cohort (and verify 505 as sensitivity)
    samples_497 = dedup_df.index.tolist()
    pids_497 = dedup_df["tcga.gdc_cases.submitter_id"].values

    # Gene-symbol level logCPM for ssGSEA (same as Notebook 05)
    expr_sym = prad_cnt[samples_497].copy()
    expr_sym["gene_symbol"] = [ID2SYM.get(g, g) for g in expr_sym.index]
    expr_sym = expr_sym.dropna(subset=["gene_symbol"]).groupby("gene_symbol").sum()
    logcpm_sym = np.log2(expr_sym / expr_sym.sum(axis=0) * 1e6 + 1.0)

    # Gene-ID level logCPM for ML classifier (same as Notebook 06/07)
    expr_gid = prad_cnt[samples_497].astype(float)
    logcpm_gid = np.log2(expr_gid / expr_gid.sum(axis=0) * 1e6 + 1.0)

    # Load CRC primary signature & limma-voom signature
    crc_sig = pd.read_csv(os.path.join(OUT_DIR, "crc_meta_signature_400_with_I2.csv"))
    # Also build limma-voom signature from run_m5_m6_audit
    from run_m5_m6_audit import run_crc_de_and_meta_sensitivity, meta_analyze
    _, de_voom, _ = run_crc_de_and_meta_sensitivity()
    _, voom_sig = meta_analyze(de_voom, "DL")
    voom_sig.to_csv(os.path.join(OUT_DIR, "crc_limma_voom_signature_400.csv"), index=False)

    # Derive negative-control epithelial signatures: STAD, LUAD, BRCA, THCA, KIRC, BLCA
    neg_cancers = ["STAD", "LUAD", "BRCA", "THCA", "KIRC", "BLCA"]
    sigs = {"CRC": crc_sig, "CRC_voom": voom_sig}
    meta_rows = [{
        "Cohort": "CRC (COAD+READ+GSE50760)",
        "Tumors": 687,
        "Normals": 69,
        "Unique_Patients": 643,
        "Matched_Pairs": 68,
        "Genes_Tested": 27189,
        "FDR_005_Genes": 19177
    }]
    for code in neg_cancers:
        s_df, full_df, m_info = derive_tcga_signature(code, n_top=200)
        sigs[code] = s_df
        meta_rows.append(m_info)
        s_df.to_csv(os.path.join(OUT_DIR, f"sig400_{code}.csv"), index=False)
        print(f"Derived {code} 400-gene signature: T={m_info['Tumors']}, N={m_info['Normals']}, pairs={m_info['Matched_Pairs']}, FDR<0.05={m_info['FDR_005_Genes']}", flush=True)

    pd.DataFrame(meta_rows).to_csv(os.path.join(OUT_DIR, "negative_control_cohorts_summary.csv"), index=False)

    # Prepare gene sets for batch ssGSEA in PRAD (all signatures + ESTIMATE)
    est_gmt = load_estimate_genesets()
    all_gs = dict(est_gmt)
    for name, s_df in sigs.items():
        all_gs[f"{name}_up"] = s_df[s_df.direction == "up"]["gene_symbol"].dropna().unique().tolist()
        all_gs[f"{name}_down"] = s_df[s_df.direction == "down"]["gene_symbol"].dropna().unique().tolist()

    print("Running batch ssGSEA on TCGA-PRAD (n=497 deduplicated patients)...", flush=True)
    nes_all = compute_ssgsea_up_down(logcpm_sym, all_gs)

    # ESTIMATE design matrix
    est_terms = sorted(est_gmt.keys())
    X_est = np.column_stack([np.ones(len(samples_497))] + [nes_all.loc[t].values for t in est_terms])

    # Load clinical/molecular variables for PRAD (ERG, Gleason, TP53, SPOP, Proliferation)
    cbio_dir = os.path.join(EXT_DIR, "tcga_cbio")
    pat_pub = pd.read_csv(os.path.join(cbio_dir, "prad_tcga_pub_clinical_patient.csv"), index_col=0)
    pat_pan = pd.read_csv(os.path.join(cbio_dir, "prad_tcga_pan_can_atlas_2018_clinical_patient.csv"), index_col=0)
    mut_pub = pd.read_csv(os.path.join(cbio_dir, "prad_tcga_pub_mutations.csv"))
    mut_pan = pd.read_csv(os.path.join(cbio_dir, "prad_tcga_pan_can_atlas_2018_mutations.csv"))

    # Proliferation combined score
    PROLIF = {
        "E2F_targets": ['MCM2','MCM3','MCM4','MCM5','MCM6','MCM7','PCNA','CDC6','CDC20','CDK1','CCNE1','TYMS','RRM2','E2F1'],
        "G2M_checkpoint": ['CCNB1','CCNB2','CDK1','CDC20','BUB1','BUB1B','AURKA','AURKB','PLK1','TOP2A','CENPA','CENPE','KIF11'],
        "MYC_targets": ['MYC','NPM1','NCL','ODC1','SRM','EIF4E','PABPC1','RPL3','RPS5','CAD','LDHA'],
    }
    _, Z_gid = compute_zscore_up_down(logcpm_gid, [], [])
    prolif_scores = []
    for pname, pgenes in PROLIF.items():
        gids = [SYM2ID[g] for g in pgenes if g in SYM2ID and SYM2ID[g] in Z_gid.index]
        prolif_scores.append(Z_gid.loc[gids].mean(axis=0).values)
    prolif_comb = np.mean(prolif_scores, axis=0)

    # Map ERG, Gleason, TP53, SPOP to pids_497
    erg_map = pat_pub["ERG_STATUS"].to_dict() if "ERG_STATUS" in pat_pub.columns else {}
    erg_vec = np.array([1 if str(erg_map.get(p, "")).lower() == "fusion" else (0 if str(erg_map.get(p, "")).lower() == "none" else np.nan) for p in pids_497])

    # Gleason from recount3 clinical or cBioPortal
    gleason_col = [c for c in prad_clin.columns if "gleason" in c.lower()]
    print("Gleason columns in recount3:", gleason_col, flush=True)
    # Check prad_tcga_pub sample/patient clinical for gleason
    samp_pub = pd.read_csv(os.path.join(cbio_dir, "prad_tcga_pub_clinical_sample.csv"), index_col=0)
    samp_pan = pd.read_csv(os.path.join(cbio_dir, "prad_tcga_pan_can_atlas_2018_clinical_sample.csv"), index_col=0)
    gleason_map = {}
    for df_c in [pat_pub, samp_pub, pat_pan, samp_pan]:
        for col in df_c.columns:
            if "gleason" in col.lower():
                for idx_k, val in df_c[col].dropna().items():
                    pid_k = str(idx_k)[:12]
                    try:
                        g_num = float(re.search(r'(\d+)', str(val)).group(1))
                        if 6 <= g_num <= 10:
                            gleason_map[pid_k] = g_num
                    except Exception:
                        pass
    # Also check recount3 cgc/xml gleason columns
    for col in gleason_col:
        for s_id, val in prad_clin.loc[samples_497, col].dropna().items():
            pid_k = prad_clin.loc[s_id, "tcga.gdc_cases.submitter_id"]
            try:
                g_num = float(val)
                if 6 <= g_num <= 10 and pid_k not in gleason_map:
                    gleason_map[pid_k] = g_num
            except Exception:
                pass
    gleason_vec = np.array([gleason_map.get(p, np.nan) for p in pids_497])

    tp53_pids = set(mut_pub[mut_pub.gene_symbol == "TP53"]["patientId"].astype(str).str[:12]) | set(mut_pan[mut_pan.gene_symbol == "TP53"]["patientId"].astype(str).str[:12])
    spop_pids = set(mut_pub[mut_pub.gene_symbol == "SPOP"]["patientId"].astype(str).str[:12]) | set(mut_pan[mut_pan.gene_symbol == "SPOP"]["patientId"].astype(str).str[:12])

    # Evaluate each signature (CRC, CRC_voom, and 6 negative control cancers)
    crc_up_set = set(crc_sig[crc_sig.direction == "up"]["gene_id"])
    crc_dn_set = set(crc_sig[crc_sig.direction == "down"]["gene_id"])
    crc_all_set = crc_up_set | crc_dn_set

    scores_raw_df = pd.DataFrame(index=samples_497)
    scores_adj_df = pd.DataFrame(index=samples_497)
    scores_sing_df = pd.DataFrame(index=samples_497)
    scores_z_df = pd.DataFrame(index=samples_497)

    for name, s_df in sigs.items():
        raw_sc = (nes_all.loc[f"{name}_up"] - nes_all.loc[f"{name}_down"]).values
        beta, *_ = np.linalg.lstsq(X_est, raw_sc, rcond=None)
        adj_sc = raw_sc - X_est[:, 1:] @ beta[1:]
        scores_raw_df[name] = raw_sc
        scores_adj_df[name] = adj_sc

        u_sym = s_df[s_df.direction == "up"]["gene_symbol"].dropna().unique().tolist()
        d_sym = s_df[s_df.direction == "down"]["gene_symbol"].dropna().unique().tolist()
        scores_sing_df[name] = compute_singscore_up_down(logcpm_sym, u_sym, d_sym)

        u_id = s_df[s_df.direction == "up"]["gene_id"].tolist()
        d_id = s_df[s_df.direction == "down"]["gene_id"].tolist()
        z_sc, _ = compute_zscore_up_down(logcpm_gid, u_id, d_id)
        scores_z_df[name] = z_sc

    # Compare CRC raw vs ESTIMATE-adjusted vs singscore vs z-score
    print("\n--- CRC Score Variants Correlation in TCGA-PRAD (n=497) ---")
    print("CRC raw vs ESTIMATE-adj Spearman:", stats.spearmanr(scores_raw_df["CRC"], scores_adj_df["CRC"]).correlation)
    print("CRC raw vs singscore Spearman:", stats.spearmanr(scores_raw_df["CRC"], scores_sing_df["CRC"]).correlation)
    print("CRC raw vs z-score Spearman:", stats.spearmanr(scores_raw_df["CRC"], scores_z_df["CRC"]).correlation)
    print("CRC Welch vs limma-voom (raw ssGSEA) Spearman:", stats.spearmanr(scores_raw_df["CRC"], scores_raw_df["CRC_voom"]).correlation)
    print("CRC Welch vs limma-voom (ESTIMATE-adj) Spearman:", stats.spearmanr(scores_adj_df["CRC"], scores_adj_df["CRC_voom"]).correlation)

    # Evaluate negative-control signatures table
    keep_min = (expr_gid >= 10).sum(axis=1) >= max(2, int(0.1 * expr_gid.shape[1]))
    no_imm = pd.Series([not is_immune(ID2SYM.get(g, "")) for g in expr_gid.index], index=expr_gid.index)

    neg_comp_rows = []
    for name, s_df in sigs.items():
        u_set = set(s_df[s_df.direction == "up"]["gene_id"])
        d_set = set(s_df[s_df.direction == "down"]["gene_id"])
        a_set = u_set | d_set

        jacc_all = len(crc_all_set & a_set) / len(crc_all_set | a_set)
        jacc_up = len(crc_up_set & u_set) / len(crc_up_set | u_set)
        jacc_dn = len(crc_dn_set & d_set) / len(crc_dn_set | d_set)

        for mode, sc_df in [("ESTIMATE_adj", scores_adj_df), ("Raw_ssGSEA", scores_raw_df)]:
            sc = sc_df[name].values
            crc_ref = sc_df["CRC"].values
            rho_crc = stats.spearmanr(sc, crc_ref).correlation
            rho_prolif = stats.spearmanr(sc, prolif_comb).correlation

            # Partial correlation with CRC controlling for proliferation
            bx = np.polyfit(prolif_comb, sc, 1); rx = sc - np.polyval(bx, prolif_comb)
            by = np.polyfit(prolif_comb, crc_ref, 1); ry = crc_ref - np.polyval(by, prolif_comb)
            part_rho_crc = stats.spearmanr(rx, ry).correlation

            thr = np.quantile(sc, 0.70)
            y_bin = (sc >= thr).astype(int)

            # Leakage-free non-signature AUROC
            feat_mask = keep_min & no_imm & (~logcpm_gid.index.isin(a_set))
            top2000 = logcpm_gid.loc[feat_mask].var(axis=1).sort_values(ascending=False).index[:2000]
            X_mat = logcpm_gid.loc[top2000].T.values
            auroc, auprc, _ = fast_cv_auroc(X_mat, y_bin)

            # ERG association
            valid_erg = ~np.isnan(erg_vec)
            ct_erg = pd.crosstab(y_bin[valid_erg], erg_vec[valid_erg].astype(int))
            or_erg, p_erg = stats.fisher_exact(ct_erg.values) if ct_erg.shape == (2, 2) else (np.nan, np.nan)
            rho_erg = stats.spearmanr(sc[valid_erg], erg_vec[valid_erg]).correlation
            # Proliferation-adjusted ERG association
            be = np.polyfit(prolif_comb[valid_erg], erg_vec[valid_erg], 1)
            re_erg = erg_vec[valid_erg] - np.polyval(be, prolif_comb[valid_erg])
            part_rho_erg = stats.spearmanr(rx[valid_erg], re_erg).correlation

            # Gleason association
            valid_gl = ~np.isnan(gleason_vec)
            rho_gl = stats.spearmanr(sc[valid_gl], gleason_vec[valid_gl]).correlation if valid_gl.sum() > 10 else np.nan

            # TP53 association
            tp53_vec = np.array([1 if p in tp53_pids else 0 for p in pids_497])
            ct_tp53 = pd.crosstab(y_bin, tp53_vec)
            or_tp53, p_tp53 = stats.fisher_exact(ct_tp53.values) if ct_tp53.shape == (2, 2) else (np.nan, np.nan)

            neg_comp_rows.append({
                "Signature": name,
                "Mode": mode,
                "Overlap_All_400": len(crc_all_set & a_set),
                "Jaccard_All": jacc_all,
                "Overlap_Up_200": len(crc_up_set & u_set),
                "Jaccard_Up": jacc_up,
                "Overlap_Down_200": len(crc_dn_set & d_set),
                "Jaccard_Down": jacc_dn,
                "Spearman_with_CRC": rho_crc,
                "Partial_Spearman_CRC_given_Prolif": part_rho_crc,
                "Spearman_with_Prolif": rho_prolif,
                "NonSig_CV_AUROC": auroc,
                "NonSig_CV_AUPRC": auprc,
                "ERG_OR": or_erg,
                "ERG_p": p_erg,
                "ERG_Spearman": rho_erg,
                "ERG_Partial_Spearman_given_Prolif": part_rho_erg,
                "Gleason_Spearman": rho_gl,
                "TP53_OR": or_tp53,
                "TP53_p": p_tp53
            })

    neg_df = pd.DataFrame(neg_comp_rows)
    neg_df.to_csv(os.path.join(OUT_DIR, "r2_m1_negative_control_comparison.csv"), index=False)
    print("\n=== R2-M1: Negative-Control Cancer Signatures Comparison ===", flush=True)
    print(neg_df[neg_df.Mode == "ESTIMATE_adj"][["Signature", "Overlap_All_400", "Overlap_Up_200", "Overlap_Down_200", "Spearman_with_CRC", "Spearman_with_Prolif", "NonSig_CV_AUROC", "ERG_OR", "ERG_p", "ERG_Partial_Spearman_given_Prolif", "Gleason_Spearman"]].to_string(index=False), flush=True)
    print("\n--- Same comparison on Unadjusted Raw ssGSEA ---", flush=True)
    print(neg_df[neg_df.Mode == "Raw_ssGSEA"][["Signature", "Spearman_with_CRC", "Spearman_with_Prolif", "NonSig_CV_AUROC", "ERG_OR", "ERG_p", "ERG_Partial_Spearman_given_Prolif", "Gleason_Spearman"]].to_string(index=False), flush=True)

    # Save scores_raw_df and scores_adj_df
    scores_raw_df.to_csv(os.path.join(OUT_DIR, "prad_497_all_cancer_scores_raw.csv"))
    scores_adj_df.to_csv(os.path.join(OUT_DIR, "prad_497_all_cancer_scores_adj.csv"))
    scores_sing_df.to_csv(os.path.join(OUT_DIR, "prad_497_all_cancer_scores_singscore.csv"))
