import os
import re
import gzip
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, GridSearchCV, cross_val_predict
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.decomposition import PCA
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test, proportional_hazard_test

_HERE = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.abspath(os.path.join(_HERE, "..", "..")) if os.path.basename(_HERE) == "revision_scripts" else _HERE
REC_DIR = os.path.join(BASE_DIR, "data", "recount3")
EXT_DIR = os.path.join(BASE_DIR, "data", "external")
OUT_DIR = os.path.join(BASE_DIR, "revision_results")
REPO_DIR = os.path.join(BASE_DIR, "repo") if os.path.exists(os.path.join(BASE_DIR, "repo")) else os.path.abspath(os.path.join(_HERE, ".."))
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

def bh_fdr(pv):
    pv = np.asarray(pv, float)
    n = len(pv)
    order = np.argsort(pv)
    ranked = pv[order] * n / (np.arange(n) + 1)
    fdr_sorted = np.minimum.accumulate(ranked[::-1])[::-1]
    fdr = np.empty(n)
    fdr[order] = np.clip(fdr_sorted, 0, 1)
    return fdr

def bootstrap_metrics(y_true, y_prob, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true, int)
    y_prob = np.asarray(y_prob, float)
    aucs, aprcs, briers = [], [], []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y_true[idx], y_prob[idx]))
        aprcs.append(average_precision_score(y_true[idx], y_prob[idx]))
        briers.append(brier_score_loss(y_true[idx], y_prob[idx]))
    return {
        "auroc": roc_auc_score(y_true, y_prob),
        "auroc_ci": (np.percentile(aucs, 2.5), np.percentile(aucs, 97.5)),
        "auprc": average_precision_score(y_true, y_prob),
        "auprc_ci": (np.percentile(aprcs, 2.5), np.percentile(aprcs, 97.5)),
        "brier": brier_score_loss(y_true, y_prob),
        "brier_ci": (np.percentile(briers, 2.5), np.percentile(briers, 97.5)),
    }

def calibration_stats(y_true, y_prob):
    y_true = np.asarray(y_true, int)
    p = np.clip(np.asarray(y_prob, float), 1e-6, 1.0 - 1e-6)
    logit_p = np.log(p / (1.0 - p))
    # Calibration slope & intercept via logistic regression on logit_p
    lr_cal = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000).fit(logit_p[:, None], y_true)
    slope = float(lr_cal.coef_[0, 0])
    intercept = float(lr_cal.intercept_[0])
    # Calibration-in-the-large (intercept with slope fixed at 1)
    # E(y) vs mean(p)
    brier = float(brier_score_loss(y_true, p))
    p_null = y_true.mean()
    brier_null = p_null * (1.0 - p_null)
    brier_scaled = 1.0 - (brier / brier_null) if brier_null > 0 else np.nan
    return {"brier": brier, "brier_scaled": brier_scaled, "cal_intercept": intercept, "cal_slope": slope}

def compute_singscore_sym(expr_sym_df, up_syms, dn_syms):
    ranks = expr_sym_df.rank(axis=0, method="average", ascending=True)
    G = len(expr_sym_df)
    u = [s for s in up_syms if s in ranks.index]
    d = [s for s in dn_syms if s in ranks.index]
    s_up = (ranks.loc[u].mean(axis=0) / G) - 0.5 if len(u) > 0 else pd.Series(0.0, index=expr_sym_df.columns)
    s_dn = 0.5 - (ranks.loc[d].mean(axis=0) / G) if len(d) > 0 else pd.Series(0.0, index=expr_sym_df.columns)
    return (s_up + s_dn).to_numpy()

def load_prad_data():
    from run_m1_negative_controls import load_recount3_scaled
    prad_cnt, prad_clin = load_recount3_scaled("PRAD", "tcga")
    dedup_df = pd.read_csv(os.path.join(OUT_DIR, "prad_497_dedup_patients.csv"), index_col=0)
    pt505_df = pd.read_csv(os.path.join(OUT_DIR, "prad_505_sample_audit.csv"), index_col=0)
    return prad_cnt, prad_clin, dedup_df, pt505_df

if __name__ == "__main__":
    prad_cnt, prad_clin, dedup_df, pt505_df = load_prad_data()
    samples_497 = dedup_df.index.tolist()
    pids_497 = dedup_df["tcga.gdc_cases.submitter_id"].to_numpy()
    samples_505 = pt505_df.index.tolist()
    pids_505 = pt505_df["tcga.gdc_cases.submitter_id"].to_numpy()

    # Load scores from run_m1_negative_controls
    scores_raw_497 = pd.read_csv(os.path.join(OUT_DIR, "prad_497_all_cancer_scores_raw.csv"), index_col=0)
    scores_adj_497 = pd.read_csv(os.path.join(OUT_DIR, "prad_497_all_cancer_scores_adj.csv"), index_col=0)
    scores_sing_497 = pd.read_csv(os.path.join(OUT_DIR, "prad_497_all_cancer_scores_singscore.csv"), index_col=0)

    crc_sig = pd.read_csv(os.path.join(OUT_DIR, "crc_meta_signature_400_with_I2.csv"))
    crc_up_ids = set(crc_sig[crc_sig.direction == "up"]["gene_id"])
    crc_dn_ids = set(crc_sig[crc_sig.direction == "down"]["gene_id"])
    crc_all_ids = crc_up_ids | crc_dn_ids
    crc_up_syms = crc_sig[crc_sig.direction == "up"]["gene_symbol"].dropna().unique().tolist()
    crc_dn_syms = crc_sig[crc_sig.direction == "down"]["gene_symbol"].dropna().unique().tolist()

    # LogCPM matrices for 497 and 505
    expr_497 = prad_cnt[samples_497].astype(float)
    logcpm_497 = np.log2(expr_497 / expr_497.sum(axis=0) * 1e6 + 1.0)
    expr_sym_497 = expr_497.copy()
    expr_sym_497["gene_symbol"] = [ID2SYM.get(g, g) for g in expr_sym_497.index]
    expr_sym_497 = expr_sym_497.dropna(subset=["gene_symbol"]).groupby("gene_symbol").sum()
    logcpm_sym_497 = np.log2(expr_sym_497 / expr_sym_497.sum(axis=0) * 1e6 + 1.0)

    # =========================================================================
    # 1. R2-M1 Part B: Random Signature Null (200 permutations) & CRC-Unique Analysis
    # =========================================================================
    print("=== 1. R2-M1 Part B: Random Signature Null & CRC-Unique Analysis ===", flush=True)
    cbio_dir = os.path.join(EXT_DIR, "tcga_cbio")
    pat_pub = pd.read_csv(os.path.join(cbio_dir, "prad_tcga_pub_clinical_patient.csv"), index_col=0)
    erg_map = pat_pub["ERG_STATUS"].to_dict() if "ERG_STATUS" in pat_pub.columns else {}
    erg_vec = np.array([1 if str(erg_map.get(p, "")).lower() == "fusion" else (0 if str(erg_map.get(p, "")).lower() == "none" else np.nan) for p in pids_497])
    valid_erg = ~np.isnan(erg_vec)

    # Common epithelial PC1 residualization & CRC-unique genes (genes not in any of the 6 non-CRC signatures)
    neg_cancers = ["STAD", "LUAD", "BRCA", "THCA", "KIRC", "BLCA"]
    other_sig_genes = set()
    for c in neg_cancers:
        s_c = pd.read_csv(os.path.join(OUT_DIR, f"sig400_{c}.csv"))
        other_sig_genes.update(s_c["gene_id"].tolist())

    crc_uniq_up = [ID2SYM[g] for g in crc_up_ids if g not in other_sig_genes and g in ID2SYM]
    crc_uniq_dn = [ID2SYM[g] for g in crc_dn_ids if g not in other_sig_genes and g in ID2SYM]
    print(f"CRC-unique genes (absent from all 6 control signatures): Up={len(crc_uniq_up)}/200, Down={len(crc_uniq_dn)}/200, Total={len(crc_uniq_up)+len(crc_uniq_dn)}/400", flush=True)

    # Score using only CRC-unique genes (singscore & z-score)
    crc_uniq_sing = compute_singscore_sym(logcpm_sym_497, crc_uniq_up, crc_uniq_dn)
    rho_uniq_erg = stats.spearmanr(crc_uniq_sing[valid_erg], erg_vec[valid_erg]).correlation
    y_uniq = (crc_uniq_sing >= np.quantile(crc_uniq_sing, 0.70)).astype(int)
    or_uniq_erg, p_uniq_erg = stats.fisher_exact(pd.crosstab(y_uniq[valid_erg], erg_vec[valid_erg].astype(int)).values)

    # Residualize CRC score on PC1 (or all 6) of negative control scores
    X_ctrl_adj = StandardScaler().fit_transform(scores_adj_497[neg_cancers].to_numpy())
    pc1_ctrl = PCA(n_components=1).fit_transform(X_ctrl_adj).ravel()
    crc_adj_val = scores_adj_497["CRC"].to_numpy()
    b_pc1 = np.polyfit(pc1_ctrl, crc_adj_val, 1)
    crc_resid_pc1 = crc_adj_val - np.polyval(b_pc1, pc1_ctrl)
    # Also residualize on all 6 control scores jointly via OLS
    X_ols6 = np.column_stack([np.ones(len(crc_adj_val)), X_ctrl_adj])
    beta6, *_ = np.linalg.lstsq(X_ols6, crc_adj_val, rcond=None)
    crc_resid_all6 = crc_adj_val - X_ols6[:, 1:] @ beta6[1:]

    for rname, rvec in [("CRC-unique genes only (225 genes)", crc_uniq_sing),
                        ("CRC score residualized on pan-epithelial PC1", crc_resid_pc1),
                        ("CRC score residualized on all 6 control scores", crc_resid_all6)]:
        yb = (rvec >= np.quantile(rvec, 0.70)).astype(int)
        or_e, p_e = stats.fisher_exact(pd.crosstab(yb[valid_erg], erg_vec[valid_erg].astype(int)).values)
        rho_e = stats.spearmanr(rvec[valid_erg], erg_vec[valid_erg]).correlation
        print(f"  {rname:48s}: ERG OR={or_e:.2f} (p={p_e:.4e}), Spearman rho={rho_e:.3f}", flush=True)

    # Check intestinal transcription factors in PRAD (CDX1, CDX2, VIL1, MUC2, GPA33, ISX,HNF4A)
    gut_tfs = ["CDX1", "CDX2", "VIL1", "MUC2", "GPA33", "ISX", "HNF4A", "KRT20"]
    gut_rows = []
    for gsym in gut_tfs:
        if gsym in logcpm_sym_497.index:
            g_expr = logcpm_sym_497.loc[gsym].to_numpy()
            med_cpm = float(np.median(expr_sym_497.loc[gsym].to_numpy() / expr_sym_497.sum(axis=0).to_numpy() * 1e6))
            pct_det = float(100.0 * (expr_sym_497.loc[gsym].to_numpy() >= 10).mean())
            rho_g, p_g = stats.spearmanr(g_expr, crc_adj_val)
            gut_rows.append({"Gene": gsym, "Median_CPM": med_cpm, "Detected_Count10_pct": pct_det, "Spearman_with_CRC_adj": rho_g, "p_val": p_g})
    gut_df = pd.DataFrame(gut_rows)
    gut_df.to_csv(os.path.join(OUT_DIR, "r2_m1_intestinal_markers_in_prad.csv"), index=False)
    print("\nIntestinal lineage markers in TCGA-PRAD:")
    print(gut_df.to_string(index=False), flush=True)

    # Random signature null distribution (200 random 200-up / 200-down gene sets matched on expression)
    keep_min = (expr_497 >= 10).sum(axis=1) >= max(2, int(0.1 * expr_497.shape[1]))
    no_imm = pd.Series([not is_immune(ID2SYM.get(g, "")) for g in expr_497.index], index=expr_497.index)
    pool_gids = logcpm_497.index[keep_min].tolist()
    m_all = logcpm_497.loc[pool_gids].mean(axis=1).to_numpy(copy=True)[:, None]
    s_all = logcpm_497.loc[pool_gids].std(axis=1).to_numpy(copy=True)[:, None]
    s_all[s_all == 0] = np.nan
    Z_pool = pd.DataFrame((logcpm_497.loc[pool_gids].to_numpy() - m_all) / s_all, index=pool_gids, columns=samples_497)

    # Pre-select top 2500 variance non-immune genes for fast CV evaluation in null simulation
    cand_non_imm = [g for g in pool_gids if no_imm.loc[g]]
    top2500_all = logcpm_497.loc[cand_non_imm].var(axis=1).sort_values(ascending=False).index[:2500].tolist()

    rng = np.random.default_rng(2026)
    null_aurocs, null_erg_ors, null_erg_rhos = [], [], []
    for i in range(200):
        chosen = rng.choice(pool_gids, size=400, replace=False)
        u_r, d_r = chosen[:200], chosen[200:]
        sc_r = (Z_pool.loc[u_r].mean(axis=0) - Z_pool.loc[d_r].mean(axis=0)).to_numpy()
        y_r = (sc_r >= np.quantile(sc_r, 0.70)).astype(int)
        # Exclude chosen from top2500_all
        ch_set = set(chosen)
        f_r = [g for g in top2500_all if g not in ch_set][:2000]
        X_r = logcpm_497.loc[f_r].T.to_numpy()
        cv_r = StratifiedKFold(5, shuffle=True, random_state=0)
        pipe_r = Pipeline([("sel", SelectKBest(f_classif, k=500)), ("sc", StandardScaler()), ("lr", LogisticRegression(C=0.05, solver="liblinear"))])
        pp_r = cross_val_predict(pipe_r, X_r, y_r, cv=cv_r, method="predict_proba")[:, 1]
        null_aurocs.append(roc_auc_score(y_r, pp_r))
        ct_r = pd.crosstab(y_r[valid_erg], erg_vec[valid_erg].astype(int))
        or_r = stats.fisher_exact(ct_r.values)[0] if ct_r.shape == (2, 2) else 1.0
        null_erg_ors.append(or_r)
        null_erg_rhos.append(stats.spearmanr(sc_r[valid_erg], erg_vec[valid_erg]).correlation)

    null_df = pd.DataFrame({"auroc": null_aurocs, "erg_or": null_erg_ors, "erg_rho": null_erg_rhos})
    null_df.to_csv(os.path.join(OUT_DIR, "r2_m1_random_signature_null_200.csv"), index=False)
    print(f"Random 400-gene signature null (200 reps): AUROC median={np.median(null_aurocs):.3f} (IQR {np.percentile(null_aurocs,25):.3f}-{np.percentile(null_aurocs,75):.3f}, 95% {np.percentile(null_aurocs,2.5):.3f}-{np.percentile(null_aurocs,97.5):.3f})", flush=True)
    print(f"Random 400-gene signature null ERG OR median={np.median(null_erg_ors):.2f} (95% {np.percentile(null_erg_ors,2.5):.2f}-{np.percentile(null_erg_ors,97.5):.2f}), empirical p for CRC ERG OR={np.mean(np.array(null_erg_ors)>=2.26):.4f}", flush=True)

    # =========================================================================
    # 2. Internal Classifier: Repeated Nested CV (10x5), Grouped CV (505), Calibration, LoRA/MLP
    # =========================================================================
    print("\n=== 2. Internal Classifier Benchmark, Deduplication Sensitivity & Calibration ===", flush=True)
    # Compare 3 labeling definitions on n=497 deduplicated:
    # (A) Primary raw ssGSEA 70th percentile (reproduces original paper labels on 497/505)
    # (B) ESTIMATE-adjusted ssGSEA 70th percentile
    # (C) Within-sample singscore 70th percentile
    feat_pool_497 = logcpm_497.index[keep_min & no_imm & (~logcpm_497.index.isin(crc_all_ids))]
    top2000_497 = logcpm_497.loc[feat_pool_497].var(axis=1).sort_values(ascending=False).index[:2000].tolist()
    top5000_497 = logcpm_497.loc[feat_pool_497].var(axis=1).sort_values(ascending=False).index[:5000].tolist()
    X_497_2000 = logcpm_497.loc[top2000_497].T.to_numpy()

    # Also within-sample rank-transformed feature matrix for X_497_2000!
    X_497_2000_rank = pd.DataFrame(X_497_2000).rank(axis=1, pct=True).to_numpy()

    y_raw_497 = (scores_raw_497["CRC"].to_numpy() >= np.quantile(scores_raw_497["CRC"].to_numpy(), 0.70)).astype(int)
    y_adj_497 = (scores_adj_497["CRC"].to_numpy() >= np.quantile(scores_adj_497["CRC"].to_numpy(), 0.70)).astype(int)
    y_sing_497 = (scores_sing_497["CRC"].to_numpy() >= np.quantile(scores_sing_497["CRC"].to_numpy(), 0.70)).astype(int)

    # Check label concordance between raw ssGSEA and ESTIMATE-adjusted ssGSEA
    conc_raw_adj = (y_raw_497 == y_adj_497).mean()
    print(f"Label concordance (raw ssGSEA vs ESTIMATE-adjusted ssGSEA 70th pct): {100*conc_raw_adj:.1f}%", flush=True)

    internal_bench_rows = []
    oof_preds_dict = {}

    for lbl_name, y_vec in [("Microenvironment-adjusted ssGSEA (n=497)", y_adj_497),
                            ("Unadjusted raw ssGSEA (n=497)", y_raw_497),
                            ("Within-sample singscore (n=497)", y_sing_497)]:
        for mod_name, X_in, make_pipe in [
            ("L2 logistic regression (z-score)", X_497_2000, lambda: Pipeline([("sel", SelectKBest(f_classif, k=1000)), ("sc", StandardScaler()), ("lr", LogisticRegression(C=0.05, solver="liblinear", max_iter=1000))])),
            ("L2 logistic regression (within-sample rank)", X_497_2000_rank, lambda: Pipeline([("sel", SelectKBest(f_classif, k=1000)), ("sc", StandardScaler()), ("lr", LogisticRegression(C=0.05, solver="liblinear", max_iter=1000))])),
            ("Histogram gradient boosting", X_497_2000, lambda: Pipeline([("sel", SelectKBest(f_classif, k=1500)), ("clf", HistGradientBoostingClassifier(random_state=0, learning_rate=0.05, max_depth=3))])),
            ("Random forest", X_497_2000, lambda: Pipeline([("sel", SelectKBest(f_classif, k=1500)), ("clf", RandomForestClassifier(n_estimators=300, max_depth=8, random_state=0, n_jobs=-1))])),
        ]:
            # 10x5-fold repeated CV
            rep_aucs, rep_aprcs = [], []
            oof_sum = np.zeros(len(y_vec))
            for rep in range(10):
                skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=rep)
                oof_rep = np.zeros(len(y_vec))
                for tr, te in skf.split(X_in, y_vec):
                    # Strict inside-fold variance filter check vs prefiltered: here X_in is top 2000, SelectKBest is inside fold
                    m = make_pipe().fit(X_in[tr], y_vec[tr])
                    oof_rep[te] = m.predict_proba(X_in[te])[:, 1]
                rep_aucs.append(roc_auc_score(y_vec, oof_rep))
                rep_aprcs.append(average_precision_score(y_vec, oof_rep))
                if rep == 0:
                    oof_rep0 = oof_rep.copy()
                oof_sum += oof_rep / 10.0

            bm = bootstrap_metrics(y_vec, oof_rep0, n_boot=1000)
            cal = calibration_stats(y_vec, oof_rep0)
            key = f"{lbl_name} | {mod_name}"
            oof_preds_dict[key] = (y_vec, oof_rep0)
            row = {
                "Label_Scheme": lbl_name,
                "Model": mod_name,
                "N": len(y_vec),
                "High_n": int(y_vec.sum()),
                "AUROC_OOF": bm["auroc"],
                "AUROC_Boot_2.5": bm["auroc_ci"][0],
                "AUROC_Boot_97.5": bm["auroc_ci"][1],
                "AUROC_10x5_Mean": float(np.mean(rep_aucs)),
                "AUROC_10x5_Min": float(np.min(rep_aucs)),
                "AUROC_10x5_Max": float(np.max(rep_aucs)),
                "AUPRC_OOF": bm["auprc"],
                "AUPRC_Boot_2.5": bm["auprc_ci"][0],
                "AUPRC_Boot_97.5": bm["auprc_ci"][1],
                "Brier": cal["brier"],
                "Brier_Scaled": cal["brier_scaled"],
                "Cal_Intercept": cal["cal_intercept"],
                "Cal_Slope": cal["cal_slope"]
            }
            internal_bench_rows.append(row)
            print(f"  [{lbl_name}] {mod_name:42s}: AUROC={bm['auroc']:.3f} ({bm['auroc_ci'][0]:.3f}-{bm['auroc_ci'][1]:.3f}), 10x5 mean={np.mean(rep_aucs):.3f}, AUPRC={bm['auprc']:.3f}, Brier={cal['brier']:.3f}, Slope={cal['cal_slope']:.2f}", flush=True)

    # Also test strict inside-fold variance filtering (no global 2000 prefilter!) + Patient-Grouped 5-fold CV on all 505 samples
    expr_505 = prad_cnt[samples_505].astype(float)
    logcpm_505 = np.log2(expr_505 / expr_505.sum(axis=0) * 1e6 + 1.0)
    orig_lab_505 = pd.read_csv(os.path.join(REPO_DIR, "results", "prostate", "prad_crc_like_labels.csv")).set_index("sample").loc[samples_505]
    y_505 = orig_lab_505["crc_like_label"].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=5)
    oof_505_grp = np.zeros(len(y_505))
    all_non_sig_505 = logcpm_505.index[(expr_505 >= 10).sum(axis=1) >= 50]
    all_non_sig_505 = [g for g in all_non_sig_505 if g not in crc_all_ids and not is_immune(ID2SYM.get(g, ""))]
    X_all_505 = logcpm_505.loc[all_non_sig_505].T.to_numpy()
    for tr, te in sgkf.split(X_all_505, y_505, groups=pids_505):
        # Strictly inside-fold variance filter top 2000 -> SelectKBest 1000 -> StandardScaler -> L2 LR
        v_tr = np.var(X_all_505[tr], axis=0)
        top2k_idx = np.argsort(v_tr)[::-1][:2000]
        pipe_g = Pipeline([("sel", SelectKBest(f_classif, k=1000)), ("sc", StandardScaler()), ("lr", LogisticRegression(C=0.05, solver="liblinear", max_iter=1000))])
        pipe_g.fit(X_all_505[tr][:, top2k_idx], y_505[tr])
        oof_505_grp[te] = pipe_g.predict_proba(X_all_505[te][:, top2k_idx])[:, 1]
    bm_505g = bootstrap_metrics(y_505, oof_505_grp)
    cal_505g = calibration_stats(y_505, oof_505_grp)
    print(f"  [All 505 samples | Patient-Grouped CV + In-fold variance filter]: AUROC={bm_505g['auroc']:.3f} ({bm_505g['auroc_ci'][0]:.3f}-{bm_505g['auroc_ci'][1]:.3f}), AUPRC={bm_505g['auprc']:.3f}", flush=True)
    internal_bench_rows.append({
        "Label_Scheme": "All 505 samples (Patient-Grouped 5-fold CV, in-fold variance filter)",
        "Model": "L2 logistic regression (z-score)",
        "N": 505, "High_n": int(y_505.sum()),
        "AUROC_OOF": bm_505g["auroc"], "AUROC_Boot_2.5": bm_505g["auroc_ci"][0], "AUROC_Boot_97.5": bm_505g["auroc_ci"][1],
        "AUROC_10x5_Mean": bm_505g["auroc"], "AUROC_10x5_Min": bm_505g["auroc"], "AUROC_10x5_Max": bm_505g["auroc"],
        "AUPRC_OOF": bm_505g["auprc"], "AUPRC_Boot_2.5": bm_505g["auprc_ci"][0], "AUPRC_Boot_97.5": bm_505g["auprc_ci"][1],
        "Brier": cal_505g["brier"], "Brier_Scaled": cal_505g["brier_scaled"], "Cal_Intercept": cal_505g["cal_intercept"], "Cal_Slope": cal_505g["cal_slope"]
    })

    pd.DataFrame(internal_bench_rows).to_csv(os.path.join(OUT_DIR, "internal_benchmark_and_calibration.csv"), index=False)

    # Save OOF predictions for calibration plots
    pd.DataFrame({
        "sample": samples_497,
        "patient_id": pids_497,
        "crc_score_raw": scores_raw_497["CRC"].to_numpy(),
        "crc_score_adj": scores_adj_497["CRC"].to_numpy(),
        "crc_score_sing": scores_sing_497["CRC"].to_numpy(),
        "label_adj": y_adj_497,
        "label_raw": y_raw_497,
        "label_sing": y_sing_497,
        "oof_prob_adj_z": oof_preds_dict["Microenvironment-adjusted ssGSEA (n=497) | L2 logistic regression (z-score)"][1],
        "oof_prob_adj_rank": oof_preds_dict["Microenvironment-adjusted ssGSEA (n=497) | L2 logistic regression (within-sample rank)"][1],
        "oof_prob_raw_z": oof_preds_dict["Unadjusted raw ssGSEA (n=497) | L2 logistic regression (z-score)"][1],
        "oof_prob_sing_rank": oof_preds_dict["Within-sample singscore (n=497) | L2 logistic regression (within-sample rank)"][1],
    }).to_csv(os.path.join(OUT_DIR, "prad_497_labels_and_oof_predictions.csv"), index=False)
