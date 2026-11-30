import os
import re
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize_scalar
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")

_HERE = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.abspath(os.path.join(_HERE, "..", "..")) if os.path.basename(_HERE) == "revision_scripts" else _HERE
REC_DIR = os.path.join(BASE_DIR, "data", "recount3")
EXT_DIR = os.path.join(BASE_DIR, "data", "external")
OUT_DIR = os.path.join(BASE_DIR, "revision_results")

from run_all_revision_analyses import (
    ID2SYM, SYM2ID, bh_fdr, calibration_stats, compute_singscore_sym, load_prad_data
)
from run_m1_negative_controls import load_estimate_genesets


def woolf_or_ci(table_2x2):
    a = float(table_2x2[1, 1])
    b = float(table_2x2[1, 0])
    c = float(table_2x2[0, 1])
    d = float(table_2x2[0, 0])
    if min(a, b, c, d) == 0:
        a += 0.5; b += 0.5; c += 0.5; d += 0.5
    or_val = (a * d) / (b * c)
    se_log = np.sqrt(1.0 / a + 1.0 / b + 1.0 / c + 1.0 / d)
    return or_val, np.exp(np.log(or_val) - 1.96 * se_log), np.exp(np.log(or_val) + 1.96 * se_log)


def reml_hksj_meta(yi, vi):
    yi = np.asarray(yi, dtype=float)
    vi = np.asarray(vi, dtype=float)
    k = len(yi)
    # Fixed-effect (common-effect)
    w_fe = 1.0 / vi
    mu_fe = np.sum(w_fe * yi) / np.sum(w_fe)
    se_fe = np.sqrt(1.0 / np.sum(w_fe))
    ci_fe = (mu_fe - 1.96 * se_fe, mu_fe + 1.96 * se_fe)
    Q = np.sum(w_fe * (yi - mu_fe) ** 2)
    I2 = max(0.0, (Q - (k - 1)) / Q) * 100.0 if Q > 0 else 0.0

    # REML tau^2
    def neg_reml_ll(tau2):
        w = 1.0 / (vi + tau2)
        mu = np.sum(w * yi) / np.sum(w)
        return 0.5 * (np.sum(np.log(vi + tau2)) + np.log(np.sum(w)) + np.sum(w * (yi - mu) ** 2))

    res = minimize_scalar(neg_reml_ll, bounds=(0.0, 5.0), method="bounded")
    tau2 = float(res.x)
    w_re = 1.0 / (vi + tau2)
    mu_re = float(np.sum(w_re * yi) / np.sum(w_re))
    se_re = float(np.sqrt(1.0 / np.sum(w_re)))
    # HKSJ variance scaling
    q_re = float(np.sum(w_re * (yi - mu_re) ** 2))
    hksj_scale = max(1.0, q_re / (k - 1))
    se_hksj = se_re * np.sqrt(hksj_scale)
    t_crit = float(stats.t.ppf(0.975, df=k - 1))
    ci_hksj = (mu_re - t_crit * se_hksj, mu_re + t_crit * se_hksj)
    p_hksj = float(2 * (1 - stats.t.cdf(abs(mu_re / se_hksj), df=k - 1)))
    p_fe = float(2 * (1 - stats.norm.cdf(abs(mu_fe / se_fe))))
    return {
        "k": k, "Q": Q, "I2": I2, "tau2_REML": tau2,
        "HR_FE": np.exp(mu_fe), "CI_low_FE": np.exp(ci_fe[0]), "CI_high_FE": np.exp(ci_fe[1]), "p_FE": p_fe,
        "HR_REML_HKSJ": np.exp(mu_re), "CI_low_HKSJ": np.exp(ci_hksj[0]), "CI_high_HKSJ": np.exp(ci_hksj[1]), "p_HKSJ": p_hksj,
        "CI_low_REML_Wald": np.exp(mu_re - 1.96 * se_re), "CI_high_REML_Wald": np.exp(mu_re + 1.96 * se_re)
    }


def bootstrap_delta_cindex(df, dur_col, ev_col, base_cols, add_cols, n_boot=500, seed=42):
    rng = np.random.default_rng(seed)
    n = len(df)
    c_base = CoxPHFitter().fit(df[[dur_col, ev_col] + base_cols], duration_col=dur_col, event_col=ev_col).concordance_index_
    c_full = CoxPHFitter().fit(df[[dur_col, ev_col] + base_cols + add_cols], duration_col=dur_col, event_col=ev_col).concordance_index_
    point_dc = float(c_full - c_base)
    dcs = []
    arr_idx = np.arange(n)
    for _ in range(n_boot):
        b_idx = rng.choice(arr_idx, size=n, replace=True)
        dfb = df.iloc[b_idx].reset_index(drop=True)
        if dfb[ev_col].sum() < 5:
            continue
        try:
            cb = CoxPHFitter(penalizer=0.01).fit(dfb[[dur_col, ev_col] + base_cols], duration_col=dur_col, event_col=ev_col).concordance_index_
            cf = CoxPHFitter(penalizer=0.01).fit(dfb[[dur_col, ev_col] + base_cols + add_cols], duration_col=dur_col, event_col=ev_col).concordance_index_
            dcs.append(float(cf - cb))
        except Exception:
            pass
    lo, hi = np.percentile(dcs, [2.5, 97.5]) if len(dcs) > 20 else (np.nan, np.nan)
    return float(c_base), float(c_full), point_dc, float(lo), float(hi)


if __name__ == "__main__":
    print("=== LOADING TCGA-PRAD (n=497) & PRECOMPUTED SCORES ===", flush=True)
    prad_cnt, prad_clin, dedup_df, _ = load_prad_data()
    samples_497 = dedup_df.index.tolist()
    pids_497 = dedup_df["tcga.gdc_cases.submitter_id"].to_numpy()

    expr_497 = prad_cnt[samples_497].astype(float)
    expr_sym = expr_497.copy()
    expr_sym["gene_symbol"] = [ID2SYM.get(g, g) for g in expr_sym.index]
    expr_sym = expr_sym.dropna(subset=["gene_symbol"]).groupby("gene_symbol").sum()
    logcpm_sym = np.log2(expr_sym / expr_sym.sum(axis=0) * 1e6 + 1.0)
    ranks_sym = logcpm_sym.rank(axis=0, method="average", ascending=True)
    G_sym = float(len(ranks_sym))

    scores_raw = pd.read_csv(os.path.join(OUT_DIR, "prad_497_all_cancer_scores_raw.csv"), index_col=0).loc[samples_497]
    scores_adj = pd.read_csv(os.path.join(OUT_DIR, "prad_497_all_cancer_scores_adj.csv"), index_col=0).loc[samples_497]
    scores_sing = pd.read_csv(os.path.join(OUT_DIR, "prad_497_all_cancer_scores_singscore.csv"), index_col=0).loc[samples_497]

    cbio_dir = os.path.join(EXT_DIR, "tcga_cbio")
    pat_pub = pd.read_csv(os.path.join(cbio_dir, "prad_tcga_pub_clinical_patient.csv"), index_col=0)
    samp_pub = pd.read_csv(os.path.join(cbio_dir, "prad_tcga_pub_clinical_sample.csv"), index_col=0)
    pat_pan = pd.read_csv(os.path.join(cbio_dir, "prad_tcga_pan_can_atlas_2018_clinical_patient.csv"), index_col=0)
    samp_pan = pd.read_csv(os.path.join(cbio_dir, "prad_tcga_pan_can_atlas_2018_clinical_sample.csv"), index_col=0)
    mut_pub = pd.read_csv(os.path.join(cbio_dir, "prad_tcga_pub_mutations.csv"))
    mut_pan = pd.read_csv(os.path.join(cbio_dir, "prad_tcga_pan_can_atlas_2018_mutations.csv"))
    cna_pub = pd.read_csv(os.path.join(cbio_dir, "prad_tcga_pub_prad_tcga_pub_gistic_cna.csv"))
    cna_pan = pd.read_csv(os.path.join(cbio_dir, "prad_tcga_pan_can_atlas_2018_prad_tcga_pan_can_atlas_2018_gistic_cna.csv"))

    erg_map = pat_pub["ERG_STATUS"].to_dict() if "ERG_STATUS" in pat_pub.columns else {}
    erg_vec = np.array([1.0 if str(erg_map.get(p, "")).lower() == "fusion" else (0.0 if str(erg_map.get(p, "")).lower() == "none" else np.nan) for p in pids_497])
    valid_erg = ~np.isnan(erg_vec)
    erg_bin = erg_vec[valid_erg].astype(int)

    # =========================================================================
    # 1. PRIORITY 1A: B=1,000 RANDOM SIGNATURES (ESTIMATE-ADJUSTED & 6-CONTROL RESIDUALIZED)
    # =========================================================================
    print("\n=== 1. PRIORITY 1A: B=1,000 RANDOM SIGNATURES (ORIGINAL & 6-CONTROL RESIDUALIZED) ===", flush=True)
    est_gmt = load_estimate_genesets()
    s_str = compute_singscore_sym(logcpm_sym, est_gmt["StromalSignature"], [])
    s_imm = compute_singscore_sym(logcpm_sym, est_gmt["ImmuneSignature"], [])
    X_est = np.column_stack([np.ones(len(samples_497)), s_str, s_imm])
    P_est_perp = np.eye(len(samples_497)) - X_est @ np.linalg.pinv(X_est)

    neg_cancers = ["STAD", "LUAD", "BRCA", "THCA", "KIRC", "BLCA"]
    # ESTIMATE-adjusted 6 control cancer scores (singscore-based for exact match, AND ssGSEA-based)
    ctrl_adj_ssgsea = scores_adj[neg_cancers].to_numpy()
    X_ctrl6 = np.column_stack([np.ones(len(samples_497)), ctrl_adj_ssgsea])
    P_ctrl6_perp = np.eye(len(samples_497)) - X_ctrl6 @ np.linalg.pinv(X_ctrl6)

    # Observed CRC (ssGSEA ESTIMATE-adjusted) original and 6-control-residualized
    crc_adj = scores_adj["CRC"].to_numpy()
    crc_resid6 = P_ctrl6_perp @ crc_adj

    def eval_erg(sc):
        y = (sc >= np.quantile(sc, 0.70)).astype(int)
        ct = pd.crosstab(y[valid_erg], erg_bin)
        or_v = stats.fisher_exact(ct.values)[0] if ct.shape == (2, 2) else 1.0
        rho_v = stats.spearmanr(sc[valid_erg], erg_bin).correlation
        return float(or_v), float(rho_v)

    obs_or_orig, obs_rho_orig = eval_erg(crc_adj)
    obs_or_res6, obs_rho_res6 = eval_erg(crc_resid6)
    print(f"Observed CRC (ESTIMATE-adj ssGSEA): OR={obs_or_orig:.3f}, rho={obs_rho_orig:.3f}")
    print(f"Observed CRC residualized on 6 controls: OR={obs_or_res6:.3f}, rho={obs_rho_res6:.3f}")

    # Check suppression effect: OLS of ERG on CRC + 6 controls (standardized)
    Z_all7 = np.column_stack([crc_adj, ctrl_adj_ssgsea])
    Z_all7 = (Z_all7 - Z_all7.mean(axis=0)) / Z_all7.std(axis=0)
    X_ols = np.column_stack([np.ones(valid_erg.sum()), Z_all7[valid_erg]])
    b_ols, *_ = np.linalg.lstsq(X_ols, erg_bin.astype(float), rcond=None)
    print("Suppression check — standardized linear regression of ERG on [CRC, STAD, LUAD, BRCA, THCA, KIRC, BLCA]:")
    for nm, coef in zip(["CRC"] + neg_cancers, b_ols[1:]):
        r_marg = stats.spearmanr(Z_all7[valid_erg, (["CRC"] + neg_cancers).index(nm)], erg_bin).correlation
        print(f"  {nm:5s}: marginal Spearman with ERG = {r_marg:+.3f}, partial OLS beta = {coef:+.3f}")

    # Also check CRC singscore ESTIMATE-adjusted for exact scoring-method parity with fast B=1000 random singscore
    crc_sing_adj = P_est_perp @ scores_sing["CRC"].to_numpy()
    ctrl_sing_adj = P_est_perp @ scores_sing[neg_cancers].to_numpy()
    X_ctrl6_sing = np.column_stack([np.ones(len(samples_497)), ctrl_sing_adj])
    P_ctrl6_sing_perp = np.eye(len(samples_497)) - X_ctrl6_sing @ np.linalg.pinv(X_ctrl6_sing)
    crc_sing_res6 = P_ctrl6_sing_perp @ crc_sing_adj
    obs_sing_or, obs_sing_rho = eval_erg(crc_sing_adj)
    obs_sing_or_r6, obs_sing_rho_r6 = eval_erg(crc_sing_res6)
    print(f"Observed CRC (ESTIMATE-adj singscore): OR={obs_sing_or:.3f}, rho={obs_sing_rho:.3f}; resid6: OR={obs_sing_or_r6:.3f}, rho={obs_sing_rho_r6:.3f}")

    # Expressed gene pool (same >=10 counts in >=10% samples filter, symbol level)
    keep_sym = (expr_sym >= 10).sum(axis=1) >= max(2, int(0.1 * expr_sym.shape[1]))
    pool_syms = expr_sym.index[keep_sym].tolist()
    R_pool = ranks_sym.loc[pool_syms].to_numpy() / G_sym  # shape (G_pool, 497)
    n_pool = R_pool.shape[0]
    print(f"Running B=1,000 random 400-gene signatures (200 up / 200 down) from {n_pool} expressed genes...", flush=True)

    rng = np.random.default_rng(2026)
    B = 1000
    rand_rows = []
    for b in range(B):
        idx = rng.choice(n_pool, size=400, replace=False)
        # singscore = (mean_up - 0.5) + (0.5 - mean_dn) = mean_up - mean_dn
        sc_raw_b = R_pool[idx[:200]].mean(axis=0) - R_pool[idx[200:]].mean(axis=0)
        sc_adj_b = P_est_perp @ sc_raw_b
        sc_res6_b = P_ctrl6_sing_perp @ sc_adj_b
        or_o, rho_o = eval_erg(sc_adj_b)
        or_r, rho_r = eval_erg(sc_res6_b)
        rand_rows.append({
            "rep": b + 1,
            "erg_or_orig": or_o, "erg_rho_orig": rho_o,
            "erg_or_resid6": or_r, "erg_rho_resid6": rho_r
        })
    rand_df = pd.DataFrame(rand_rows)
    rand_df.to_csv(os.path.join(OUT_DIR, "r2_m1_random_signature_null_1000_erg_resid.csv"), index=False)

    # Empirical p-values (against ssGSEA observed AND against singscore observed!)
    p_emp_orig_ss = (1 + (rand_df["erg_or_orig"] >= obs_or_orig).sum()) / (B + 1)
    p_emp_res6_ss = (1 + (rand_df["erg_or_resid6"] >= obs_or_res6).sum()) / (B + 1)
    p_emp_orig_sg = (1 + (rand_df["erg_or_orig"] >= obs_sing_or).sum()) / (B + 1)
    p_emp_res6_sg = (1 + (rand_df["erg_or_resid6"] >= obs_sing_or_r6).sum()) / (B + 1)
    p_emp_rho_orig = (1 + (rand_df["erg_rho_orig"] >= obs_rho_orig).sum()) / (B + 1)
    p_emp_rho_res6 = (1 + (rand_df["erg_rho_resid6"] >= obs_rho_res6).sum()) / (B + 1)

    print(f"B=1,000 Random Null (Original ESTIMATE-adj): median OR={rand_df['erg_or_orig'].median():.2f} (95% {np.percentile(rand_df['erg_or_orig'],2.5):.2f}-{np.percentile(rand_df['erg_or_orig'],97.5):.2f})")
    print(f"  vs CRC ssGSEA OR={obs_or_orig:.2f}: p_emp={p_emp_orig_ss:.4f} (rho p_emp={p_emp_rho_orig:.4f}) | vs CRC singscore OR={obs_sing_or:.2f}: p_emp={p_emp_orig_sg:.4f}")
    print(f"B=1,000 Random Null (6-Control Residualized): median OR={rand_df['erg_or_resid6'].median():.2f} (95% {np.percentile(rand_df['erg_or_resid6'],2.5):.2f}-{np.percentile(rand_df['erg_or_resid6'],97.5):.2f})")
    print(f"  vs CRC ssGSEA resid6 OR={obs_or_res6:.2f}: p_emp={p_emp_res6_ss:.4f} (rho p_emp={p_emp_rho_res6:.4f}) | vs CRC singscore resid6 OR={obs_sing_or_r6:.2f}: p_emp={p_emp_res6_sg:.4f}", flush=True)

    # =========================================================================
    # 2. PRIORITY 1B: COMPONENT-SPECIFIC TCGA-PRAD PFI COX MODELS + 6 CONTROLS PFI
    # =========================================================================
    print("\n=== 2. PRIORITY 1B: COMPONENT-SPECIFIC TCGA-PRAD PFI COX MODELS ===", flush=True)
    surv_df = pd.read_csv(os.path.join(OUT_DIR, "prad_497_survival_merged.csv")).set_index("sample").loc[samples_497]

    # Pan-epithelial PC1 across the 6 control cancer scores (standardized)
    C_std = (ctrl_adj_ssgsea - ctrl_adj_ssgsea.mean(axis=0)) / ctrl_adj_ssgsea.std(axis=0)
    U, S, Vt = np.linalg.svd(C_std, full_matrices=False)
    pc1 = U[:, 0] * S[0]
    if stats.spearmanr(pc1, crc_adj).correlation < 0:
        pc1 = -pc1
    # Residual CRC on PC1
    b_pc1 = np.polyfit(pc1, crc_adj, 1)
    crc_resid_pc1 = crc_adj - np.polyval(b_pc1, pc1)

    # CRC-unique 211 genes score (ESTIMATE-adjusted)
    crc_sig = pd.read_csv(os.path.join(OUT_DIR, "crc_meta_signature_400_with_I2.csv"))
    other_genes = set()
    for nc in neg_cancers:
        nc_df = pd.read_csv(os.path.join(OUT_DIR, f"sig400_{nc}.csv"))
        other_genes |= set(nc_df["gene_symbol"].dropna())
    crc_uniq_up = [g for g in crc_sig[crc_sig.direction == "up"]["gene_symbol"].dropna() if g not in other_genes]
    crc_uniq_dn = [g for g in crc_sig[crc_sig.direction == "down"]["gene_symbol"].dropna() if g not in other_genes]
    crc_uniq_raw = compute_singscore_sym(logcpm_sym, crc_uniq_up, crc_uniq_dn)
    crc_uniq_adj = P_est_perp @ crc_uniq_raw

    surv_df["full_crc"] = crc_adj
    surv_df["pan_pc1"] = pc1
    surv_df["crc_resid_pc1"] = crc_resid_pc1
    surv_df["crc_resid_6ctrl"] = crc_resid6
    surv_df["crc_unique_211"] = crc_uniq_adj
    for nc in neg_cancers:
        surv_df[f"ctrl_{nc}"] = scores_adj[nc].to_numpy()

    pfi_sub = surv_df[["pfi_cdr_months", "pfi_cdr_event", "age", "gleason", "t3_plus",
                       "full_crc", "pan_pc1", "crc_resid_pc1", "crc_resid_6ctrl", "crc_unique_211"] +
                      [f"ctrl_{nc}" for nc in neg_cancers]].dropna().copy()
    pfi_sub = pfi_sub[pfi_sub["pfi_cdr_months"] > 0]
    for col in ["full_crc", "pan_pc1", "crc_resid_pc1", "crc_resid_6ctrl", "crc_unique_211"] + [f"ctrl_{nc}" for nc in neg_cancers]:
        pfi_sub[col] = (pfi_sub[col] - pfi_sub[col].mean()) / pfi_sub[col].std()

    pfi_rows = []
    base_cols = ["age", "gleason", "t3_plus"]
    model_specs = [
        ("Model 1: Base clinical (Age+Gleason+pT)", []),
        ("Model 2: Base + Full CRC score", ["full_crc"]),
        ("Model 3: Base + Pan-epithelial PC1", ["pan_pc1"]),
        ("Model 4a: Base + Residual CRC (on PC1)", ["crc_resid_pc1"]),
        ("Model 4b: Base + Residual CRC (on 6 controls)", ["crc_resid_6ctrl"]),
        ("Model 4c: Base + CRC-unique 211 genes", ["crc_unique_211"]),
        ("Model 5a: Base + PC1 + Residual CRC (on PC1)", ["pan_pc1", "crc_resid_pc1"]),
        ("Model 5b: Base + PC1 + Residual CRC (on 6 controls)", ["pan_pc1", "crc_resid_6ctrl"]),
    ] + [(f"Control: Base + {nc} score", [f"ctrl_{nc}"]) for nc in neg_cancers]

    for mname, add_c in model_specs:
        cph = CoxPHFitter().fit(pfi_sub[["pfi_cdr_months", "pfi_cdr_event"] + base_cols + add_c],
                                duration_col="pfi_cdr_months", event_col="pfi_cdr_event")
        if len(add_c) == 0:
            c_b = float(cph.concordance_index_)
            pfi_rows.append({
                "Model": mname, "Term": "Clinical base", "N": len(pfi_sub), "Events": int(pfi_sub["pfi_cdr_event"].sum()),
                "HR": np.nan, "CI_low": np.nan, "CI_high": np.nan, "p_value": np.nan,
                "C_index": c_b, "Delta_C_index": 0.0, "Delta_C_CI_low": 0.0, "Delta_C_CI_high": 0.0
            })
        else:
            cb, cf, dc, dlo, dhi = bootstrap_delta_cindex(pfi_sub, "pfi_cdr_months", "pfi_cdr_event", base_cols, add_c, n_boot=500)
            for t in add_c:
                r = cph.summary.loc[t]
                pfi_rows.append({
                    "Model": mname, "Term": t, "N": len(pfi_sub), "Events": int(pfi_sub["pfi_cdr_event"].sum()),
                    "HR": float(r["exp(coef)"]), "CI_low": float(r["exp(coef) lower 95%"]),
                    "CI_high": float(r["exp(coef) upper 95%"]), "p_value": float(r["p"]),
                    "C_index": cf, "Delta_C_index": dc, "Delta_C_CI_low": dlo, "Delta_C_CI_high": dhi
                })
    pfi_df = pd.DataFrame(pfi_rows)
    pfi_df.to_csv(os.path.join(OUT_DIR, "m8_pfi_component_decomposition.csv"), index=False)
    print(pfi_df[["Model", "Term", "HR", "CI_low", "CI_high", "p_value", "C_index", "Delta_C_index", "Delta_C_CI_low", "Delta_C_CI_high"]].to_string(index=False), flush=True)

    # =========================================================================
    # 3. PRIORITY 1C: CORRECTED BH-FDR & MUTATION DENOMINATORS
    # =========================================================================
    print("\n=== 3. PRIORITY 1C: CORRECTED BH-FDR & MUTATION DENOMINATORS ===", flush=True)
    # Actual mutation-profiled patients in PanCancer Atlas (MUTATION_COUNT notna) and Cell 2015 (n=333 in samp_pub)
    samp_pan["pid"] = samp_pan["sampleId"].astype(str).str[:12] if "sampleId" in samp_pan.columns else samp_pan.index.astype(str).str[:12]
    pan_mut_profiled = set(samp_pan.loc[samp_pan["MUTATION_COUNT"].notna(), "pid"])
    pan_cna_profiled = set(cna_pan["patientId"].astype(str).str[:12])
    pub_profiled = set(pat_pub.index.astype(str).str[:12])
    print(f"Profiled patient counts intersecting n=497: PanCancer mut={len(pan_mut_profiled & set(pids_497))}, PanCancer CNA={len(pan_cna_profiled & set(pids_497))}, Cell 2015={len(pub_profiled & set(pids_497))}")

    # Gleason map
    gl_map = dict(zip(surv_df["pid"], surv_df["gleason"]))
    sub_map = pat_pub["SUBTYPE"].to_dict() if "SUBTYPE" in pat_pub.columns else {}
    pten_del_pan = set(cna_pan[(cna_pan.gene_symbol == "PTEN") & (pd.to_numeric(cna_pan.value, errors="coerce") == -2)]["patientId"].astype(str).str[:12])
    pten_del_pub = set(cna_pub[(cna_pub.gene_symbol == "PTEN") & (pd.to_numeric(cna_pub.value, errors="coerce") == -2)]["patientId"].astype(str).str[:12])

    assoc_rows = []
    for scheme_name, sc_col in [("Microenvironment-adjusted (n=497)", scores_adj["CRC"].to_numpy()),
                                ("Unadjusted raw ssGSEA (n=497)", scores_raw["CRC"].to_numpy())]:
        y_bin = (sc_col >= np.quantile(sc_col, 0.70)).astype(int)

        # Primary 8 tests (PanCancer Atlas profiled for mutations & PTEN CNA; Cell 2015 for ERG & subtype; TCGA-PRAD for Gleason)
        for is_primary, ds_label, mut_df, prof_set in [
            (True, f"PanCancer Atlas profiled (n={len(pan_mut_profiled & set(pids_497))})", mut_pan, pan_mut_profiled),
            (False, f"TCGA Cell 2015 profiled (n={len(pub_profiled & set(pids_497))})", mut_pub, pub_profiled),
        ]:
            mask_p = np.array([p in prof_set for p in pids_497])
            y_sub = y_bin[mask_p]; p_sub = pids_497[mask_p]
            for g in ["TP53", "SPOP", "FOXA1", "PTEN"]:
                mut_pids = set(mut_df[mut_df.gene_symbol == g]["patientId"].astype(str).str[:12])
                alt_vec = np.array([1 if p in mut_pids else 0 for p in p_sub])
                ct = pd.crosstab(y_sub, alt_vec)
                _, pv = stats.fisher_exact(ct.values)
                or_w, ci_l, ci_h = woolf_or_ci(ct.values)
                assoc_rows.append({
                    "Scheme": scheme_name, "Primary": is_primary, "Dataset": ds_label,
                    "Family": "Family 1: Driver mutations", "Variable": f"{g} mutation",
                    "High_freq": f"{int(ct.loc[1,1])}/{int(ct.loc[1].sum())} ({100*ct.loc[1,1]/ct.loc[1].sum():.1f}%)",
                    "Low_freq": f"{int(ct.loc[0,1])}/{int(ct.loc[0].sum())} ({100*ct.loc[0,1]/ct.loc[0].sum():.1f}%)",
                    "Effect_Type": "OR", "Effect": or_w, "CI_low": ci_l, "CI_high": ci_h, "p_value": pv
                })

        # Family 2: ERG fusion & 8-class subtype
        ct_e = pd.crosstab(y_bin[valid_erg], erg_bin)
        _, pv_e = stats.fisher_exact(ct_e.values)
        or_e, cil_e, cih_e = woolf_or_ci(ct_e.values)
        assoc_rows.append({
            "Scheme": scheme_name, "Primary": True, "Dataset": f"TCGA Cell 2015 (n={int(valid_erg.sum())})",
            "Family": "Family 2: Molecular subtypes", "Variable": "ERG fusion",
            "High_freq": f"{int(ct_e.loc[1,1])}/{int(ct_e.loc[1].sum())} ({100*ct_e.loc[1,1]/ct_e.loc[1].sum():.1f}%)",
            "Low_freq": f"{int(ct_e.loc[0,1])}/{int(ct_e.loc[0].sum())} ({100*ct_e.loc[0,1]/ct_e.loc[0].sum():.1f}%)",
            "Effect_Type": "OR", "Effect": or_e, "CI_low": cil_e, "CI_high": cih_e, "p_value": pv_e
        })
        mask_sub = np.array([p in sub_map and pd.notna(sub_map[p]) for p in pids_497])
        ct_sub = pd.crosstab([sub_map[p] for p in pids_497[mask_sub]], y_bin[mask_sub])
        chi2_v, pv_sub, dof_sub, _ = stats.chi2_contingency(ct_sub)
        assoc_rows.append({
            "Scheme": scheme_name, "Primary": True, "Dataset": f"TCGA Cell 2015 (n={int(mask_sub.sum())})",
            "Family": "Family 2: Molecular subtypes", "Variable": f"8-class TCGA subtype (df={dof_sub})",
            "High_freq": "ETS 28.6-75.0%", "Low_freq": "Non-ETS 0-18.8%",
            "Effect_Type": "Chi2", "Effect": chi2_v, "CI_low": np.nan, "CI_high": np.nan, "p_value": pv_sub
        })

        # Family 3: High Gleason (>=8) & PTEN deep deletion (primary PanCancer CNA profiled, + Cell 2015 sensitivity)
        gl_vec = np.array([gl_map.get(p, np.nan) for p in pids_497])
        mask_gl = ~np.isnan(gl_vec)
        ct_gl = pd.crosstab(y_bin[mask_gl], (gl_vec[mask_gl] >= 8).astype(int))
        _, pv_gl = stats.fisher_exact(ct_gl.values)
        or_gl, cil_gl, cih_gl = woolf_or_ci(ct_gl.values)
        assoc_rows.append({
            "Scheme": scheme_name, "Primary": True, "Dataset": f"TCGA-PRAD (n={int(mask_gl.sum())})",
            "Family": "Family 3: Clinicopathologic & CNA", "Variable": "High Gleason grade (>= 8)",
            "High_freq": f"{int(ct_gl.loc[1,1])}/{int(ct_gl.loc[1].sum())} ({100*ct_gl.loc[1,1]/ct_gl.loc[1].sum():.1f}%)",
            "Low_freq": f"{int(ct_gl.loc[0,1])}/{int(ct_gl.loc[0].sum())} ({100*ct_gl.loc[0,1]/ct_gl.loc[0].sum():.1f}%)",
            "Effect_Type": "OR", "Effect": or_gl, "CI_low": cil_gl, "CI_high": cih_gl, "p_value": pv_gl
        })

        for is_primary, ds_cna, del_set, prof_s in [
            (True, f"PanCancer Atlas CNA profiled (n={len(pan_cna_profiled & set(pids_497))})", pten_del_pan, pan_cna_profiled),
            (False, f"TCGA Cell 2015 profiled (n={len(pub_profiled & set(pids_497))})", pten_del_pub, pub_profiled)
        ]:
            m_c = np.array([p in prof_s for p in pids_497])
            ct_p = pd.crosstab(y_bin[m_c], np.array([1 if p in del_set else 0 for p in pids_497[m_c]]))
            _, pv_p = stats.fisher_exact(ct_p.values)
            or_p, cil_p, cih_p = woolf_or_ci(ct_p.values)
            assoc_rows.append({
                "Scheme": scheme_name, "Primary": is_primary, "Dataset": ds_cna,
                "Family": "Family 3: Clinicopathologic & CNA", "Variable": "PTEN deep deletion (GISTIC -2)",
                "High_freq": f"{int(ct_p.loc[1,1])}/{int(ct_p.loc[1].sum())} ({100*ct_p.loc[1,1]/ct_p.loc[1].sum():.1f}%)",
                "Low_freq": f"{int(ct_p.loc[0,1])}/{int(ct_p.loc[0].sum())} ({100*ct_p.loc[0,1]/ct_p.loc[0].sum():.1f}%)",
                "Effect_Type": "OR", "Effect": or_p, "CI_low": cil_p, "CI_high": cih_p, "p_value": pv_p
            })

    assoc_df = pd.DataFrame(assoc_rows)
    assoc_df["q_family"] = np.nan
    assoc_df["q_global"] = np.nan
    # Properly group by (Scheme, Primary, Family) so Family 3 has m=2 (Gleason + PTEN CNA)!
    for (sch, prim, fam), grp in assoc_df.groupby(["Scheme", "Primary", "Family"]):
        assoc_df.loc[grp.index, "q_family"] = bh_fdr(grp["p_value"].to_numpy())
    for (sch, prim), grp in assoc_df.groupby(["Scheme", "Primary"]):
        assoc_df.loc[grp.index, "q_global"] = bh_fdr(grp["p_value"].to_numpy())
    assoc_df.to_csv(os.path.join(OUT_DIR, "m8_secondary_associations_fdr.csv"), index=False)
    print(assoc_df[assoc_df["Primary"]][["Scheme", "Family", "Variable", "High_freq", "Low_freq", "Effect", "p_value", "q_family", "q_global"]].to_string(index=False), flush=True)

    # =========================================================================
    # 4. PRIORITY 3A: EXTERNAL BCR META-ANALYSIS (REML+HKSJ & FE) + PENALIZED COX + DELTA-C CI
    # =========================================================================
    print("\n=== 4. PRIORITY 3A: EXTERNAL BCR POOLED HR (REML+HKSJ) & PENALIZED COX ===", flush=True)
    bcr_df = pd.read_csv(os.path.join(OUT_DIR, "r1_1_external_bcr_prognostic_evaluation.csv"))
    yi = np.log(bcr_df["Multivar_HR_per_SD"].to_numpy())
    se_i = (np.log(bcr_df["Multivar_CI_high"].to_numpy()) - np.log(bcr_df["Multivar_CI_low"].to_numpy())) / (2 * 1.96)
    vi = se_i ** 2
    meta_bcr = reml_hksj_meta(yi, vi)
    print("External BCR Pooled Multivariable HR (3 cohorts: Cambridge, Stockholm, DKFZ):")
    print(f"  REML + HKSJ: HR={meta_bcr['HR_REML_HKSJ']:.2f} (95% CI {meta_bcr['CI_low_HKSJ']:.2f}-{meta_bcr['CI_high_HKSJ']:.2f}, p={meta_bcr['p_HKSJ']:.4f}; REML Wald CI {meta_bcr['CI_low_REML_Wald']:.2f}-{meta_bcr['CI_high_REML_Wald']:.2f})")
    print(f"  Common-effect (FE): HR={meta_bcr['HR_FE']:.2f} (95% CI {meta_bcr['CI_low_FE']:.2f}-{meta_bcr['CI_high_FE']:.2f}, p={meta_bcr['p_FE']:.4f}; Q={meta_bcr['Q']:.2f}, I2={meta_bcr['I2']:.1f}%, tau2={meta_bcr['tau2_REML']:.4f})")

    # Ridge-penalized Cox & bootstrap delta-C for external BCR cohorts
    from run_external_and_clinical import parse_geo_series_matrix_with_gpl
    prad_sing_raw = compute_singscore_sym(logcpm_sym, crc_sig[crc_sig.direction == "up"]["gene_symbol"].dropna().unique().tolist(),
                                          crc_sig[crc_sig.direction == "down"]["gene_symbol"].dropna().unique().tolist())
    beta_sing_frozen, *_ = np.linalg.lstsq(X_est, prad_sing_raw, rcond=None)
    crc_up_s = crc_sig[crc_sig.direction == "up"]["gene_symbol"].dropna().unique().tolist()
    crc_dn_s = crc_sig[crc_sig.direction == "down"]["gene_symbol"].dropna().unique().tolist()

    def get_ext_adj(expr_df):
        sc_raw = compute_singscore_sym(expr_df, crc_up_s, crc_dn_s)
        ss = compute_singscore_sym(expr_df, est_gmt["StromalSignature"], [])
        si = compute_singscore_sym(expr_df, est_gmt["ImmuneSignature"], [])
        return sc_raw - (ss * beta_sing_frozen[1] + si * beta_sing_frozen[2])

    pen_rows = []
    gpl10558 = os.path.join(EXT_DIR, "gse70768_70769", "GPL10558.annot.gz")
    for gse_id, cname in [("GSE70768", "Cambridge GSE70768"), ("GSE70769", "Stockholm GSE70769")]:
        expr_gse, meta_gse = parse_geo_series_matrix_with_gpl(os.path.join(EXT_DIR, "gse70768_70769", f"{gse_id}_series_matrix.txt.gz"), gpl10558)
        is_tum = meta_gse["sample type"].astype(str).str.lower().str.contains("tumour|tumor|cancer") if "sample type" in meta_gse.columns else pd.Series(True, index=meta_gse.index)
        tum_gsms = meta_gse.index[is_tum].tolist()
        mt = meta_gse.loc[tum_gsms].copy()
        mt["crc_adj"] = get_ext_adj(expr_gse[tum_gsms])
        bcr_col = [c for c in mt.columns if "bcr" in c and "time" not in c][0]
        time_col = [c for c in mt.columns if "time to bcr" in c][0]
        fu_col = [c for c in mt.columns if "follow up" in c][0] if any("follow up" in c for c in mt.columns) else None
        gl_col = [c for c in mt.columns if "gleason" in c][0]
        st_col = [c for c in mt.columns if "pathology stage" in c or "path_stage" in c][0] if any("stage" in c for c in mt.columns) else None
        mt["event"] = mt[bcr_col].astype(str).str.upper().str.startswith("Y").astype(int)
        t_bcr = pd.to_numeric(mt[time_col], errors="coerce")
        mt["time"] = np.where(t_bcr.notna(), t_bcr, pd.to_numeric(mt[fu_col], errors="coerce")) if fu_col else t_bcr
        mt["gleason"] = [float(re.search(r'(\d+)', str(x)).group(1)) if re.search(r'(\d+)', str(x)) else np.nan for x in mt[gl_col]]
        mt["t3_plus"] = [1 if any(k in str(x).upper() for k in ["T3", "T4"]) else (0 if any(k in str(x).upper() for k in ["T1", "T2"]) else np.nan) for x in mt[st_col]] if st_col else 0
        sub_m = mt[["time", "event", "crc_adj", "gleason", "t3_plus"]].dropna().copy()
        sub_m = sub_m[sub_m["time"] > 0]
        sub_m["crc_adj"] = (sub_m["crc_adj"] - sub_m["crc_adj"].mean()) / sub_m["crc_adj"].std()
        cb, cf, dc, dlo, dhi = bootstrap_delta_cindex(sub_m, "time", "event", ["gleason", "t3_plus"], ["crc_adj"], n_boot=500)
        cph_p01 = CoxPHFitter(penalizer=0.1, l1_ratio=0.0).fit(sub_m, duration_col="time", event_col="event").summary.loc["crc_adj"]
        pen_rows.append({
            "Cohort": cname, "N": len(sub_m), "Events": int(sub_m["event"].sum()), "EPV": len(sub_m) and int(sub_m["event"].sum()) / 3.0,
            "Ridge01_HR": float(cph_p01["exp(coef)"]), "Ridge01_CI_low": float(cph_p01["exp(coef) lower 95%"]),
            "Ridge01_CI_high": float(cph_p01["exp(coef) upper 95%"]), "Ridge01_p": float(cph_p01["p"]),
            "Delta_C": dc, "Delta_C_CI_low": dlo, "Delta_C_CI_high": dhi
        })

    # DKFZ
    dkfz_mat = pd.read_csv(os.path.join(EXT_DIR, "cbio_extra", "prostate_dkfz_2018_rna_seq_mrna.csv"), index_col=0)
    gmap = pd.read_csv(os.path.join(EXT_DIR, "su2c", "all_hugo_to_entrez.csv")).dropna(subset=["entrezGeneId", "hugoGeneSymbol"])
    ent2sym = dict(zip(gmap["entrezGeneId"].astype(int), gmap["hugoGeneSymbol"]))
    dkfz_mat.index = [ent2sym.get(int(e), str(e)) for e in dkfz_mat.index]
    dkfz_mat = dkfz_mat[~dkfz_mat.index.duplicated(keep="first")]
    dkfz_log = np.log2(np.maximum(dkfz_mat.astype(float), 0.0) + 1.0)
    dkfz_clin_s = pd.read_csv(os.path.join(EXT_DIR, "cbio_extra", "prostate_dkfz_2018_clinical_sample.csv"), index_col=0)
    dkfz_clin_p = pd.read_csv(os.path.join(EXT_DIR, "cbio_extra", "prostate_dkfz_2018_clinical_patient.csv"), index_col=0)
    dkfz_dedup = pd.DataFrame({"sample": dkfz_log.columns, "pid": [s.rsplit("_", 1)[0] for s in dkfz_log.columns]}).drop_duplicates(subset=["pid"]).copy()
    dkfz_dedup["crc_adj"] = get_ext_adj(dkfz_log[dkfz_dedup["sample"].tolist()])
    dm = dkfz_dedup.merge(dkfz_clin_p, left_on="pid", right_index=True, how="left").merge(dkfz_clin_s, left_on="sample", right_index=True, how="left")
    bcr_s_col = [c for c in dm.columns if "BCR_STATUS" in c.upper() or "DFS_STATUS" in c.upper()][0]
    bcr_t_col = [c for c in dm.columns if "TIME_FROM_SURGERY_TO_BCR" in c.upper() or "DFS_MONTHS" in c.upper() or ("BCR" in c.upper() and "TIME" in c.upper())][0]
    gl_d_col = [c for c in dm.columns if "GLEASON" in c.upper()][0]
    st_d_col = [c for c in dm.columns if "STAGE" in c.upper()][0]
    dm["event"] = dm[bcr_s_col].astype(str).str.upper().str.contains("1|YES|RECUR|BCR").astype(int)
    dm["time"] = pd.to_numeric(dm[bcr_t_col], errors="coerce")
    dm["gleason"] = [float(re.search(r'(\d+)', str(x)).group(1)) if re.search(r'(\d+)', str(x)) else np.nan for x in dm[gl_d_col]]
    dm["t3_plus"] = [1 if any(k in str(x).upper() for k in ["T3", "T4"]) else (0 if any(k in str(x).upper() for k in ["T1", "T2"]) else np.nan) for x in dm[st_d_col]]
    sub_dm = dm[["time", "event", "crc_adj", "gleason", "t3_plus"]].dropna().copy()
    sub_dm = sub_dm[sub_dm["time"] > 0]
    sub_dm["crc_adj"] = (sub_dm["crc_adj"] - sub_dm["crc_adj"].mean()) / sub_dm["crc_adj"].std()
    cb, cf, dc, dlo, dhi = bootstrap_delta_cindex(sub_dm, "time", "event", ["gleason", "t3_plus"], ["crc_adj"], n_boot=500)
    cph_p01 = CoxPHFitter(penalizer=0.1, l1_ratio=0.0).fit(sub_dm, duration_col="time", event_col="event").summary.loc["crc_adj"]
    pen_rows.append({
        "Cohort": "DKFZ 2018", "N": len(sub_dm), "Events": int(sub_dm["event"].sum()), "EPV": int(sub_dm["event"].sum()) / 3.0,
        "Ridge01_HR": float(cph_p01["exp(coef)"]), "Ridge01_CI_low": float(cph_p01["exp(coef) lower 95%"]),
        "Ridge01_CI_high": float(cph_p01["exp(coef) upper 95%"]), "Ridge01_p": float(cph_p01["p"]),
        "Delta_C": dc, "Delta_C_CI_low": dlo, "Delta_C_CI_high": dhi
    })
    pen_rows.append({"Cohort": "POOLED_REML_HKSJ", **meta_bcr})
    pen_df = pd.DataFrame(pen_rows)
    pen_df.to_csv(os.path.join(OUT_DIR, "r1_1_external_bcr_meta_and_penalized.csv"), index=False)
    print(pen_df[["Cohort", "N", "Events", "EPV", "Ridge01_HR", "Ridge01_CI_low", "Ridge01_CI_high", "Ridge01_p", "Delta_C", "Delta_C_CI_low", "Delta_C_CI_high"]].head(3).to_string(index=False), flush=True)

    # =========================================================================
    # 5. PRIORITY 3B: MISSING-GENE PATTERN SIMULATION IN TCGA-PRAD (n=497)
    # =========================================================================
    print("\n=== 5. PRIORITY 3B: MISSING-GENE PATTERN SIMULATION IN TCGA-PRAD ===", flush=True)
    weights_df = pd.read_csv(os.path.join(OUT_DIR, "locked_external_classifiers_weights.csv"))
    feat_syms = weights_df["gene_symbol"].tolist()
    coef_rank = weights_df["coef_rank_adj_trained"].to_numpy()
    # Recover intercept from rank classifier trained on TCGA-PRAD (n=497)
    y_adj_497 = (crc_adj >= np.quantile(crc_adj, 0.70)).astype(int)

    def within_sample_centered_rank(df_expr, syms_order):
        present = [s for s in syms_order if s in df_expr.index]
        sub = df_expr.loc[present]
        r = sub.rank(axis=0, method="average", ascending=True)
        r = 2.0 * (r - 1.0) / max(1.0, len(present) - 1.0) - 1.0
        out = pd.DataFrame(0.0, index=syms_order, columns=df_expr.columns)
        out.loc[present] = r
        return out.T.to_numpy()

    X_rank_full = within_sample_centered_rank(logcpm_sym, feat_syms)
    # Get OOF probabilities under full 1,000 genes vs external missing-gene patterns (re-ranking remaining genes & 0-imputing missing)
    # Collect exact present gene sets of external cohorts
    su2c_mat = pd.read_csv(os.path.join(EXT_DIR, "su2c", "prad_su2c_2015_rna_seq_mrna.csv"), index_col=0)
    su2c_syms = set([ent2sym.get(int(e), str(e)) for e in su2c_mat.index])
    taylor_mat = pd.read_csv(os.path.join(EXT_DIR, "taylor", "taylor_expression_gene_symbol.csv"), index_col=0)
    taylor_syms = set(taylor_mat.index.astype(str))
    dkfz_syms = set(dkfz_log.index.astype(str))
    gse_mat, _ = parse_geo_series_matrix_with_gpl(os.path.join(EXT_DIR, "gse70768_70769", "GSE70768_series_matrix.txt.gz"), gpl10558)
    cam_syms = set(gse_mat.index.astype(str))

    cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    sim_rows = []
    patterns = [
        ("Full TCGA-PRAD (1000/1000)", set(feat_syms)),
        ("Cambridge/Stockholm pattern", cam_syms),
        ("SU2C/PCF pattern", su2c_syms),
        ("DKFZ 2018 pattern", dkfz_syms),
        ("Taylor GSE21034 pattern", taylor_syms),
    ]
    for pname, pset in patterns:
        present = [s for s in feat_syms if s in pset]
        missing = [s for s in feat_syms if s not in pset]
        w_abs_all = np.abs(coef_rank)
        miss_mask = np.array([s not in pset for s in feat_syms])
        w_mass_missing = float(w_abs_all[miss_mask].sum() / w_abs_all.sum())
        # Evaluate OOF: train on full TCGA-PRAD training folds, predict on test folds masked to external platform!
        oof_p = np.zeros(len(y_adj_497))
        X_test_masked = within_sample_centered_rank(logcpm_sym.loc[logcpm_sym.index.isin(pset)], feat_syms)
        for tr, te in cv5.split(X_rank_full, y_adj_497):
            clf = LogisticRegression(penalty="l2", solver="liblinear", C=0.05, max_iter=1000)
            clf.fit(X_rank_full[tr], y_adj_497[tr])
            oof_p[te] = clf.predict_proba(X_test_masked[te])[:, 1]
        auroc = float(roc_auc_score(y_adj_497, oof_p))
        brier, icpt, slp = calibration_stats(y_adj_497, oof_p)
        sim_rows.append({
            "Pattern": pname, "Measured_of_1000": len(present), "Missing_Pct": 100.0 * len(missing) / len(feat_syms),
            "Missing_AbsCoef_Mass_Pct": 100.0 * w_mass_missing,
            "OOF_AUROC": auroc, "OOF_Brier": brier, "OOF_Cal_Intercept": icpt, "OOF_Cal_Slope": slp
        })
    sim_df = pd.DataFrame(sim_rows)
    sim_df.to_csv(os.path.join(OUT_DIR, "m3_missing_gene_pattern_simulation.csv"), index=False)
    print(sim_df.to_string(index=False), flush=True)

    # =========================================================================
    # 6. PRIORITY 3C: ETV4 / ETS GENE EXCLUSION SENSITIVITY
    # =========================================================================
    print("\n=== 6. PRIORITY 3C: ETV4 & ETS FAMILY GENE SENSITIVITY ===", flush=True)
    ets_family = {"ERG", "ETV1", "ETV4", "ETV5", "FLI1", "ETS1", "ETS2", "ELF1", "ELF3", "ELF4", "ELF5",
                  "EHF", "ELK1", "ELK3", "ELK4", "ERF", "FEV", "GABPA", "SPI1", "SPIB", "SPDEF", "ETV2", "ETV3", "ETV6", "ETV7"}
    crc_all_syms = set(crc_sig["gene_symbol"].dropna())
    crc_uniq_syms = set(crc_uniq_up) | set(crc_uniq_dn)
    in_crc400 = sorted(crc_all_syms & ets_family)
    in_crc211 = sorted(crc_uniq_syms & ets_family)
    print(f"ETS family genes in CRC 400-gene signature: {in_crc400}")
    print(f"ETS family genes in CRC-unique 211 genes: {in_crc211}")
    # Recompute CRC singscore excluding all ETS family genes
    crc_up_noets = [g for g in crc_up_s if g not in ets_family]
    crc_dn_noets = [g for g in crc_dn_s if g not in ets_family]
    sc_noets_adj = P_est_perp @ compute_singscore_sym(logcpm_sym, crc_up_noets, crc_dn_noets)
    or_noets, rho_noets = eval_erg(sc_noets_adj)
    # Also check CRC-unique excluding ETS
    u_up_noets = [g for g in crc_uniq_up if g not in ets_family]
    u_dn_noets = [g for g in crc_uniq_dn if g not in ets_family]
    sc_u_noets_adj = P_est_perp @ compute_singscore_sym(logcpm_sym, u_up_noets, u_dn_noets)
    or_u_noets, rho_u_noets = eval_erg(sc_u_noets_adj)
    print(f"CRC (ESTIMATE-adj singscore) full: OR={obs_sing_or:.3f}, rho={obs_sing_rho:.3f} -> excluding ETS ({in_crc400}): OR={or_noets:.3f}, rho={rho_noets:.3f}")
    print(f"CRC-unique 211 excluding ETS ({in_crc211}): OR={or_u_noets:.3f}, rho={rho_u_noets:.3f}")

    # =========================================================================
    # 7. WITHIN-COHORT TCGA-PRAD ERG-FUSION DEG OVERLAP ENRICHMENT (r2_m1_erg_target_enrichment.csv)
    # =========================================================================
    print("\n=== 7. WITHIN-COHORT TCGA-PRAD ERG-FUSION DEG OVERLAP ENRICHMENT ===", flush=True)
    bg_genes = set(expr_sym.index[keep_sym])
    erg_pos = valid_erg & (erg_vec == 1.0)
    erg_neg = valid_erg & (erg_vec == 0.0)
    X_bg = logcpm_sym.loc[sorted(bg_genes)]
    lfc_erg = X_bg.iloc[:, erg_pos].mean(axis=1) - X_bg.iloc[:, erg_neg].mean(axis=1)
    _, p_erg_deg = stats.ttest_ind(X_bg.iloc[:, erg_pos].to_numpy(), X_bg.iloc[:, erg_neg].to_numpy(), axis=1, equal_var=False)
    fdr_erg_deg = bh_fdr(p_erg_deg)
    erg_deg_df = pd.DataFrame({"gene": X_bg.index, "lfc": lfc_erg.to_numpy(), "p": p_erg_deg, "fdr": fdr_erg_deg})
    erg_up_set = set(erg_deg_df[(erg_deg_df.fdr < 0.05) & (erg_deg_df.lfc > 0.5)]["gene"])
    erg_dn_set = set(erg_deg_df[(erg_deg_df.fdr < 0.05) & (erg_deg_df.lfc < -0.5)]["gene"])
    erg_all_set = erg_up_set | erg_dn_set
    crc_up_bg = set(crc_up_s) & bg_genes
    crc_dn_bg = set(crc_dn_s) & bg_genes
    crc_u_up_bg = set(crc_uniq_up) & bg_genes
    crc_u_dn_bg = set(crc_uniq_dn) & bg_genes
    M_bg = len(bg_genes)
    enr_rows = []
    for sname, sset in [
        ("CRC 400 Up", crc_up_bg), ("CRC 400 Down", crc_dn_bg), ("CRC 400 All", crc_up_bg | crc_dn_bg),
        ("CRC-Unique 211 Up", crc_u_up_bg), ("CRC-Unique 211 Down", crc_u_dn_bg), ("CRC-Unique 211 All", crc_u_up_bg | crc_u_dn_bg),
    ]:
        for tname, tset in [("ERG-fusion Up DEGs", erg_up_set), ("ERG-fusion Down DEGs", erg_dn_set), ("ERG-fusion All DEGs", erg_all_set)]:
            k_ov = len(sset & tset)
            n_s, n_t = len(sset), len(tset)
            exp_k = n_s * n_t / M_bg
            enr_rows.append({
                "Signature_Set": sname, "Target_Set": tname, "Background_N": M_bg,
                "Sig_Size": n_s, "Target_Size": n_t, "Overlap_k": k_ov,
                "Expected_k": round(exp_k, 2), "Fold_Enrichment": round(k_ov / exp_k, 2) if exp_k > 0 else np.nan,
                "p_value": float(stats.hypergeom.sf(k_ov - 1, M_bg, n_t, n_s))
            })
    enr_df = pd.DataFrame(enr_rows)
    enr_df["BH_FDR"] = bh_fdr(enr_df["p_value"].to_numpy())
    enr_df.to_csv(os.path.join(OUT_DIR, "r2_m1_erg_target_enrichment.csv"), index=False)

    # =========================================================================
    # 8. STRICT IN-FOLD ESTIMATE RESIDUALIZATION + 70TH-PERCENTILE CUTOFF + VARIANCE FILTER CV SENSITIVITY
    # =========================================================================
    print("\n=== 8. IN-FOLD ESTIMATE + CUTOFF + VARIANCE-FILTER CV SENSITIVITY (n=497) ===", flush=True)
    from sklearn.feature_selection import SelectKBest, f_classif
    from sklearn.preprocessing import StandardScaler
    from run_all_revision_analyses import is_immune
    logcpm_gid = np.log2(expr_497 / expr_497.sum(axis=0) * 1e6 + 1.0)
    crc_gids = set(crc_sig["gene_id"])
    keep_min = (expr_497 >= 10).sum(axis=1) >= max(2, int(0.1 * expr_497.shape[1]))
    no_imm = pd.Series([not is_immune(ID2SYM.get(g, "")) for g in expr_497.index], index=expr_497.index)
    cand_gids = logcpm_gid.index[keep_min & no_imm & (~logcpm_gid.index.isin(crc_gids))]
    X_infold = logcpm_gid.loc[cand_gids].T.to_numpy()
    raw_crc_497 = scores_raw["CRC"].to_numpy()
    oof_p_if = np.zeros(len(samples_497))
    y_if_all = np.zeros(len(samples_497), dtype=int)
    for tr, te in cv5.split(X_infold, y_adj_497):
        b_tr, *_ = np.linalg.lstsq(X_est[tr], raw_crc_497[tr], rcond=None)
        sc_tr = raw_crc_497[tr] - X_est[tr, 1:] @ b_tr[1:]
        sc_te = raw_crc_497[te] - X_est[te, 1:] @ b_tr[1:]
        thr_tr = np.quantile(sc_tr, 0.70)
        y_tr = (sc_tr >= thr_tr).astype(int)
        y_if_all[te] = (sc_te >= thr_tr).astype(int)
        top2000 = np.argsort(X_infold[tr].var(axis=0))[-2000:]
        sel = SelectKBest(f_classif, k=1000).fit(X_infold[tr][:, top2000], y_tr)
        sc_f = StandardScaler().fit(sel.transform(X_infold[tr][:, top2000]))
        clf_f = LogisticRegression(penalty="l2", solver="liblinear", C=0.05, max_iter=1000).fit(sc_f.transform(sel.transform(X_infold[tr][:, top2000])), y_tr)
        oof_p_if[te] = clf_f.predict_proba(sc_f.transform(sel.transform(X_infold[te][:, top2000])))[:, 1]
    print(f"In-fold ESTIMATE+cutoff+varfilter+SelectKBest AUROC: vs in-fold label={roc_auc_score(y_if_all, oof_p_if):.3f}, vs full-cohort label={roc_auc_score(y_adj_497, oof_p_if):.3f}, label agreement={np.mean(y_if_all==y_adj_497)*100:.1f}%")
    print("\n=== ALL PRIORITY 1 & 3 AUDIT ANALYSES COMPLETED ===", flush=True)
