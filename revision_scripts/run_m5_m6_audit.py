import os
import re
import numpy as np
import pandas as pd
from scipy import stats

_HERE = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.abspath(os.path.join(_HERE, "..", "..")) if os.path.basename(_HERE) == "revision_scripts" else _HERE
REC_DIR = os.path.join(BASE_DIR, "data", "recount3")
OUT_DIR = os.path.join(BASE_DIR, "revision_results")
REPO_DIR = os.path.join(BASE_DIR, "repo") if os.path.exists(os.path.join(BASE_DIR, "repo")) else os.path.abspath(os.path.join(_HERE, ".."))
os.makedirs(OUT_DIR, exist_ok=True)

ANN = pd.read_csv(os.path.join(REC_DIR, "g026_gene_map.csv")).set_index("gene_id")
ID2SYM = ANN["gene_symbol"].to_dict()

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

def audit_tcga_prad_deduplication():
    print("=== M6: TCGA-PRAD Sample & Patient Audit ===", flush=True)
    counts, clin = load_recount3_scaled("PRAD", "tcga")
    st_col = "tcga.gdc_cases.samples.sample_type"
    print("All PRAD sample types in recount3:")
    print(clin[st_col].value_counts(dropna=False))

    pt = clin[clin[st_col] == "Primary Tumor"].copy()
    sub_id_col = "tcga.gdc_cases.submitter_id" # patient barcode TCGA-XX-XXXX
    samp_bar_col = "tcga.gdc_cases.samples.submitter_id" # sample barcode TCGA-XX-XXXX-01A
    aliq_bar_col = "tcga.cgc_sample_id" if "tcga.cgc_sample_id" in pt.columns else samp_bar_col

    print(f"Total Primary Tumor samples: {len(pt)}")
    print(f"Unique patient barcodes ({sub_id_col}): {pt[sub_id_col].nunique()}")
    if samp_bar_col in pt.columns:
        print(f"Unique sample barcodes ({samp_bar_col}): {pt[samp_bar_col].nunique()}")

    # Check duplicated patients
    dup_pids = pt[pt.duplicated(subset=[sub_id_col], keep=False)].sort_values(sub_id_col)
    print(f"Samples belonging to patients with >1 Primary Tumor sample: {len(dup_pids)} across {dup_pids[sub_id_col].nunique()} patients")
    cols_show = [c for c in [sub_id_col, samp_bar_col, "recount_qc.star.all_mapped_reads", "recount_qc.bc_auc.all_reads_all_bases"] if c in dup_pids.columns]
    print(dup_pids[cols_show].to_string())

    # Deduplication rule: prefer -01A over -01B, then highest mapped reads / AUC
    pt["sample_vial"] = pt[samp_bar_col].astype(str).str.extract(r"-(\d+[A-Z])$")[0].fillna("99Z")
    pt["lib_size"] = counts[pt.index].sum(axis=0).values
    pt_sorted = pt.sort_values(by=[sub_id_col, "sample_vial", "lib_size"], ascending=[True, True, False])
    pt_dedup = pt_sorted.drop_duplicates(subset=[sub_id_col], keep="first")
    print(f"Deduplicated Primary Tumor patients: {len(pt_dedup)}", flush=True)

    pt[[sub_id_col, samp_bar_col, "sample_vial", "lib_size"]].to_csv(os.path.join(OUT_DIR, "prad_505_sample_audit.csv"))
    pt_dedup[[sub_id_col, samp_bar_col, "sample_vial", "lib_size"]].to_csv(os.path.join(OUT_DIR, "prad_497_dedup_patients.csv"))
    return counts, clin, pt, pt_dedup

def limma_voom_de(counts_mat, group_is_tumor, block_ids=None, paired=False):
    """
    Python implementation of Law et al. (2014) limma-voom with empirical Bayes moderated t-statistics.
    Supports unpaired design, paired design (fixed patient effects), or duplicateCorrelation approximation.
    """
    from scipy.interpolate import UnivariateSpline
    G, N = counts_mat.shape
    lib_size = counts_mat.sum(axis=0)
    y = np.log2((counts_mat + 0.5) / (lib_size[None, :] + 1.0) * 1e6)

    # Design matrix X
    t_num = group_is_tumor.astype(float)
    if paired and block_ids is not None:
        # Paired design: intercept + tumor + patient indicators
        uniq_b = sorted(set(block_ids))
        B = len(uniq_b)
        b_map = {b: i for i, b in enumerate(uniq_b)}
        X = np.zeros((N, 1 + B), dtype=float)
        X[:, 0] = t_num # col 0 is Tumor vs Normal contrast!
        for idx_s, b in enumerate(block_ids):
            X[idx_s, 1 + b_map[b]] = 1.0
    else:
        # Unpaired: col 0 is Tumor effect, col 1 is intercept
        X = np.column_stack([t_num, np.ones(N, dtype=float)])

    # Step 1: OLS fit on y
    # Solve X_pinv
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = (XtX_inv @ X.T @ y.T).T # G x p
    fitted = beta @ X.T # G x N
    resid = y - fitted
    df_resid = N - np.linalg.matrix_rank(X)
    s2 = np.sum(resid ** 2, axis=1) / max(1, df_resid)
    sy = np.sqrt(np.sqrt(np.maximum(s2, 1e-12))) # sqrt(residual SD)

    # Mean log-count r_bar
    r_bar = y.mean(axis=1) + np.log2(np.exp(np.mean(np.log(lib_size + 1.0)))) - np.log2(1e6)

    # Lowess / spline trend of sy on r_bar
    order = np.argsort(r_bar)
    r_sorted = r_bar[order]
    sy_sorted = sy[order]
    # Moving average smoothing (span ~ 0.5) to replicate lowess robustly
    win = max(50, int(0.3 * G))
    kernel = np.ones(win) / win
    sy_smooth = np.convolve(np.pad(sy_sorted, (win//2, win - 1 - win//2), mode='edge'), kernel, mode='valid')

    # Predicted count log-size per observation: fitted_r = fitted + log2(lib_size + 1) - log2(1e6)
    fitted_r = fitted + np.log2(lib_size[None, :] + 1.0) - np.log2(1e6)
    pred_sy = np.interp(fitted_r.ravel(), r_sorted, sy_smooth).reshape(G, N)
    w = 1.0 / np.maximum(pred_sy ** 4, 1e-8) # precision weights = 1 / s^2

    # Step 2: Weighted Least Squares per gene
    logFC = np.empty(G)
    se_unmod = np.empty(G)
    s2_w = np.empty(G)

    if not paired:
        # Fast vectorized WLS for 2-column X = [t, 1]
        w_sum = w.sum(axis=1)
        wt_sum = (w * t_num[None, :]).sum(axis=1)
        wtt_sum = (w * (t_num[None, :] ** 2)).sum(axis=1)
        wy_sum = (w * y).sum(axis=1)
        wty_sum = (w * t_num[None, :] * y).sum(axis=1)
        det = np.maximum(wtt_sum * w_sum - wt_sum ** 2, 1e-12)
        b0 = (w_sum * wty_sum - wt_sum * wy_sum) / det
        b1 = (-wt_sum * wty_sum + wtt_sum * wy_sum) / det
        fit_w = b0[:, None] * t_num[None, :] + b1[:, None]
        s2_w = (w * ((y - fit_w) ** 2)).sum(axis=1) / df_resid
        v_cov00 = w_sum / det # unscaled variance of b0
        logFC = b0
    else:
        v_cov00 = np.empty(G)
        for g in range(G):
            wg = w[g]
            Xw = X * np.sqrt(wg)[:, None]
            yw = y[g] * np.sqrt(wg)
            XtX_i = np.linalg.pinv(Xw.T @ Xw)
            bg = XtX_i @ (Xw.T @ yw)
            rw = yw - Xw @ bg
            s2_w[g] = np.sum(rw ** 2) / df_resid
            v_cov00[g] = XtX_i[0, 0]
            logFC[g] = bg[0]

    # Empirical Bayes moderation of s2_w (Smyth 2004)
    valid = s2_w > 1e-10
    z_eb = np.log(s2_w[valid])
    # Estimate d0 and s0^2 via moments of log-variances
    from scipy.special import polygamma
    e_z = z_eb.mean()
    var_z = z_eb.var()
    trigamma_df = polygamma(1, df_resid / 2.0)
    trigamma_d0 = max(var_z - trigamma_df, 1e-4)
    # Approximate inverse trigamma: polygamma(1, x) ~ 1/x + 1/(2x^2) => x ~ 1/y + 0.5
    d0 = min(100.0, max(1.0, 2.0 * (1.0 / trigamma_d0 + 0.5)))
    from scipy.special import digamma
    s02 = np.exp(e_z - digamma(df_resid / 2.0) + digamma(d0 / 2.0) - np.log(d0 / df_resid))

    s2_post = (d0 * s02 + df_resid * s2_w) / (d0 + df_resid)
    se_mod = np.sqrt(s2_post * v_cov00)
    t_mod = logFC / se_mod
    p_mod = 2.0 * stats.t.sf(np.abs(t_mod), df=d0 + df_resid)
    return logFC, se_mod, p_mod

def run_crc_de_and_meta_sensitivity():
    print("\n=== M5: CRC Differential Expression & Meta-Analysis Sensitivity ===", flush=True)
    cohorts = ["COAD", "READ", "SRP029880"]
    de_welch = {}
    de_voom = {}
    de_voom_paired = {}

    for c in cohorts:
        src = "tcga" if c in ("COAD", "READ") else "sra"
        cnt, clin = load_recount3_scaled(c, src)
        if c in ("COAD", "READ"):
            st = clin["tcga.gdc_cases.samples.sample_type"].astype(str)
            lab = np.where(st == "Primary Tumor", "Tumor", np.where(st == "Solid Tissue Normal", "Normal", "Other"))
            pids = clin["tcga.gdc_cases.submitter_id"].astype(str).values
        else:
            att = clin["sra.sample_attributes"].astype(str).str.lower()
            lab = np.where(att.str.contains("primary colorectal cancer"), "Tumor",
                  np.where(att.str.contains("normal colon|normal-looking", regex=True), "Normal", "Other"))
            title = clin["sra.sample_title"].astype(str)
            pids = [re.search(r'(AMC_\d+)', str(x), re.I).group(1).upper() if re.search(r'(AMC_\d+)', str(x), re.I) else str(i) for i, x in enumerate(title)]

        mask = np.isin(lab, ["Tumor", "Normal"])
        samples = clin.index[mask]
        y = lab[mask]
        p_sub = np.array(pids)[mask]
        expr = cnt[samples].values.astype(float)

        # Low-expression filter
        min_s = max(2, int(0.1 * len(samples)))
        keep = (expr >= 10).sum(axis=1) >= min_s
        expr = expr[keep]
        gid = cnt.index[keep]

        # Check paired patients
        df_p = pd.DataFrame({"pid": p_sub, "y": y, "sample": samples})
        t_pids = set(df_p[df_p.y == "Tumor"]["pid"])
        n_pids = set(df_p[df_p.y == "Normal"]["pid"])
        paired_pids = t_pids & n_pids
        print(f"[{c}] Tumor={int((y=='Tumor').sum())}, Normal={int((y=='Normal').sum())}, Unique patients={len(set(p_sub))}, Matched T-N pairs={len(paired_pids)}, Genes tested={len(gid)}", flush=True)

        # 1. Original Welch t-test on log2(CPM + 1)
        libsize = expr.sum(axis=0)
        logcpm = np.log2(expr / libsize * 1e6 + 1.0)
        t_idx = (y == "Tumor"); n_idx = (y == "Normal")
        Xt = logcpm[:, t_idx]; Xn = logcpm[:, n_idx]
        lfc = Xt.mean(axis=1) - Xn.mean(axis=1)
        tstat, pval = stats.ttest_ind(Xt, Xn, axis=1, equal_var=False)
        with np.errstate(divide="ignore", invalid="ignore"):
            se = np.abs(lfc / tstat)
        se = np.where(np.isfinite(se) & (se > 0), se, np.nan)
        de_welch[c] = pd.DataFrame({"gene_id": gid, "logFC": lfc, "SE": se, "P": pval}).dropna(subset=["SE"])

        # 2. limma-voom (unpaired for COAD/READ, paired for SRP029880)
        is_paired = (c == "SRP029880" and len(paired_pids) == 18)
        lfc_v, se_v, p_v = limma_voom_de(expr, t_idx, block_ids=p_sub if is_paired else None, paired=is_paired)
        de_voom[c] = pd.DataFrame({"gene_id": gid, "logFC": lfc_v, "SE": se_v, "P": p_v}).dropna(subset=["SE"])

        # 3. Matched-pairs only sensitivity in COAD/READ + paired SRP029880
        pair_mask = np.isin(p_sub, list(paired_pids))
        # Keep 1 T and 1 N per paired patient
        df_pm = df_p[pair_mask].drop_duplicates(subset=["pid", "y"])
        valid_p = df_pm.groupby("pid").size()
        valid_p = set(valid_p[valid_p == 2].index)
        df_pm = df_pm[df_pm["pid"].isin(valid_p)]
        pm_idx = [list(samples).index(s) for s in df_pm["sample"]]
        lfc_vp, se_vp, p_vp = limma_voom_de(expr[:, pm_idx], (df_pm["y"].values == "Tumor"), block_ids=df_pm["pid"].values, paired=True)
        de_voom_paired[c] = pd.DataFrame({"gene_id": gid, "logFC": lfc_vp, "SE": se_vp, "P": p_vp}).dropna(subset=["SE"])

    return de_welch, de_voom, de_voom_paired

def meta_analyze(de_dict, method="DL"):
    all_g = sorted(set().union(*[set(d.gene_id) for d in de_dict.values()]))
    idx = {g: i for i, g in enumerate(all_g)}
    K = len(de_dict)
    Y = np.full((len(all_g), K), np.nan)
    V = np.full((len(all_g), K), np.nan)
    for j, (c, d) in enumerate(de_dict.items()):
        rows = d.gene_id.map(idx).values
        Y[rows, j] = d.logFC.values
        V[rows, j] = d.SE.values ** 2

    W = 1.0 / V
    k = (~np.isnan(Y)).sum(axis=1)
    sw = np.nansum(W, axis=1)
    yf = np.nansum(W * Y, axis=1) / sw
    Q = np.nansum(W * (Y - yf[:, None]) ** 2, axis=1)
    sw2 = np.nansum(W ** 2, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        C = sw - sw2 / sw
        tau2_dl = np.maximum(0.0, (Q - (k - 1)) / C)
        I2 = np.maximum(0.0, 100.0 * (Q - (k - 1)) / np.maximum(Q, 1e-12))

    if method == "DL":
        tau2 = tau2_dl
    elif method in ("REML", "PM"):
        # Iterative Paule-Mandel / REML update (15 iterations)
        tau2 = tau2_dl.copy()
        for _ in range(15):
            Wr = 1.0 / (V + tau2[:, None])
            swr = np.nansum(Wr, axis=1)
            yr = np.nansum(Wr * Y, axis=1) / swr
            res2 = (Y - yr[:, None]) ** 2
            if method == "PM":
                # Q(tau2) = k - 1 Newton step
                f_val = np.nansum(Wr * res2, axis=1) - (k - 1)
                fp_val = -np.nansum((Wr ** 2) * res2, axis=1)
                tau2 = np.maximum(0.0, tau2 - f_val / np.minimum(fp_val, -1e-12))
            else: # REML fisher scoring
                Wr2 = Wr ** 2
                P_tr = swr - np.nansum(Wr2, axis=1) / swr
                num = np.nansum(Wr2 * res2, axis=1)
                tau2 = np.maximum(0.0, tau2 + (num - P_tr) / np.maximum(np.nansum(Wr2, axis=1), 1e-12))

    Wr = 1.0 / (V + tau2[:, None])
    swr = np.nansum(Wr, axis=1)
    yr = np.nansum(Wr * Y, axis=1) / swr
    se = np.sqrt(1.0 / swr)
    z = yr / se
    p = 2.0 * stats.norm.sf(np.abs(z))

    res = pd.DataFrame({
        "gene_id": all_g,
        "gene_symbol": [ID2SYM.get(g, g) for g in all_g],
        "meta_logFC": yr,
        "meta_SE": se,
        "z": z,
        "P": p,
        "tau2": tau2,
        "Q": Q,
        "I2": I2,
        "k": k
    })
    res = res[res["k"] >= 2].copy()
    # BH FDR
    pv = res["P"].values
    n = len(pv)
    order = np.argsort(pv)
    ranked = pv[order] * n / (np.arange(n) + 1)
    fdr_sorted = np.minimum.accumulate(ranked[::-1])[::-1]
    fdr = np.empty(n)
    fdr[order] = np.clip(fdr_sorted, 0, 1)
    res["FDR"] = fdr

    sig_set = res[res["FDR"] < 0.05].copy()
    up = sig_set[sig_set.meta_logFC > 0].sort_values("meta_logFC", ascending=False).head(200).copy()
    up["direction"] = "up"
    dn = sig_set[sig_set.meta_logFC < 0].sort_values("meta_logFC", ascending=True).head(200).copy()
    dn["direction"] = "down"
    sig400 = pd.concat([up, dn], ignore_index=True)
    return res, sig400

if __name__ == "__main__":
    counts, clin, pt, pt_dedup = audit_tcga_prad_deduplication()
    de_welch, de_voom, de_voom_paired = run_crc_de_and_meta_sensitivity()

    res_dl, sig_dl = meta_analyze(de_welch, "DL")
    res_reml, sig_reml = meta_analyze(de_welch, "REML")
    res_pm, sig_pm = meta_analyze(de_welch, "PM")
    res_voom_dl, sig_voom_dl = meta_analyze(de_voom, "DL")
    res_voom_reml, sig_voom_reml = meta_analyze(de_voom, "REML")
    res_vpair_dl, sig_vpair_dl = meta_analyze(de_voom_paired, "DL")

    # Compare against original repo signature
    orig_sig = pd.read_csv(os.path.join(REPO_DIR, "results", "signature", "crc_meta_signature_400.csv"))
    s_orig = set(orig_sig["gene_id"])

    print("\n--- Meta-Analysis & DE Framework Sensitivity Summary ---")
    print(f"Total genes tested (k>=2): {len(res_dl)}, k=3: {(res_dl.k==3).sum()}, FDR<0.05: {(res_dl.FDR<0.05).sum()} ({100*(res_dl.FDR<0.05).mean():.1f}%)")
    print(f"All genes median tau2={res_dl.tau2.median():.4f} (IQR {res_dl.tau2.quantile(0.25):.4f}-{res_dl.tau2.quantile(0.75):.4f}), median I2={res_dl.I2.median():.1f}%")
    print(f"400-sig median tau2={sig_dl.tau2.median():.4f} (IQR {sig_dl.tau2.quantile(0.25):.4f}-{sig_dl.tau2.quantile(0.75):.4f}), median I2={sig_dl.I2.median():.1f}%")

    comp_rows = []
    for name, r_df, s_df in [
        ("Original Welch + DL", res_dl, sig_dl),
        ("Welch + REML", res_reml, sig_reml),
        ("Welch + Paule-Mandel", res_pm, sig_pm),
        ("limma-voom (paired GSE50760) + DL", res_voom_dl, sig_voom_dl),
        ("limma-voom (paired GSE50760) + REML", res_voom_reml, sig_voom_reml),
        ("limma-voom (all matched T-N pairs only) + DL", res_vpair_dl, sig_vpair_dl),
    ]:
        s_set = set(s_df["gene_id"])
        overlap = len(s_orig & s_set)
        jacc = overlap / len(s_orig | s_set)
        m = pd.merge(res_dl[["gene_id", "meta_logFC"]], r_df[["gene_id", "meta_logFC"]], on="gene_id")
        rho = stats.spearmanr(m["meta_logFC_x"], m["meta_logFC_y"]).correlation
        print(f"  {name:45s} | 400-overlap: {overlap}/400 ({100*overlap/400:.1f}%, Jaccard={jacc:.3f}) | logFC rho={rho:.4f}")
        comp_rows.append({"Method": name, "Overlap_400": overlap, "Overlap_pct": 100*overlap/400, "Jaccard": jacc, "Meta_logFC_Spearman": rho, "Median_tau2_sig": s_df.tau2.median(), "Median_I2_sig": s_df.I2.median()})

    pd.DataFrame(comp_rows).to_csv(os.path.join(OUT_DIR, "m5_de_meta_sensitivity.csv"), index=False)
    res_dl.to_csv(os.path.join(OUT_DIR, "crc_meta_DE_full_with_I2.csv"), index=False)
    sig_dl.to_csv(os.path.join(OUT_DIR, "crc_meta_signature_400_with_I2.csv"), index=False)
