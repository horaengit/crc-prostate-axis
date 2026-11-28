import os
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.calibration import calibration_curve
from lifelines import KaplanMeierFitter

_HERE = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.abspath(os.path.join(_HERE, "..", "..")) if os.path.basename(_HERE) == "revision_scripts" else _HERE
OUT_DIR = os.path.join(BASE_DIR, "revision_results")
REPO_DIR = os.path.join(BASE_DIR, "repo") if os.path.exists(os.path.join(BASE_DIR, "repo")) else os.path.abspath(os.path.join(_HERE, ".."))
FIG_DIR = os.path.join(BASE_DIR, "revision_figures")
ZEN_DIR = os.path.join(BASE_DIR, "zenodo_deposit_package")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(ZEN_DIR, exist_ok=True)

plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#333333"
plt.rcParams["axes.linewidth"] = 0.8

def save_fig_both(fig, base_name):
    png_path = os.path.join(FIG_DIR, f"{base_name}.png")
    tif_path = os.path.join(FIG_DIR, f"{base_name}.tif")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(tif_path, dpi=300, bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    print(f"Saved {base_name}.png & .tif (300 dpi)", flush=True)

if __name__ == "__main__":
    # =========================================================================
    # Fig 1: CRC Meta-Signature Top Genes + Overlap (Jaccard) with 6 Epithelial Cancers
    # =========================================================================
    sig = pd.read_csv(os.path.join(OUT_DIR, "crc_meta_signature_400_with_I2.csv"))
    neg_df = pd.read_csv(os.path.join(OUT_DIR, "r2_m1_negative_control_comparison.csv"))
    neg_adj = neg_df[neg_df.Mode == "ESTIMATE_adj"].copy()

    up15 = sig[sig.direction == "up"].sort_values("meta_logFC", ascending=False).head(15)
    dn15 = sig[sig.direction == "down"].sort_values("meta_logFC", ascending=True).head(15)
    top30 = pd.concat([up15, dn15], ignore_index=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6.2), gridspec_kw={"width_ratios": [1.3, 1.0]})
    colors = ["#c0392b" if v > 0 else "#2471a3" for v in top30["meta_logFC"]]
    ax1.barh(range(len(top30)), top30["meta_logFC"].to_numpy(), color=colors, height=0.72)
    ax1.set_yticks(range(len(top30)))
    ax1.set_yticklabels(top30["gene_symbol"].to_numpy(), fontsize=8.5)
    ax1.invert_yaxis()
    ax1.axvline(0, color="k", lw=0.6)
    ax1.set_xlabel("Meta-analytic log2 fold change (CRC tumor vs. normal)", fontsize=9.5)
    ax1.set_title("A. Top 30 CRC meta-signature genes", fontsize=10.5, fontweight="bold")

    ctrl_sub = neg_adj[neg_adj["Signature"].isin(["STAD", "BRCA", "BLCA", "LUAD", "THCA", "KIRC"])].copy()
    x_pos = np.arange(len(ctrl_sub))
    w = 0.26
    ax2.bar(x_pos - w, ctrl_sub["Overlap_Up_200"] / 200.0 * 100, width=w, color="#c0392b", label="Up-regulated (200 genes)")
    ax2.bar(x_pos, ctrl_sub["Overlap_Down_200"] / 200.0 * 100, width=w, color="#2471a3", label="Down-regulated (200 genes)")
    ax2.bar(x_pos + w, ctrl_sub["Jaccard_All"] * 100, width=w, color="#7f8c8d", label="Overall Jaccard index (%)")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(ctrl_sub["Signature"].to_numpy(), fontsize=9.5)
    ax2.set_ylabel("Overlap with CRC 400-gene signature (%)", fontsize=9.5)
    ax2.set_ylim(0, 40)
    ax2.legend(fontsize=8.5, frameon=False)
    ax2.set_title("B. Gene overlap with negative-control epithelial signatures", fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    save_fig_both(fig, "Fig1_CRC_signature_and_overlap")

    # =========================================================================
    # Fig 2: Distribution of Microenvironment-Adjusted CRC-like Score in TCGA-PRAD (n=497)
    # =========================================================================
    oof_df = pd.read_csv(os.path.join(OUT_DIR, "prad_497_labels_and_oof_predictions.csv"))
    sc_adj = oof_df["crc_score_adj"].to_numpy()
    lbl_adj = oof_df["label_adj"].to_numpy()
    thr_adj = float(np.quantile(sc_adj, 0.70))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    ax1.hist(sc_adj[lbl_adj == 0], bins=32, alpha=0.7, color="#2471a3", label=f"CRC-like-low (n={int((lbl_adj==0).sum())}, 70.0%)")
    ax1.hist(sc_adj[lbl_adj == 1], bins=20, alpha=0.75, color="#e67e22", label=f"CRC-like-high (n={int((lbl_adj==1).sum())}, 30.0%)")
    ax1.axvline(thr_adj, color="#c0392b", linestyle="--", lw=1.2, label=f"70th-percentile cutoff ({thr_adj:.3f})")
    ax1.set_xlabel("Microenvironment-adjusted CRC-like score (ESTIMATE-residualized)", fontsize=9.5)
    ax1.set_ylabel("Number of patients (TCGA-PRAD, n=497)", fontsize=9.5)
    ax1.set_title("A. Microenvironment-adjusted score distribution", fontsize=10.5, fontweight="bold")
    ax1.legend(fontsize=8.5, frameon=False)

    ax2.scatter(oof_df["crc_score_raw"], oof_df["crc_score_adj"], alpha=0.5, s=16, c=np.where(lbl_adj==1, "#e67e22", "#2471a3"))
    ax2.set_xlabel("Unadjusted raw ssGSEA CRC-like score", fontsize=9.5)
    ax2.set_ylabel("Microenvironment-adjusted CRC-like score", fontsize=9.5)
    ax2.set_title("B. Raw vs. microenvironment-adjusted score (Spearman ρ = 0.857)", fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    save_fig_both(fig, "Fig2_score_distribution")

    # =========================================================================
    # Fig 3: Internal Classifier Performance (with 95% CIs, corrected labels) & Calibration Plot
    # =========================================================================
    bench_df = pd.read_csv(os.path.join(OUT_DIR, "internal_benchmark_and_calibration.csv"))
    b_raw = bench_df[bench_df["Label_Scheme"] == "Unadjusted raw ssGSEA (n=497)"].copy()
    b_adj = bench_df[bench_df["Label_Scheme"] == "Microenvironment-adjusted ssGSEA (n=497)"].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8))
    models_short = ["L2 Logistic\n(z-score)", "L2 Logistic\n(within-sample rank)", "HistGradient\nBoosting", "Random\nForest"]
    x = np.arange(len(models_short))
    w = 0.35

    y1 = b_raw["AUROC_OOF"].to_numpy()
    err1 = [y1 - b_raw["AUROC_Boot_2.5"].to_numpy(), b_raw["AUROC_Boot_97.5"].to_numpy() - y1]
    y2 = b_adj["AUROC_OOF"].to_numpy()
    err2 = [y2 - b_adj["AUROC_Boot_2.5"].to_numpy(), b_adj["AUROC_Boot_97.5"].to_numpy() - y2]

    ax1.bar(x - w/2, y1, width=w, yerr=err1, capsize=3.5, color="#2471a3", label="Unadjusted ssGSEA label")
    ax1.bar(x + w/2, y2, width=w, yerr=err2, capsize=3.5, color="#27ae60", label="Microenvironment-adjusted label")
    ax1.set_xticks(x)
    ax1.set_xticklabels(models_short, fontsize=8.5)
    ax1.set_ylim(0.5, 1.08)
    ax1.set_ylabel("Out-of-fold AUROC (with 95% bootstrap CI)", fontsize=9.5)
    ax1.set_title("A. Internal cross-validated discrimination (n=497)", fontsize=10.5, fontweight="bold")
    ax1.legend(fontsize=8.5, frameon=False, loc="upper right", ncol=1)

    # Calibration curve (10 bins) for out-of-fold predictions
    for col_p, col_y, lbl_c, clr in [
        ("oof_prob_raw_z", "label_raw", "Unadjusted L2 LR (Brier=0.121, slope=0.75)", "#2471a3"),
        ("oof_prob_adj_z", "label_adj", "Microenv-adj L2 LR (Brier=0.149, slope=0.67)", "#27ae60"),
        ("oof_prob_sing_rank", "label_sing", "Single-sample Rank L2 LR (Brier=0.134, slope=0.68)", "#e67e22"),
    ]:
        prob_true, prob_pred = calibration_curve(oof_df[col_y], oof_df[col_p], n_bins=8, strategy="quantile")
        ax2.plot(prob_pred, prob_true, marker="o", lw=1.5, color=clr, label=lbl_c)
    ax2.plot([0, 1], [0, 1], "k--", lw=0.8, label="Ideal calibration")
    ax2.set_xlabel("Mean predicted probability (surrogate signature reconstruction)", fontsize=9.5)
    ax2.set_ylabel("Observed fraction of CRC-like-high tumors", fontsize=9.5)
    ax2.set_title("B. Out-of-fold reliability (calibration) plot", fontsize=10.5, fontweight="bold")
    ax2.legend(fontsize=8, frameon=False, loc="upper left")
    fig.tight_layout()
    save_fig_both(fig, "Fig3_internal_performance_and_calibration")

    # =========================================================================
    # Fig 4: LinearSHAP Top Contributors in Deduplicated n=497 Locked 1,000-Gene Classifier
    # =========================================================================
    shap_full = pd.read_csv(os.path.join(OUT_DIR, "shap_gene_importance_noimmune.csv"))
    shap_adj20 = shap_full.sort_values("mean_abs_shap", ascending=False).head(20)
    shap_raw20 = shap_full.sort_values("mean_abs_shap_raw_trained", ascending=False).head(20)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 5.8))
    colors_a = ["#c0392b" if v > 0 else "#2471a3" for v in shap_adj20["mean_signed_shap"]]
    ax1.barh(range(len(shap_adj20)), shap_adj20["mean_abs_shap"].to_numpy(), color=colors_a, height=0.7)
    ax1.set_yticks(range(len(shap_adj20)))
    ax1.set_yticklabels(shap_adj20["gene_symbol"].to_numpy(), fontsize=8.8)
    ax1.invert_yaxis()
    ax1.set_xlabel("Mean |LinearSHAP value| (red: positive, blue: negative)", fontsize=9.2)
    ax1.set_title("A. Microenvironment-adjusted locked model (n=497)", fontsize=10.2, fontweight="bold")

    colors_r = ["#c0392b" if v > 0 else "#2471a3" for v in shap_raw20["mean_signed_shap_raw_trained"]]
    ax2.barh(range(len(shap_raw20)), shap_raw20["mean_abs_shap_raw_trained"].to_numpy(), color=colors_r, height=0.7)
    ax2.set_yticks(range(len(shap_raw20)))
    ax2.set_yticklabels(shap_raw20["gene_symbol"].to_numpy(), fontsize=8.8)
    ax2.invert_yaxis()
    ax2.set_xlabel("Mean |LinearSHAP value| (red: positive, blue: negative)", fontsize=9.2)
    ax2.set_title("B. Unadjusted raw ssGSEA locked model (n=497)", fontsize=10.2, fontweight="bold")
    fig.tight_layout()
    save_fig_both(fig, "Fig4_SHAP_importance")

    # =========================================================================
    # Fig 5: External Validation Across 5 Independent Cohorts (SU2C, Taylor, DKFZ, Cambridge, Stockholm)
    # =========================================================================
    ext_df = pd.read_csv(os.path.join(OUT_DIR, "external_validation_comprehensive.csv"))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.2))

    cohort_order = [
        "SU2C/PCF 2015 (Metastatic RNA-seq)",
        "Taylor GSE21034 (All 150 tumors: 131 primary + 19 met)",
        "Taylor GSE21034 (Localized primary only, n=131)",
        "DKFZ 2018 (Unseen Early-Onset RNA-seq)",
        "Cambridge GSE70768 (Unseen Localized Microarray)",
        "Stockholm GSE70769 (Unseen Localized Microarray)"
    ]
    short_names = [
        "SU2C/PCF\n(Met RNA-seq, n=118)",
        "Taylor All\n(Exon array, n=150)",
        "Taylor Primary\n(Localized, n=131)",
        "DKFZ 2018\n(Unseen RNA-seq, n=95)",
        "Cambridge\n(Unseen array, n=125)",
        "Stockholm\n(Unseen array, n=94)"
    ]

    z_rows = [ext_df[(ext_df.Cohort == c) & (ext_df.Scheme.str.contains("raw-trained"))].iloc[0] for c in cohort_order]
    r_rows = [ext_df[(ext_df.Cohort == c) & (ext_df.Scheme.str.contains("Cohort-70th Singscore-label"))].iloc[0] for c in cohort_order]

    y_pos = np.arange(len(cohort_order))
    h = 0.35
    z_auc = np.array([r["AUROC"] for r in z_rows])
    z_err = [z_auc - np.array([r["AUROC_2.5"] for r in z_rows]), np.array([r["AUROC_97.5"] for r in z_rows]) - z_auc]
    r_auc = np.array([r["AUROC"] for r in r_rows])
    r_err = [r_auc - np.array([r["AUROC_2.5"] for r in r_rows]), np.array([r["AUROC_97.5"] for r in r_rows]) - r_auc]

    ax1.barh(y_pos - h/2, z_auc, height=h, xerr=z_err, capsize=3, color="#2471a3", label="Locked z-score classifier")
    ax1.barh(y_pos + h/2, r_auc, height=h, xerr=r_err, capsize=3, color="#e67e22", label="Single-sample rank classifier")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(short_names, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlim(0.5, 1.03)
    ax1.set_xlabel("External AUROC (with 95% bootstrap CI)", fontsize=9.5)
    ax1.set_title("A. External discrimination across 5 cohorts", fontsize=10.5, fontweight="bold")
    ax1.legend(fontsize=8.5, frameon=False, loc="lower right")

    z_rho = np.array([r["Spearman_rho"] for r in z_rows])
    r_rho = np.array([r["Spearman_rho"] for r in r_rows])
    ax2.barh(y_pos - h/2, z_rho, height=h, color="#2471a3", label="Locked z-score classifier")
    ax2.barh(y_pos + h/2, r_rho, height=h, color="#e67e22", label="Single-sample rank classifier")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(short_names, fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlim(0.0, 1.0)
    ax2.set_xlabel("Threshold-free Spearman ρ (predicted prob vs. continuous score)", fontsize=9.5)
    ax2.set_title("B. Continuous score transportability", fontsize=10.5, fontweight="bold")
    ax2.legend(fontsize=8.5, frameon=False, loc="lower right")
    fig.tight_layout()
    save_fig_both(fig, "Fig5_external_validation_5cohorts")

    # =========================================================================
    # Fig 6: Hallmark GSEA on Deduplicated TCGA-PRAD (n=497, from carryover_2_hallmark_gsea_n497.csv)
    # =========================================================================
    gsea_df = pd.read_csv(os.path.join(OUT_DIR, "carryover_2_hallmark_gsea_n497.csv"))
    g_adj = gsea_df[gsea_df["Scheme"] == "Microenvironment_adjusted_n497"].copy()
    g_raw = gsea_df[gsea_df["Scheme"] == "Unadjusted_raw_n497"].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.2))
    sub_a = pd.concat([g_adj.head(6), g_adj.tail(5)], ignore_index=True).sort_values("NES", ascending=True)
    c_a = ["#c0392b" if v > 0 else "#2471a3" for v in sub_a["NES"]]
    ax1.barh(range(len(sub_a)), sub_a["NES"].to_numpy(), color=c_a, height=0.68)
    ax1.set_yticks(range(len(sub_a)))
    ax1.set_yticklabels(sub_a["Term"].to_numpy(), fontsize=8.5)
    ax1.axvline(0, color="k", lw=0.6)
    ax1.set_xlabel("Normalized Enrichment Score (NES, non-signature genes)", fontsize=9.2)
    ax1.set_title("A. Microenvironment-adjusted GSEA (n=497)", fontsize=10.2, fontweight="bold")

    sub_r = pd.concat([g_raw.head(6), g_raw.tail(5)], ignore_index=True).sort_values("NES", ascending=True)
    c_r = ["#c0392b" if v > 0 else "#2471a3" for v in sub_r["NES"]]
    ax2.barh(range(len(sub_r)), sub_r["NES"].to_numpy(), color=c_r, height=0.68)
    ax2.set_yticks(range(len(sub_r)))
    ax2.set_yticklabels(sub_r["Term"].to_numpy(), fontsize=8.5)
    ax2.axvline(0, color="k", lw=0.6)
    ax2.set_xlabel("Normalized Enrichment Score (NES, non-signature genes)", fontsize=9.2)
    ax2.set_title("B. Unadjusted raw ssGSEA GSEA (n=497)", fontsize=10.2, fontweight="bold")
    fig.tight_layout()
    save_fig_both(fig, "Fig6_Hallmark_GSEA")

    # =========================================================================
    # Fig 7 (NEW): Negative-Control Cancer Signatures & Random Signature Null Comparison (R2-M1)
    # =========================================================================
    null_df = pd.read_csv(os.path.join(OUT_DIR, "r2_m1_random_signature_null_200.csv"))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.0))

    c_list = ["CRC", "CRC_voom", "STAD", "LUAD", "BRCA", "THCA", "KIRC", "BLCA"]
    sub_n = neg_adj.set_index("Signature").loc[c_list].reset_index()

    ax1.scatter(sub_n["Spearman_with_Prolif"], np.log2(sub_n["ERG_OR"]), s=90,
                c=["#c0392b", "#e74c3c", "#2471a3", "#2980b9", "#27ae60", "#8e44ad", "#f39c12", "#16a085"], zorder=4)
    for _, r in sub_n.iterrows():
        dy = 0.05 if r["Signature"] == "BRCA" else (-0.09 if r["Signature"] == "BLCA" else 0.03)
        ax1.annotate(r["Signature"], (r["Spearman_with_Prolif"] + 0.012, np.log2(r["ERG_OR"]) + dy), fontsize=9, fontweight="bold")
    ax1.axhline(0, color="k", linestyle="--", lw=0.7, label="Null ERG association (OR = 1.0)")
    ax1.set_xlabel("Correlation with proliferation signature (Spearman ρ)", fontsize=9.5)
    ax1.set_ylabel("log2 Odds Ratio for ERG fusion enrichment", fontsize=9.5)
    ax1.set_xlim(0.25, 0.90)
    ax1.set_ylim(-0.7, 1.85)
    ax1.set_title("A. Proliferation vs. ERG specificity across epithelial signatures", fontsize=10.2, fontweight="bold")
    ax1.legend(fontsize=8.5, frameon=False, loc="upper right")

    ax2.hist(null_df["auroc"], bins=22, alpha=0.65, color="#95a5a6", edgecolor="#7f8c8d", label="Random 400-gene signatures (n=200)")
    ax2.axvline(0.904, color="#c0392b", lw=2.0, label="CRC signature (raw AUROC = 0.904)")
    ax2.axvline(0.859, color="#e67e22", lw=2.0, linestyle="--", label="CRC signature (microenv-adj AUROC = 0.859)")
    ax2.set_xlabel("Internal 5-fold cross-validated AUROC (non-signature genes)", fontsize=9.5)
    ax2.set_ylabel("Number of random signatures", fontsize=9.5)
    ax2.set_title("B. Random-signature null distribution of predictability", fontsize=10.2, fontweight="bold")
    ax2.legend(fontsize=8.2, frameon=False, loc="upper left")
    fig.tight_layout()
    save_fig_both(fig, "Fig7_negative_control_and_null")

    # =========================================================================
    # Fig 8: Integrated Molecular & Clinicopathologic Associations with BH-FDR q-values
    # =========================================================================
    assoc_df = pd.read_csv(os.path.join(OUT_DIR, "m8_secondary_associations_fdr.csv"))
    a_adj = assoc_df[(assoc_df["Scheme"] == "Microenvironment-adjusted (n=497)") &
                     (assoc_df["Effect_Type"] == "OR") &
                     (~assoc_df["Dataset"].str.contains("all-497 denominator"))].copy()

    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    y_idx = np.arange(len(a_adj))
    ors = a_adj["Effect"].to_numpy()
    cil = a_adj["CI_low"].to_numpy()
    cih = a_adj["CI_high"].to_numpy()
    qvals = a_adj["q_family"].to_numpy()
    pvals = a_adj["p_value"].to_numpy()

    for i in range(len(a_adj)):
        clr = "#c0392b" if qvals[i] < 0.05 else "#7f8c8d"
        ax.plot([cil[i], cih[i]], [i, i], color=clr, lw=2.0)
        ax.plot(ors[i], i, "o", color=clr, markersize=7)
        ax.text(max(cih) + 0.2, i, f"OR={ors[i]:.2f} (p={pvals[i]:.3g}, q={qvals[i]:.3g})", va="center", fontsize=8.5)

    ax.axvline(1.0, color="k", linestyle="--", lw=0.8)
    ax.set_yticks(y_idx)
    ax.set_yticklabels(a_adj["Variable"].to_numpy(), fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlim(0.1, max(cih) + 2.8)
    ax.set_xlabel("Odds Ratio (95% Woolf confidence interval; red: BH-FDR q < 0.05)", fontsize=9.5)
    ax.set_title("Secondary genomic and clinicopathologic associations in TCGA-PRAD", fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    save_fig_both(fig, "Fig8_molecular_associations_FDR")

    # =========================================================================
    # Supplementary Figures (S1 & S2) & Zenodo Package Copy
    # =========================================================================
    # S1 Fig: Proliferation marker correlations, proliferation-only AUROC, ERG-negative AUROC, and threshold/feature robustness on n=497
    prolif_df = pd.read_csv(os.path.join(OUT_DIR, "carryover_4_proliferation_benchmarks_n497.csv"))
    rob_df = pd.read_csv(os.path.join(OUT_DIR, "carryover_6_robustness_and_erg_negative_n497.csv"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.6))
    p_sub = prolif_df.iloc[:11].copy()
    x_p = np.arange(len(p_sub))
    w_p = 0.36
    b1 = ax1.barh(x_p - w_p/2, p_sub["Spearman_Microenv_Adj"].to_numpy(), height=w_p, color="#27ae60", label="Microenvironment-adjusted (n=497)")
    b2 = ax1.barh(x_p + w_p/2, p_sub["Spearman_Unadjusted_Raw"].to_numpy(), height=w_p, color="#2471a3", label="Unadjusted raw ssGSEA (n=497)")
    ax1.set_yticks(x_p)
    ax1.set_yticklabels(p_sub["Feature"].str.replace("Marker: ", "").str.replace("Signature: ", "").to_numpy(), fontsize=8.8)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 0.45)
    ax1.set_xlabel("Spearman rank correlation (ρ) with CRC-like score", fontsize=9.5)
    ax1.set_title("A. Proliferation marker & signature correlations (n=497)", fontsize=10.2, fontweight="bold")

    r_sub = pd.concat([
        pd.DataFrame([{
            "Analysis": "Proliferation-only classifier (3 signatures)",
            "Metric_Microenv_Adj": float(prolif_df.iloc[11]["Spearman_Microenv_Adj"]),
            "Metric_Unadjusted_Raw": float(prolif_df.iloc[11]["Spearman_Unadjusted_Raw"])
        }]),
        rob_df.iloc[:7][["Analysis", "Metric_Microenv_Adj", "Metric_Unadjusted_Raw"]]
    ], ignore_index=True)
    x_r = np.arange(len(r_sub))
    ax2.barh(x_r - w_p/2, r_sub["Metric_Microenv_Adj"].to_numpy(), height=w_p, color="#27ae60", label="Microenvironment-adjusted (n=497)")
    ax2.barh(x_r + w_p/2, r_sub["Metric_Unadjusted_Raw"].to_numpy(), height=w_p, color="#2471a3", label="Unadjusted raw ssGSEA (n=497)")
    ax2.set_yticks(x_r)
    ax2.set_yticklabels(r_sub["Analysis"].str.replace(" AUROC", "").str.replace("5-fold", "").str.strip().to_numpy(), fontsize=8.8)
    ax2.invert_yaxis()
    ax2.set_xlim(0.5, 1.00)
    ax2.set_xlabel("5-fold cross-validated AUROC (TCGA-PRAD, n=497)", fontsize=9.5)
    ax2.set_title("B. ERG-negative, proliferation-only & threshold/feature AUROC", fontsize=10.2, fontweight="bold")

    fig.legend([b1, b2], ["Microenvironment-adjusted (n=497)", "Unadjusted raw ssGSEA (n=497)"],
               loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=9.5, frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_fig_both(fig, "S1_Fig_robustness_and_proliferation")

    # S2 Fig: TCGA-CDR PFI Kaplan-Meier Curve & External BCR Forest Plot
    surv_df = pd.read_csv(os.path.join(OUT_DIR, "prad_497_survival_merged.csv"))
    bcr_df = pd.read_csv(os.path.join(OUT_DIR, "r1_1_external_bcr_prognostic_evaluation.csv"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8))
    sub_pfi = surv_df.dropna(subset=["pfi_cdr_months", "pfi_cdr_event"]).copy()
    sub_pfi = sub_pfi[sub_pfi["pfi_cdr_months"] > 0]
    kmf = KaplanMeierFitter()
    for val, lbl_s, clr in [(1, "CRC-like-high (n=147, events=41)", "#e67e22"), (0, "CRC-like-low (n=346, events=52)", "#2471a3")]:
        g = sub_pfi[sub_pfi["label_adj"] == val]
        kmf.fit(g["pfi_cdr_months"], g["pfi_cdr_event"], label=lbl_s)
        kmf.plot_survival_function(ax=ax1, ci_show=True, color=clr)
    ax1.set_xlabel("Progression-Free Interval (months, TCGA-CDR)", fontsize=9.5)
    ax1.set_ylabel("Progression-free probability", fontsize=9.5)
    ax1.set_title("A. TCGA-PRAD PFI (log-rank p = 0.0001; adjusted Cox p = 0.062)", fontsize=9.8, fontweight="bold")

    y_b = np.arange(len(bcr_df))
    ax2.errorbar(bcr_df["Univar_HR_per_SD"], y_b - 0.15,
                 xerr=[bcr_df["Univar_HR_per_SD"] - bcr_df["Univar_CI_low"], bcr_df["Univar_CI_high"] - bcr_df["Univar_HR_per_SD"]],
                 fmt="o", color="#2471a3", label="Univariable HR per SD")
    ax2.errorbar(bcr_df["Multivar_HR_per_SD"], y_b + 0.15,
                 xerr=[bcr_df["Multivar_HR_per_SD"] - bcr_df["Multivar_CI_low"], bcr_df["Multivar_CI_high"] - bcr_df["Multivar_HR_per_SD"]],
                 fmt="s", color="#c0392b", label="Multivariable HR (Gleason + stage adjusted)")
    ax2.axvline(1.0, color="k", linestyle="--", lw=0.8)
    ax2.set_yticks(y_b)
    ax2.set_yticklabels(["Cambridge\n(GSE70768, n=111)", "Stockholm\n(GSE70769, n=88)", "DKFZ 2018\n(RNA-seq, n=82)"], fontsize=9)
    ax2.invert_yaxis()
    ax2.set_xlabel("Hazard Ratio for Biochemical Recurrence (per SD of CRC-like score)", fontsize=9.5)
    ax2.set_title("B. Orthogonal clinical endpoint (BCR) across external cohorts", fontsize=9.8, fontweight="bold")
    ax2.legend(fontsize=8.5, frameon=False, loc="center right")
    fig.tight_layout()
    save_fig_both(fig, "S2_Fig_Survival_PFI_and_External_BCR")

    # Copy all CSV outputs into zenodo_deposit_package and sync into repo
    shutil.copy2(os.path.join(REPO_DIR, "results", "prostate", "ai_benchmark_results.csv"), os.path.join(OUT_DIR, "ai_benchmark_results.csv"))
    shutil.copy2(os.path.join(OUT_DIR, "shap_gene_importance_noimmune.csv"), os.path.join(REPO_DIR, "results", "interpretation", "shap_gene_importance_noimmune.csv"))
    repo_rev_res = os.path.join(REPO_DIR, "results", "revision")
    repo_rev_fig = os.path.join(REPO_DIR, "figures", "revision")
    repo_rev_scr = os.path.join(REPO_DIR, "revision_scripts")
    os.makedirs(repo_rev_res, exist_ok=True)
    os.makedirs(repo_rev_fig, exist_ok=True)
    os.makedirs(repo_rev_scr, exist_ok=True)

    for f in sorted(os.listdir(OUT_DIR)):
        if f.endswith(".csv"):
            shutil.copy2(os.path.join(OUT_DIR, f), os.path.join(ZEN_DIR, f))
            shutil.copy2(os.path.join(OUT_DIR, f), os.path.join(repo_rev_res, f))

    for f in sorted(os.listdir(FIG_DIR)):
        if f.endswith(".png") or f.endswith(".tif"):
            shutil.copy2(os.path.join(FIG_DIR, f), os.path.join(repo_rev_fig, f))

    scr_root = BASE_DIR
    for f in [
        "run_m5_m6_audit.py", "run_m1_negative_controls.py", "run_all_revision_analyses.py",
        "run_external_and_clinical.py", "run_m4_m8_survival.py", "run_bcr_external.py",
        "run_carryover_reanalysis.py", "finalize_deposit_exports.py",
        "generate_revision_figures.py", "export_docx.py"
    ]:
        p = os.path.join(scr_root, f)
        if os.path.exists(p):
            shutil.copy2(p, os.path.join(repo_rev_scr, f))

    csv_files = sorted([f for f in os.listdir(ZEN_DIR) if f.endswith(".csv")])
    print(f"Copied {len(csv_files)} derived CSV tables to {ZEN_DIR} and {repo_rev_res}", flush=True)
