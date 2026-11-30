# A Reproducible Colorectal-Derived Transcriptional Axis in Prostate Cancer Captures a Shared Epithelial Dedifferentiation Program with ETS-Associated Specificity

Code, locked classifier parameters, and derived data tables for the study:
> *"A reproducible colorectal-derived transcriptional axis in prostate cancer captures a shared epithelial dedifferentiation program with ETS-associated specificity: Cross-platform machine-learning characterization using public data"* (PLOS ONE, `PONE-D-26-45676`).

* **GitHub Repository**: https://github.com/horaengit/crc-prostate-axis (release tag `v2.0-revision`)
* **Zenodo Permanent Archive**: https://doi.org/10.5281/zenodo.24616276

---

## Key Findings (`v2.0-revision`, Deduplicated $n = 497$ TCGA-PRAD Discovery & 5 External Cohorts)

1. **400-Gene Colorectal Cancer (CRC) Meta-Signature & Methodological Sensitivity**:
   * Derived from two TCGA colorectal projects (`TCGA-COAD`, `TCGA-READ`) and one independent matched tumor–normal RNA-seq study (`GSE50760` / `SRP029880`) via inverse-variance random-effects meta-analysis ($27,189$ genes tested, $19,177$ at $\text{FDR} < 0.05$).
   * Highly insensitive to random-effects heterogeneity estimators (`REML` $393/400$ [$98.2\%$] overlap; `Paule–Mandel` $391/400$ [$97.8\%$] overlap with DerSimonian–Laird) and robust across `limma-voom` precision-weighted empirical Bayes modeling with patient-paired blocking ($\text{Spearman }\rho = 0.930$ across genome-wide meta-analytic $\log_2\text{FC}$; downstream non-signature $\text{AUROC} = 0.937$ and `ERG`-fusion $\text{OR} = 2.95$, $p = 1.3 \times 10^{-5}$).
   * All 400 signature genes ($395$ tested in $k = 3$ cohorts and $5$ in $k = 2$ cohorts) exhibit 100% directional concordance ($400/400$) in $\log_2\text{FC}$ sign across every tested cohort.
2. **Patient-Level Deduplication & Microenvironment-Adjusted Scoring in `TCGA-PRAD` ($n = 497$)**:
   * Auditing `TCGA-PRAD` primary tumor aliquots ($505$ samples) identified **$497$ unique patients** ($4$ patients contributed $3$ aliquots each).
   * Both ESTIMATE stromal/immune-residualized (**microenvironment-adjusted**) and **unadjusted raw** `ssGSEA` scores, as well as the single-sample rank `singscore` formulation ($\rho = 0.865$ with microenvironment-adjusted `ssGSEA`; $\rho = 0.994$ with unadjusted `ssGSEA`), are reported transparently alongside DNA copy-number-based `ABSOLUTE` tumor purity sensitivity ($n = 286$, $\rho = 0.855$).
3. **Internal Non-Signature Reconstruction & Probabilistic Calibration**:
   * Excluding all 400 signature genes and 421 immunoglobulin/HLA transcripts, L2-regularized logistic regression reconstructs 70th-percentile CRC-like-high status from non-signature genes with out-of-fold $\text{AUROC} = 0.859$ ($95\%\text{ CI}: 0.824\text{--}0.893$; Brier $= 0.149$) for the microenvironment-adjusted label and $\text{AUROC} = 0.904$ ($95\%\text{ CI}: 0.878\text{--}0.933$; Brier $= 0.121$) for the unadjusted label.
   * A **strictly single-sample within-sample rank L2 logistic regression classifier** (requiring zero reference cohort standardization) achieves $\text{AUROC} = 0.850$ (microenvironment-adjusted), $0.890$ (`singscore`), and $0.908$ (unadjusted).
4. **Locked External Validation Across Five Independent Prostate Cohorts ($N = 582$ Tumors)**:
   * Without any external retraining, the discovery-locked 1,000-gene single-sample rank and z-score classifiers generalize across **SU2C/PCF 2015** ($n = 118$, metastatic RNA-seq; locked z-score $\text{AUROC} = 0.857$, single-sample rank $\text{AUROC} = 0.750$), **Taylor `GSE21034`** ($n = 150$ all tumors and $n = 131$ localized primary tumors; single-sample rank $\text{AUROC} = 0.916$ and $0.923$), and three unseen external cohorts: **DKFZ 2018** ($n = 95$ unique early-onset RNA-seq patients; single-sample rank $\text{AUROC} = 0.886$, locked z-score $\text{AUROC} = 0.915$), **Cambridge `GSE70768`** ($n = 125$ localized microarray; single-sample rank $\text{AUROC} = 0.853$), and **Stockholm `GSE70769`** ($n = 94$ localized microarray; single-sample rank $\text{AUROC} = 0.874$, locked z-score $\text{AUROC} = 0.879$).
5. **Negative-Control Epithelial Cancer Signatures & Random-Signature Null (`R2-M1`)**:
   * Analogous 400-gene tumor-versus-normal signatures from six non-colorectal epithelial TCGA cohorts (`STAD`, `LUAD`, `BRCA`, `THCA`, `KIRC`, `BLCA`) and 200 random 400-gene signatures demonstrate that high non-signature predictability ($\text{AUROC} = 0.912\text{--}0.960$; random null median $= 0.824$) reflects broad transcriptomic co-regulation rather than tissue specificity.
   * However, while non-colorectal control signatures act predominantly as generic proliferation readouts ($\rho = 0.755\text{--}0.806$) without `ERG`-fusion enrichment, the CRC-derived axis captures a specific **`ERG`-fusion-enriched component** that persists after restricting to 211 strictly CRC-unique genes ($\text{OR} = 2.07$, $p = 0.0045$) or residualizing on all six control epithelial cancer signatures ($\text{OR} = 3.62$, $p = 2.87 \times 10^{-7}$).
6. **Multiple-Testing Correction (`BH-FDR`) & Orthogonal Clinical Survival (`TCGA-CDR PFI` & External `BCR`)**:
   * Under family-wise Benjamini–Hochberg FDR correction on $n = 497$ deduplicated `TCGA-PRAD` patients, associations with Gleason grade $\ge 8$ ($\text{OR} = 2.83$, $q = 4.58 \times 10^{-7}$), `ERG` fusion ($\text{OR} = 2.26$, $q = 0.0020$), 8-class TCGA subtype ($q = 0.0020$), and homozygous `PTEN` deletion ($\text{OR} = 1.97$, $q = 0.0088$) remain significant, whereas point mutations in `TP53` and `SPOP` do not survive FDR correction.
   * Furthermore, the axis remains predictable within `ERG`-fusion-negative tumors ($n = 181$ deduplicated patients; 5-fold $\text{AUROC} = 0.867$ adjusted / $0.875$ unadjusted) and shows modest multivariable associations with `TCGA-CDR` Progression-Free Interval ($\text{HR per SD} = 1.25$, $p = 0.035$) and biochemical recurrence in early-onset `DKFZ 2018` ($\text{HR per SD} = 1.63$, $p = 0.021$), but does not add independent prognostic value over Gleason grade and stage in routine localized prostatectomy cohorts (`Cambridge` $p = 0.649$; `Stockholm` $p = 0.401$).

---

## Repository Structure

```
notebooks/          Original Colab pipeline notebooks (01–19)
revision_scripts/   Standalone Python reproduction scripts for all v2.0 revision analyses
results/
  revision/         Complete set of 42 derived CSV tables & locked model weights (deposited on Zenodo)
  signature/        Original signature outputs
  prostate/         Original TCGA-PRAD outputs
  external/         Original external validation outputs
  interpretation/   SHAP feature importance tables
figures/
  revision/         300-dpi publication figures (Fig1–Fig8, S1_Fig, S2_Fig in .png and .tif)
```

---

## Inventory of Derived Data Tables in `results/revision/` (and Zenodo Deposit `10.5281/zenodo.24616276`)

1. `crc_meta_DE_full_with_I2.csv` — Genome-wide random-effects meta-analysis across `TCGA-COAD`, `TCGA-READ`, and `GSE50760` ($27,189$ genes) with $\tau^2$, $I^2$, Cochran's $Q$, and BH-FDR $q$-values.
2. `crc_meta_signature_400_with_I2.csv` — The 400-gene CRC meta-signature ($200\text{ up} / 200\text{ down}$) with cohort-specific and meta-analytic statistics ($\tau^2$, $I^2$).
3. `crc_limma_voom_signature_400.csv` — Sensitivity 400-gene CRC signature derived via `limma-voom` with patient-paired blocking in `GSE50760`.
4. `m5_de_meta_sensitivity.csv` — Summary of differential expression (`Welch` vs. `limma-voom`, paired vs. unpaired) and heterogeneity estimator (`DL`, `REML`, `Paule–Mandel`) sensitivity analyses (`S1 Table`).
5. `carryover_1_signature_directional_concordance.csv` — Per-cohort $\log_2\text{FC}$, $p$-values, and directional agreement audit across `TCGA-COAD`, `TCGA-READ`, and `GSE50760` for all 400 signature genes.
6. `prad_505_sample_audit.csv` — Barcode audit of all 505 `TCGA-PRAD` primary tumor RNA-seq profiles (`S2 Table`).
7. `prad_497_dedup_patients.csv` — Deduplicated $n = 497$ unique `TCGA-PRAD` patient manifest (`S2 Table`).
8. `prad_497_labels_and_oof_predictions.csv` — Deduplicated patient-level unadjusted `ssGSEA`, ESTIMATE microenvironment-adjusted `ssGSEA`, and `singscore` values, 70th-percentile binary labels, and out-of-fold predicted probabilities across all internal classifiers.
9. `internal_benchmark_and_calibration.csv` — Complete internal `10 × 5-fold` cross-validation, 1,000-bootstrap 95% confidence intervals, Brier scores, scaled Brier scores, and calibration intercepts/slopes (`Table 2`).
10. `locked_external_classifiers_weights.csv` — Discovery-locked 1,000-gene feature set (`SelectKBest(f_classif, k=1000)` on non-signature, immune-depleted genes), discovery `TCGA-PRAD` per-gene means and SDs, and regression coefficients for all four locked classifiers (`coef_zscore_adj_trained`, `coef_zscore_raw_trained`, `coef_rank_adj_trained`, `coef_rank_raw_trained`).
11. `external_validation_comprehensive.csv` — Locked external validation across `SU2C/PCF`, `Taylor` ($n = 150$ and $n = 131$ primary-only), `DKFZ 2018` ($n = 95$), `Cambridge GSE70768` ($n = 125$), and `Stockholm GSE70769` ($n = 94$) under cohort-relative 70th-percentile and discovery-frozen thresholds (`Table 2`).
12. `m3_external_gene_coverage.csv` — Gene coverage of the 400 signature genes, 2,000 candidate features, and 1,000 locked classifier genes across all five external cohorts (`S3 Table`).
13. `m3_zscore_reference_size_stability.csv` — Subsampling simulation ($n_{\text{ref}} \in \{10, 25, 50, 100\}$) of per-gene z-score standardization stability in `SU2C/PCF` and `Taylor` (`S5 Table`).
14. `negative_control_cohorts_summary.csv` — Sample counts and significant gene counts for the six non-colorectal TCGA epithelial control cohorts (`STAD`, `LUAD`, `BRCA`, `THCA`, `KIRC`, `BLCA`).
15–20. `sig400_STAD.csv`, `sig400_LUAD.csv`, `sig400_BRCA.csv`, `sig400_THCA.csv`, `sig400_KIRC.csv`, `sig400_BLCA.csv` — The 400-gene tumor-versus-normal signatures for each negative-control epithelial cancer type.
21–23. `prad_497_all_cancer_scores_raw.csv`, `prad_497_all_cancer_scores_adj.csv`, `prad_497_all_cancer_scores_singscore.csv` — Patient-level projections of all epithelial cancer signatures in deduplicated `TCGA-PRAD` ($n = 497$).
24. `r2_m1_negative_control_comparison.csv` — Overlap, Jaccard similarity, proliferation correlations, non-signature 5-fold AUROC, and `ERG`-fusion associations across CRC, six negative-control epithelial signatures, the 211-gene CRC-unique subset, and pan-epithelial residualized scores (`Table 3`).
25. `r2_m1_random_signature_null_200.csv` — 200-permutation expression-matched random 400-gene signature null distribution in `TCGA-PRAD` (`Table 3`, `Fig 7B`).
26. `r2_m1_intestinal_markers_in_prad.csv` — Expression levels and CRC-score correlations of canonical intestinal master regulators (`CDX1`, `CDX2`, `VIL1`, `MUC2`, `GPA33`, `ISX`, `HNF4A`, `KRT20`) in `TCGA-PRAD` (`S4 Table`).
27. `m4_independent_purity_sensitivity.csv` — Sensitivity analysis using DNA copy-number-based `ABSOLUTE` tumor purity in `TCGA-PRAD` ($n = 286$; `S6 Table`).
28. `m8_secondary_associations_fdr.csv` — Secondary genomic and clinicopathologic associations in deduplicated `TCGA-PRAD` ($n = 497$) with family-wise and global Benjamini–Hochberg FDR $q$-values (`Table 4`).
29. `prad_497_survival_merged.csv` — Merged patient-level survival dataset combining `TCGA-CDR` Progression-Free Interval (`PFI`, $n = 493$) and `recount3` progression-free survival ($n = 487$) with scores and covariates.
30. `m8_tcga_prad_cox_pfi_pfs.csv` — Univariable and multivariable Cox proportional-hazards models, 95% confidence intervals, C-index increments, and Schoenfeld residual tests in `TCGA-PRAD` (`S8 Table`).
31. `r1_1_external_bcr_prognostic_evaluation.csv` — Univariable and multivariable Cox models for biochemical recurrence (`BCR`) across `Cambridge GSE70768`, `Stockholm GSE70769`, and `DKFZ 2018` (`S8 Table`).
32. `carryover_2_hallmark_gsea_n497.csv` — Complete pre-ranked Hallmark GSEA results on non-signature genes in deduplicated `TCGA-PRAD` ($n = 497$) for both microenvironment-adjusted and unadjusted labels (`Fig 6`).
33. `carryover_3_mcp_counter_official_n497.csv` — Official MCP-counter (Becht et al. 2016; 108/111 markers measured in `TCGA-PRAD`) stromal and immune cell population correlations on deduplicated `TCGA-PRAD` ($n = 497$).
34. `carryover_4_proliferation_benchmarks_n497.csv` — Correlations with six canonical cell-cycle markers (`MKI67`, `PCNA`, `TOP2A`, `CCNB1`, `BUB1`, `CDK1`), three proliferation signatures (`E2F`, `G2M`, `MYC`), and proliferation-only 5-fold classifier AUROC on $n = 497$ (`S1 Fig`).
35. `carryover_5_tcga_8class_subtype_breakdown_n497.csv` — Subtype-specific CRC-like-high proportions across the 8-class TCGA molecular taxonomy on deduplicated `TCGA-PRAD` ($n = 333$ subtyped patients).
36. `carryover_6_robustness_and_erg_negative_n497.csv` — `ERG`-fusion-negative 5-fold classifier AUROC ($n = 181$), quantile threshold sensitivity (50th, 66.7th, 70th, 75th percentiles), feature-count sensitivity ($2,000$ vs. $5,000$ genes), and signature-size sensitivity ($100$, $250$, $400$, $500$ genes) on $n = 497$ (`S1 Fig`).
37. `shap_gene_importance_noimmune.csv` — Non-signature linear `SHAP` feature attribution table for the deduplicated `TCGA-PRAD` locked 1,000-gene classifiers ($n = 497$; `Fig 4`).
38. `r2_m1_random_signature_null_1000_erg_resid.csv` — 1,000-permutation random 400-gene signature null distribution for original and 6-control-residualized `ERG` associations in `TCGA-PRAD` (`Table 3`).
39. `m8_pfi_component_decomposition.csv` — Component-specific `TCGA-PRAD` PFI multivariable Cox decomposition (pan-epithelial PC1 vs. residual CRC and six control epithelial cancers; `S7 Table`).
40. `r1_1_external_bcr_meta_and_penalized.csv` — External BCR `REML-HKSJ` pooled meta-analysis, Ridge-penalized Cox sensitivity, and $\Delta\text{C-index}$ bootstrap CIs (`S7 Table`).
41. `m3_missing_gene_pattern_simulation.csv` — `TCGA-PRAD` missing-gene pattern simulation masking unmeasured external platform genes (`S7 Table`).
42. `r2_m1_erg_target_enrichment.csv` — Within-cohort hypergeometric overlap enrichment (with BH-FDR) between the CRC 400-gene / CRC-unique 211-gene signatures and `TCGA-PRAD` `ERG`-fusion-associated DEGs (`S7 Table`).

---

## License

MIT (`LICENSE`). Derived-data files in `results/` are provided under CC-BY 4.0 / MIT for full reproducibility; the underlying public datasets remain subject to their original providers' terms.
