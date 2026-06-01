# Derived-data files

All files here are produced by the notebooks and contain only analysis outputs
(no raw third-party expression matrices).

## signature/
- `crc_meta_signature_400.csv` — final 400-gene CRC meta-signature (gene_id, gene_symbol, direction, meta_logFC, k, ...).
- `crc_meta_DE_full.csv` — full meta-analysis table (27,189 genes; effect size, FDR, heterogeneity).

## prostate/
- `prad_crc_like_labels.csv` — per-tumor CRC-like raw score, purity-adjusted score, and upper-tertile label (TCGA-PRAD, n=505).
- `ai_benchmark_results.csv` — internal nested-CV AUROC/AUPRC for ElasticNet, HistGB, MLP+LoRA (immune-excluded).
- `feature_gene_ids.csv` — model feature gene IDs (variance-top 5000, signature genes excluded).

## interpretation/
- `shap_gene_importance.csv` — SHAP importances, initial model (immune genes present).
- `shap_gene_importance_noimmune.csv` — SHAP importances after removing immunoglobulin/HLA genes.

## external/
- `su2c_external_validation_noimmune.csv` — SU2C predictions (sample, pred_prob, crc_like_score, crc_like_label). AUROC 0.770.
- `taylor_external_validation.csv` — Taylor predictions, same columns. AUROC 0.892.
- `model_gene_mapping.csv` — gene_id / gene_symbol / Entrez mapping used for cross-platform alignment.
