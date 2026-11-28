# A Colorectal-Derived Transcriptional Axis in Prostate Cancer

Code and derived data for the study *"A Reproducible Colorectal-Derived
Transcriptional Axis in Prostate Cancer: Cross-Platform Machine-Learning
Characterization Using Public Data."*

All analyses use publicly available data and were run in Python on Google Colab.

## Findings

- A 400-gene colorectal cancer (CRC) meta-signature was derived from three
  colorectal cohorts (TCGA-COAD, TCGA-READ, GSE50760) by inverse-variance
  random-effects meta-analysis.
- About 30% of prostate tumors are CRC-like-high (TCGA-PRAD 30.1%, SU2C 30.5%,
  Taylor 30.0%).
- CRC-like status is predictable from non-signature genes under leakage-free
  nested cross-validation (AUROC ~0.91); the signal is largely independent of
  immune infiltration, holding after immunoglobulin and HLA genes are removed.
- The frozen classifier generalizes externally: SU2C (metastatic, RNA-seq)
  AUROC 0.770; Taylor (localized, microarray) AUROC 0.892.
- CRC-like-high tumors are enriched for proliferative programs (MYC, E2F, G2M)
  and for ERG fusion and TP53 mutation, while depleted of SPOP mutation.
- The axis correlates only weakly with proliferation markers (mean Spearman
  ~0.23) and remains predictable in ERG-fusion-negative tumors (AUROC 0.825),
  so it is not reducible to proliferation or to ERG status.
- Results are robust to signature size (250-500 genes) and feature count
  (2,000 vs 5,000), and the axis is not associated with progression-free
  survival in TCGA-PRAD.
- A LoRA-fine-tuned neural network does not outperform classical models at this
  sample size.

The external analyses establish cross-cohort reproducibility of the
transcriptional construct rather than independent biological validation.

## Structure

```
notebooks/      Analysis notebooks, numbered 01–20 in run order
results/        Derived-data files produced by the notebooks
figures/        Manuscript figures
manuscript/     Manuscript (.docx)
```

## Data sources

| Dataset | Access | Role |
|---|---|---|
| TCGA-COAD, TCGA-READ | recount3 | Signature derivation |
| GSE50760 (SRP029880) | recount3 / GEO | Signature derivation |
| TCGA-PRAD | recount3 | Discovery cohort |
| SU2C/PCF 2015 (prad_su2c_2015) | cBioPortal | External validation (metastatic) |
| Taylor (GSE21034, GPL5188) | GEO | External validation (localized) |

Raw expression matrices are not included here; notebooks 01, 02, 04, 09, and 11
retrieve them from the sources above.

## Reproduce

Run the notebooks in numerical order (01–20) in Google Colab with a Google
Drive working folder. Notebooks 01–04 download data; 05 builds CRC-like labels;
06 trains the classifier; 07 repeats the analysis without immunoglobulin/HLA
genes; 08 computes SHAP; 09–13 run and save the two external validations; 14
runs the neural (MLP+LoRA) benchmark; 15 regenerates the main figures; 16
performs gene-set enrichment, driver-alteration association, and
threshold-sensitivity analysis; 17 computes proliferation-marker correlation
and prepares clinical fields; 18 runs progression-free survival and
molecular-subtype association; 19 compares the CRC-like axis against
proliferation signatures; and 20 evaluates robustness across signature size,
feature count, and ERG-fusion status. Adjust the Drive paths at the top of each
notebook as needed.

## Software

Python 3 with numpy, pandas, scipy, scikit-learn, gseapy, matplotlib, torch,
peft, GEOparse, requests. See `requirements.txt`.

## License

MIT (`LICENSE`). Derived-data files in `results/` are provided for
reproducibility; the underlying datasets remain subject to their original
providers' terms.
