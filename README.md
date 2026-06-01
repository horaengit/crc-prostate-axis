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
  nested cross-validation (AUROC ~0.91); the signal is tumor-intrinsic, holding
  after immunoglobulin and HLA genes are removed.
- The frozen classifier generalizes externally: SU2C (metastatic, RNA-seq)
  AUROC 0.770; Taylor (localized, microarray) AUROC 0.892.
- A LoRA-fine-tuned neural network does not outperform classical models at this
  sample size.

## Structure

```
notebooks/      Pipeline notebooks, in run order (01–19)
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

Run the notebooks in order in Google Colab with a Google Drive working folder.
Notebooks 01–04 download data; 05 builds CRC-like labels; 06 trains the
classifier; 07 repeats the analysis without immunoglobulin/HLA genes; 08 computes
SHAP; 09–13 run and save the two external validations; 14 runs the neural (MLP+LoRA) benchmark; 15 regenerates the main figures;
16 performs gene-set enrichment, driver-alteration association, and
threshold-sensitivity analysis; 17 computes proliferation-marker correlation
and prepares clinical fields; 18 runs progression-free survival and
molecular-subtype association; and 19 compares the CRC-like axis against
proliferation signatures. Adjust the Drive paths at the top of each notebook.

## Software

Python 3 with numpy, pandas, scipy, scikit-learn, gseapy, matplotlib, torch,
peft, GEOparse, requests. See `requirements.txt`.

## License

MIT (`LICENSE`). Derived-data files in `results/` are provided for reproducibility;
the underlying datasets remain subject to their original providers' terms.
