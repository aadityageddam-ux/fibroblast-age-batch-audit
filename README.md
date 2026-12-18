# Age Classification Across Sequencing Groups in Human Dermal Fibroblasts

**Aaditya Geddam | Health Data Science | The George Washington University**

[Read the final report](report/final-report.pdf) · [Analysis code](analysis.py) · [Results](results/)

## Overview

Can gene expression distinguish younger from older donors when a machine learning model is evaluated on an entirely new sequencing group?

This exploratory project investigates the generalizability of transcriptomic age classification using publicly available RNA sequencing data from cultured human dermal fibroblasts. It compares conventional random donor splits with validation that holds out entire sequencing groups.

## Key findings

| Validation method | Balanced accuracy |
| --- | ---: |
| Random donor splits | 72.1% |
| Whole sequencing-group holdouts | 60.0% |
| Performance drop | 12.2 percentage points |

![Balanced accuracy comparison](figures/balanced-accuracy.png)

Older donors received higher model scores in 99 of 155 within-group comparisons (63.9%). A permutation test using 999 within-group age-label shuffles yielded a one-sided p-value of 0.122, leaving evidence for within-group age separation inconclusive.

[Within-group ordering (Figure 3A)](figures/within-group-ranking.png) · [Permutation distribution (Figure 3B)](figures/permutation-test.png)

These findings highlight the importance of validation design when developing transcriptomic biomarkers of aging.

## Dataset

The analysis uses [GSE113957](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE113957), originally published by Fleischer et al. (2018).

- 143 original expression profiles, including 133 apparently healthy donors.
- 48 donors in the final analysis, including 26 younger donors (observed ages 20–39) and 22 older donors (ages 60–82).
- Four mixed-age sequencing groups on the Illumina NextSeq 500 platform.
- 25,862 candidate autosomal RNA transcripts.

The processed RNA expression matrix is measured in FPKM. GEO sample records provide donor characteristics, and the authors' [file metadata](https://github.com/jasongfleischer/Predicting-age-from-the-transcriptome-of-human-dermal-fibroblasts/blob/master/MetaDataSheet.csv) identify the filename-derived sequencing groups. The input files are downloaded directly from their original sources.

## Methodology

1. Match expression measurements with donor and sequencing metadata.
2. Conduct data-quality checks, expression filtering, log2(1 + FPKM) transformation, and standardization.
3. Fit an L2-regularized logistic regression classifier (`C = 0.01`) with balanced age-group weights.
4. Compare five repetitions of stratified four-fold validation with leave-one-sequencing-group-out validation.
5. Evaluate within-group ranking using a permutation test, refitting the classifier for each shuffle.

Feature filtering and standardization use only the training data within each split to prevent data leakage. Balanced accuracy gives equal weight to the younger- and older-donor classification rates.

![Validation designs](figures/validation-designs.png)

## Reproducibility

The project uses Python 3.13.5, pandas, NumPy, scikit-learn, and Matplotlib. Dependencies are pinned in `pyproject.toml` and `uv.lock`.

With [uv](https://docs.astral.sh/uv/) installed, clone the repository and run:

```bash
git clone https://github.com/aadityageddam-ux/fibroblast-age-batch-audit.git
cd fibroblast-age-batch-audit
uv run --locked python reproduce.py
```

The workflow downloads the three public input files, reruns the analysis, and generates plots and numerical tables. It includes 999 permutations across the four sequencing groups. The full verification run took about 16 minutes on a Windows laptop after package installation. Downloaded inputs are cached in `data/`. The workflow can use an existing cache and separate output directories:

```bash
uv run --locked python reproduce.py --data-dir PATH_TO_DATA --output-dir results/reproduced --figures-dir figures/reproduced
```

Source URLs, SHA-256 hashes, model parameters, random seeds, and software versions are recorded in [analysis_summary.json](results/analysis_summary.json). The four analysis panels displayed in this repository are extracted directly from the submitted PDF. Reruns generate equivalent data-driven plots in `figures/reproduced/`, preserving the archived paper panels. The report also includes an adapted background figure from Gill et al. (2022), credited in its caption.

**Reproduction check:** A clean locked environment downloaded the original data files with matching SHA-256 hashes and regenerated all ten archived numerical result files byte-for-byte.

### Output files

| File | Contents |
| --- | --- |
| [cohort_by_sequencing_group.csv](results/cohort_by_sequencing_group.csv) | Cohort selection and group counts |
| [donor_characteristics.csv](results/donor_characteristics.csv) | Age and sex summaries for the final cohort |
| [data_quality_by_donor.csv](results/data_quality_by_donor.csv) | Expression-quality checks and flagged profiles |
| [held_out_predictions.csv](results/held_out_predictions.csv) | Predictions, scores, and fold assignments |
| [validation_scores.csv](results/validation_scores.csv) | Balanced accuracy and class-specific counts |
| [held_out_group_metrics.csv](results/held_out_group_metrics.csv) | Group-specific classification metrics |
| [within_group_ordering.csv](results/within_group_ordering.csv) | Within-group older–younger ordering |
| [shuffle_scores.csv](results/shuffle_scores.csv) | All 999 permutation statistics |
| [confusion_matrix.csv](results/confusion_matrix.csv) | Whole-group holdout classification counts |
| [analysis_summary.json](results/analysis_summary.json) | Data provenance and statistical results |

## Limitations and future work

The analysis represents an exploratory study of 48 donors across four sequencing groups. Differences in training sample size, donor composition, and sequencing conditions may contribute to the observed performance gap. The sequencing groups are inferred from original filenames, and the outcome is chronological donor age group.

Future work would evaluate a fixed classifier on an independent fibroblast dataset, quantify uncertainty, repeat the evaluation with and without the flagged expression profile, and investigate its potential application to cellular rejuvenation research.

## References

- Fleischer JG et al. (2018). Predicting age from the transcriptome of human dermal fibroblasts. [Genome Biology](https://doi.org/10.1186/s13059-018-1599-6).
- Soneson C et al. (2014). Batch effect confounding leads to strong bias in performance estimates obtained by cross-validation. [PLOS ONE](https://doi.org/10.1371/journal.pone.0100335).
- Gill D et al. (2022). Multi-omic rejuvenation of human cells by maturation phase transient reprogramming. [eLife](https://doi.org/10.7554/eLife.71624).
