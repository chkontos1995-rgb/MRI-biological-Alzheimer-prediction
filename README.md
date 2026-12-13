# Predicting Biologically Defined Alzheimer's Disease from Structural MRI Features

## Problem Statement

Alzheimer's disease (AD) is now defined biologically. Under the 2024 Alzheimer's Association criteria, the presence of amyloid pathology (A+), established with CSF or PET biomarkers, establishes a diagnosis of AD, regardless of the clinical phenotype. These biomarkers are invasive (lumbar puncture) or costly (PET). Structural MRI, by contrast, is routine, non-invasive and widely available.

This project aims to develop a machine learning model that predicts biological AD status (**A+ vs A−**) from structural MRI features.

The central question is whether routine structural MRI adds information about AD biology **beyond age, sex and APOE ε4 genotype**, and which brain regions carry that information.

## Dataset

We will leverage MRI and clinical data from the Aiginition Longitudinal Biomarker Investigation Of Neurodegeneration (ALBION), an ongoing longitudinal cohort at Aiginition Hospital, National and Kapodistrian University of Athens. Participants are cognitively normal or have mild cognitive impairment (MCI) at baseline. Those with available CSF biomarker and structural MRI data will be included in this analysis.

- **Sample:** 291 participants with complete AT(N) profile and baseline MRI (138 A−, 153 A+)
- **Age:** 64 ± 10 years at first visit; 179 women, 112 men
- **MRI features:** 145 regional brain volumes from DLMUSE, normalised by intracranial volume (ICV)
- **Covariates:** age, sex, education, APOE ε4 genotype (available for 213 participants)
- **Exploratory imaging markers:** white matter hyperintensities (WMH) and perivascular spaces (PVS), examined in ALBION only

The outcome will be derived from AT(N) classification:

| Label | AT(N) profile | Description | n |
| --- | --- | --- | --- |
| 0 | A− | Normal amyloid (CSF Aβ42 above cut-off) | 138 |
| 1 | A+ | Amyloid positive (A+T− or A+T+) | 153 |

Exclusions: participants without available AT(N) profile (n = 33).

## Problem Challenge

The task is **binary classification** from high-dimensional tabular data. The output is binary, but the input is multidimensional. Each regional volume is a single number, yet every participant is described by 145 different volumes, one per brain region. Each participant is therefore a vector in $`\mathbb{R}^{145}`$, extended by the covariates, and the model learns the atrophy pattern from how these volumes combine. Using regional volumes instead of whole images is a deliberate choice. With 291 participants, an image-based model such as a CNN would carry a very high risk of overfitting, while regional volumes keep the results anatomically interpretable.

- **Small sample, many features.** 145 regional volumes for 291 participants carry a high risk of overfitting. Regularisation and nested cross-validation are essential.
- **Subtle signal.** Amyloid positivity may precede neurodegeneration, so atrophy in A+ participants, most of whom are cognitively normal or MCI, could be modest.
- **Confounding.** Age, sex and head size all affect brain volumes. In this cohort men are more often A+ (61% vs 48%) and have larger ICV, so a model could learn head size instead of AD-related atrophy.
- **Interpretability.** A clinically useful model would be expected to rely on regions known to be affected in AD, not on arbitrary correlations.

## Methodology

**Formulation.** Given a dataset

```math
\mathcal{D}=\{(\mathbf{x}_i, y_i)\}_{i=1}^{n}, \quad \mathbf{x}_i \in \mathbb{R}^{d}, \quad y_i \in \{0,1\}
```

the model outputs a probability of amyloid positivity. The baseline model is regularised logistic regression:

```math
\hat{p}_i = \sigma(\mathbf{w}^\top \mathbf{x}_i + b), \qquad \sigma(z)=\frac{1}{1+e^{-z}}
```

```math
\mathcal{L}(\mathbf{w},b) = -\frac{1}{n}\sum_{i=1}^{n}\left[y_i \log \hat{p}_i + (1-y_i)\log(1-\hat{p}_i)\right] + \lambda\,\Omega(\mathbf{w})
```

with $`\Omega(\mathbf{w}) = \|\mathbf{w}\|_2^2`$ (ridge) or $`\Omega(\mathbf{w}) = \|\mathbf{w}\|_1`$ (lasso).

**Preprocessing.** Each regional volume is divided by ICV and z-scored, with means and standard deviations estimated on the training folds only, to avoid data leakage.

**Models compared.** Logistic regression (L1, L2), linear SVM, SVM with RBF kernel, random forest and gradient boosting.

**Evaluation.** Nested 5 × 5 cross-validation: the inner loop tunes hyperparameters and the outer loop estimates performance on unseen participants. Metrics are AUC (primary), sensitivity, specificity, PPV, NPV, Brier score and calibration.

**Main hypothesis.** MRI features add predictive value beyond demographic and genetic risk factors:

```math
H_0: \mathrm{AUC}_{\text{age+sex+APOE+MRI}} = \mathrm{AUC}_{\text{age+sex+APOE}}
```

tested with DeLong's test and bootstrap confidence intervals on out-of-fold predictions. Because APOE genotype is available for 213 participants, the comparison is performed in this subset. A parallel analysis in the full sample (n = 291) uses age and sex as the reference model.

## Sub-analyses

The same pipeline is applied to anatomically defined feature subsets:

| Subset | Regions | Rationale |
| --- | --- | --- |
| S0 | Age + sex + APOE ε4 | Reference model |
| S1 | Hippocampus (left + right) | Classic atrophy marker |
| S2 | Medial temporal lobe | Earliest site of tau pathology |
| S3 | AD-signature cortex (inferior temporal, precuneus, posterior cingulate, inferior parietal) | Established AD atrophy pattern |
| S4 | All 145 regions | Data-driven |
| S5 | S4 + WMH + PVS | Exploratory, ALBION only |

S5 is tested only in ALBION, where these measures are available. They would be considered for the main model only if they clearly improve performance, since external validation would require deriving them in other cohorts.

Further analyses: performance by clinical group (cognitively normal vs MCI), by sex, and by hemisphere.

## Interpretability

- **Lasso coefficients:** regions with non-zero weights
- **Permutation importance:** drop in AUC when a region's values are shuffled
- **SHAP values:** per-participant contribution of each region
- **Stability:** how often each region is selected across outer folds
- **Neuroanatomical validation:** stable regions are compared with the known topography of AD

## Clinical Validation

The predicted probability of amyloid positivity defines an MRI-based index. If the index captures amyloid pathology as intended, it should relate to cognition:

- **Cross-sectional:** association of the index with baseline cognitive performance.
- **Longitudinal:** association of the index with the rate of cognitive decline, using ALBION's annual follow-up. A linear mixed-effects model is fitted:

```math
\mathrm{Cog}_{ij} = \beta_0 + \beta_1 t_{ij} + \beta_2\,\mathrm{Index}_i + \beta_3\,(\mathrm{Index}_i \times t_{ij}) + \boldsymbol{\gamma}^\top \mathbf{c}_i + b_{0i} + b_{1i} t_{ij} + \varepsilon_{ij}
```

where $`\mathrm{Cog}_{ij}`$ is the cognitive score of participant $`i`$ at visit $`j`$, $`t_{ij}`$ the time from baseline, $`\mathbf{c}_i`$ the covariates, and $`b_{0i}, b_{1i}`$ participant-specific random intercepts and slopes. A negative $`\beta_3`$ indicates faster decline with higher index values.

## Validation

1. **Internal:** nested cross-validation in ALBION.
2. **External:** the final model, using the learned training weights from ALBION, will be applied to ADNI and A4/LEARN (cognitively normal, amyloid status from PET), with DLMUSE applied to the original T1 images.

## Related Work

- Ten Kate et al. (2018) predicted amyloid status from MRI in the EMIF-AD cohort (n = 810) with an SVM: AUC 0.74 in cognitively normal participants and 0.81 in MCI.
- SPARE-AD (Davatzikos et al., 2009) is an MRI atrophy index trained on clinical diagnosis. It serves as a comparison: does an index trained on clinical labels predict amyloid as well as a model trained on biological labels?

## Expected Contribution

- A biological target that follows the 2024 criteria, in a Greek memory-clinic cohort (mean age 64 years)
- A quantitative estimate of how much routine structural MRI reveals about amyloid status beyond demographic and genetic risk factors
- Clinical validation of the MRI-based index against cross-sectional and longitudinal cognitive performance
- A reproducible pipeline that can be applied to other cohorts

## References

1. Jack CR Jr, et al. Revised criteria for diagnosis and staging of Alzheimer's disease: Alzheimer's Association Workgroup. *Alzheimer's & Dementia*, 2024.
2. Kalligerou F, et al. Aiginition Longitudinal Biomarker Investigation Of Neurodegeneration (ALBION): study design, cohort description, and preliminary data. *Postgraduate Medicine*, 2019;131(7):501–508.
3. Scarmeas N, et al. Initial data and a clinical diagnosis transition for the ALBION study. *Medicina*, 2022;58(9):1179.
4. Ten Kate M, et al. MRI predictors of amyloid pathology: results from the EMIF-AD Multimodal Biomarker Discovery study. *Alzheimer's Research & Therapy*, 2018;10:100.
5. Davatzikos C, et al. Longitudinal progression of Alzheimer's-like patterns of atrophy in normal older adults: the SPARE-AD index. *Brain*, 2009;132:2026–2035.

*Data note: ALBION data are not redistributed. Only aggregate results will be reported.*
