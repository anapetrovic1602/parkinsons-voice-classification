# Parkinson's Disease Detection from Voice Recordings

Classification of Parkinson's disease from biomedical voice measurements, with a focus on **leakage-free evaluation**: all recordings of one patient are always kept in the same cross-validation fold.

## Dataset

[UCI Parkinsons dataset](https://archive.ics.uci.edu/dataset/174/parkinsons) (Little et al.): 195 voice recordings from 31 people (Parkinson's and healthy), 20 unique acoustic features per recording (after dropping two duplicated columns). The label `status` is 1 for Parkinson's and 0 for healthy. 75.4% of the recordings are from Parkinson's patients.

The CSV used here has no patient name column and contains two duplicated columns (`MDVP:Jitter.1`, `MDVP:Shimmer.1`), which are dropped. Patient IDs are reconstructed from the row order (6 or 7 consecutive recordings per person).

## Methods

- **Evaluation:** 10x repeated 5-fold `StratifiedGroupKFold` (grouped by patient, stratified by class).
- **Preprocessing (fitted on the training part of each fold only):** outlier clipping with Tukey limits (1.5 x IQR), followed by standardization.
- **Models:**
  - Majority-class baseline
  - Shrinkage LDA with a 1D projection and a class-weighted least-squares threshold
  - Decision tree (depth chosen by an inner patient-grouped CV)
  - MLP in three variants: small (2,), balanced (16, 8) and large regularized (256, 256, 256 with L2 penalty)
- **Metrics:** accuracy, balanced accuracy, precision, sensitivity, specificity and ROC AUC (mean ± std over repeats).
- The information-gain feature ranking and the correlation heatmap are descriptive only and are not used for feature selection.

## Results

Patient-grouped cross-validation, 10 x 5-fold (mean ± std over repeats):

| Model | Accuracy (%) | Balanced acc. (%) | Precision (%) | Sensitivity (%) | Specificity (%) | ROC AUC |
|---|---|---|---|---|---|---|
| Majority class (baseline) | 75.38 ± 0.00 | 50.00 ± 0.00 | 75.38 ± 0.00 | 100.00 ± 0.00 | 0.00 ± 0.00 | 0.50 ± 0.00 |
| Linear Classifier (LDA) | 72.51 ± 2.01 | 65.77 ± 1.41 | 83.59 ± 0.61 | 79.05 ± 2.81 | 52.50 ± 1.91 | 0.73 ± 0.02 |
| Decision Tree | 71.59 ± 4.48 | 60.53 ± 4.47 | 80.44 ± 2.07 | 82.31 ± 5.43 | 38.75 ± 6.96 | 0.63 ± 0.08 |
| MLP - Small (2,) | 70.51 ± 2.18 | 64.38 ± 4.89 | 83.26 ± 2.99 | 76.46 ± 3.76 | 52.29 ± 12.13 | 0.77 ± 0.04 |
| MLP - Balanced (16, 8) | 79.74 ± 1.48 | 67.34 ± 1.28 | 83.12 ± 0.56 | 91.77 ± 2.11 | 42.92 ± 2.45 | 0.79 ± 0.04 |
| MLP - Large Regularized | 78.82 ± 2.24 | 66.38 ± 3.54 | 82.74 ± 1.67 | 90.88 ± 1.25 | 41.88 ± 6.25 | 0.77 ± 0.04 |

The dataset is imbalanced, so plain accuracy is misleading: the majority-class baseline reaches 75.4% accuracy without detecting a single healthy recording (specificity 0%). Balanced accuracy and ROC AUC are therefore the main metrics. By these, all models beat the baseline, with the balanced MLP performing best (67.3% balanced accuracy, AUC 0.79), but the margins are modest and specificity stays low (below 53% for every model). This is expected when recordings of the same patient are never shared between training and test folds. Much higher numbers reported for this dataset are often obtained with random splits, where recordings of one person end up in both the training and the test set (data leakage).

The decision tree is the least stable model (AUC 0.63 ± 0.08), and the depth chosen in the inner CV varies from 1 to 8 across folds, which indicates that it overfits on such a small dataset. The smallest MLP shows large variation in specificity between repeats (± 12.13), since a network with only two hidden neurons depends strongly on its initialization.

The LDA score distributions of healthy and Parkinson's recordings overlap considerably around the decision threshold, which is consistent with the modest performance. The correlation matrix of the top 10 features also shows strongly correlated pairs (e.g. PPE and spread1, MDVP:APQ and Shimmer:APQ5), so the features carry a lot of redundant information.

![Model comparison](figures/model_comparison.png)
![LDA separability](figures/lda_separability.png)
![Correlation matrix](figures/correlation_matrix.png)

## Usage

```bash
git clone https://github.com/<your-username>/parkinsons-detection-grouped-cv.git
cd parkinsons-detection-grouped-cv
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python Parkinsons_disease.py
```

`19_parkinsons_dataset.csv` must be in the project root. The script prints the full metrics table and saves the figures to `figures/`.

## Project structure

```
.
├── Parkinsons_disease.py
├── 19_parkinsons_dataset.csv
├── requirements.txt
├── figures/
│   ├── correlation_matrix.png
│   ├── lda_separability.png
│   └── model_comparison.png
└── README.md
```

## Limitations

- Patient group boundaries were reconstructed from the row order, so a boundary may be off by a row. This can only cause a tiny leak, not a systematic one.
- With only 31 patients, the results have high variance. They are indicative only and are not clinical evidence.

## Citation

Little, M. et al. *Suitability of dysphonia measurements for telemonitoring of Parkinson's disease.* IEEE Transactions on Biomedical Engineering, 2009.
