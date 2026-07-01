# Breast Cancer Classification: Confusion Matrix & ROC Analysis

Trains a linear Support Vector Classifier (`SVC`) on the scikit-learn
Breast Cancer Wisconsin dataset and evaluates it thoroughly with a
confusion matrix, a full classification report, and an ROC curve with AUC.

## Dataset

`sklearn.datasets.load_breast_cancer` — 569 samples, 30 numeric features
computed from digitized images of breast tissue, with a binary target
(malignant / benign).

## Method

1. Load the dataset and split into train (80%) / test (20%) sets with
   `random_state=0` for reproducibility.
2. Fit a linear-kernel `SVC` with `probability=True`.
3. Build a labeled confusion matrix (`RealCancer` / `RealHealthy` vs.
   `PredictionCancer` / `PredictionHealthy`).
4. Print a full `classification_report` (precision, recall, F1-score).
5. Normalize the confusion matrix row-wise (L1 norm) and present it as a
   percentage-style DataFrame indexed by `Malignant` / `Benign`.
6. Get predicted class probabilities with `predict_proba`.
7. Compute the ROC curve (`roc_curve`) and the area under it (`auc`).
8. Plot the ROC curve against the random-guess diagonal.

## Results

Confusion matrix on the test set:

|              | Predicted: Cancer | Predicted: Healthy |
|--------------|-------------------|---------------------|
| **Real: Cancer**  | TP = 46       | FN = 1              |
| **Real: Healthy** | FP = 4        | TN = 63             |

- **Accuracy: 0.96**, precision/recall/F1 both around **0.92–0.98** for
  each class (see classification report in the notebook).
- Row-normalized confusion matrix: **97.9%** of malignant cases and
  **94.0%** of benign cases are classified correctly.
- **ROC AUC = 0.96** — the ROC curve rises sharply toward the top-left
  corner, indicating strong separability between the two classes across
  classification thresholds.
- In a medical screening context, false negatives (missed cancer cases,
  here just 1 out of 47) are far more costly than false positives, so the
  low FN count relative to TP is an important part of judging this model's
  real-world usefulness, beyond the single accuracy number.

## Files

```
breast-cancer-confusion-matrix-roc/
├── breast_cancer_confusion_matrix_roc.ipynb
├── requirements.txt
└── README.md
```

## How to run

```bash
pip install -r requirements.txt
jupyter notebook breast_cancer_confusion_matrix_roc.ipynb
```
