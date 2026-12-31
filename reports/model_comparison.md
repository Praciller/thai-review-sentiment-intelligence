# Model Comparison

## Validation split (used for selection)

| Model | Accuracy | Macro F1 | Weighted F1 | Notes |
|---|---:|---:|---:|---|
| logistic_regression | 0.6625 | 0.5854 | 0.6692 | TF-IDF baseline |
| linear_svm | 0.7066 | 0.5151 | 0.6858 | Strong calibrated baseline |

Best model by validation macro F1: **logistic_regression**.

## Test split (selected model only)

| Model | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| logistic_regression | 0.6548 | 0.5720 | 0.6611 |

Test scores play no part in the selection.

All entries use the shared split manifest at `data/processed/split_manifest.csv`.
